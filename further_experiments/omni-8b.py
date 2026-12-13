import modal
import pathlib

MODEL = 'lang-uk/OmniGEC-Minimal-8B'

app = modal.App('omni-8b')
hf_cache = modal.Volume.from_name('hf-cache', create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version='3.13')
    .pip_install('torch>=2.15.0', 'transformers>=5.26.0', 'pandas>=3.1.2')
    .env({'HF_HOME': '/hf-cache'})
    .add_local_file('../metric.py', '/root/metric.py')
    .add_local_dir('../data', '/root/data')
)

with image.imports():
    import pandas as pd
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from metric import edit_counts, edit_metrics

SYSTEM = (
    'Ти коректор українських текстів. Виправ лише граматичні, орфографічні та '
    'пунктуаційні помилки. Збережи зміст, стиль і поділ на абзаци. '
    'Якщо помилок немає, поверни текст без змін. Виведи лише повний виправлений текст.'
)

def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)

def predict_batch(model, tokenizer, sources, max_new_tokens=5924, context_limit=8192, batch_size=2):
    prompts = [encode_prompt(tokenizer, source) for source in sources]
    if any(len(prompt) >= context_limit for prompt in prompts):
        raise ValueError("An input exceeds the inference context budget.")
    budgets = [min(context_limit - len(prompt), max_new_tokens) for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda index: (budgets[index], len(prompts[index])))
    device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos or [tokenizer.eos_token_id])
    results = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        width = max(len(prompts[index]) for index in indices)
        padding = [width - len(prompts[index]) for index in indices]
        input_ids = torch.tensor([[tokenizer.pad_token_id] * pad + prompts[index]
                                  for index, pad in zip(indices, padding)], device=device)
        attention = torch.tensor([[0] * pad + [1] * (width - pad) for pad in padding], device=device)
        with torch.inference_mode():
            outputs = model.generate(
                input_ids=input_ids, attention_mask=attention, do_sample=False,
                max_new_tokens=max(budgets[index] for index in indices), use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
            )[:, width:].tolist()
        for index, tokens in zip(indices, outputs):
            eos_index = next((i for i, token in enumerate(tokens[:budgets[index]]) if token in stop_ids), None)
            if eos_index is None:
                results[index] = (sources[index], "copy_on_generation_limit")
                continue
            text = tokenizer.decode(tokens[:eos_index], skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False).strip()
            results[index] = (text, "generated") if text else (sources[index], "copy_on_empty_output")
    return results


@app.function(image=image, secrets=[modal.Secret.from_dotenv('../.env')],  gpu='a100', volumes={'/hf-cache': hf_cache}, timeout=(24 * 3600))
def run():
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda').eval()
    hf_cache.commit()

    init = pd.read_csv('/root/data/train.csv', keep_default_na=False)
    dev = init.sample(frac=0.2, random_state=0)
    test = pd.read_csv('/root/data/test.csv', keep_default_na=False)

    dev_predictions = predict_batch(model, tokenizer, dev['source'].tolist())
    dev['correction'] = [text for text, _ in dev_predictions]
    scores = edit_metrics(edit_counts(s, t, p) for s, t, p in zip(dev['source'], dev['target'], dev['correction']))
    fallbacks = sum(outcome != 'generated' for _, outcome in dev_predictions)
    print(f"Edit F1 {scores['f1']:.4f} | Precision {scores['precision']:.4f} | Recall {scores['recall']:.4f} | Fallbacks {fallbacks}")

    test_predictions = predict_batch(model, tokenizer, test['source'].tolist())
    test['correction'] = [text for text, _ in test_predictions]
    return test[['id', 'correction']].to_csv(index=False)


@app.local_entrypoint()
def main():
    out = pathlib.Path('../submission_omni-8b.csv')
    out.write_text(run.remote(), encoding='utf-8')
    print("Saved omni submission")
