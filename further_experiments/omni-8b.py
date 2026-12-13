import sys
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.append('..')
from metric import edit_counts, edit_metrics
import modal

MODEL = 'lang-uk/OmniGEC-Minimal-8B'
KAGGLE_RUN = False
TRAIN_PTH = "./train.csv" if KAGGLE_RUN else "../data/train.csv"
TEST_PTH =  "./test.csv" if KAGGLE_RUN else "../data/test.csv"

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to('cuda').eval()

init = pd.read_csv(TRAIN_PTH, keep_default_na=False)
dev = init.sample(frac=0.2, random_state=0)
train = init.drop(dev.index)
test = pd.read_csv(TEST_PTH, keep_default_na=False)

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

dev_predictions = predict_batch(model, tokenizer, dev['source'].tolist())
dev['correction'] = [text for text, _ in dev_predictions]
scores = edit_metrics(edit_counts(s, t, p) for s, t, p in zip(dev['source'], dev['target'], dev['correction']))
fallbacks = sum(outcome != 'generated' for _, outcome in dev_predictions)
print(f"Edit F1 {scores['f1']:.4f} | Precision {scores['precision']:.4f} | Recall {scores['recall']:.4f} | Fallbacks {fallbacks}")

test_predictions = predict_batch(model, tokenizer, test['source'].tolist())
test['correction'] = [text for text, _ in test_predictions]
test[['id', 'correction']].to_csv('submission_omni-8b.csv', index=False)