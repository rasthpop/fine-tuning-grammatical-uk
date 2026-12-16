import json
import csv
import gc
import os
from pathlib import Path
import modal

app = modal.App('finetuning-omni')
hf_cache = modal.Volume.from_name('hf-cache', create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version='3.13')
    .pip_install('torch>=2.15.0', 'transformers>=5.26.0', 'pandas>=3.1.2', 'peft>=0.22.0')
    .env({'HF_HOME': '/hf-cache'})
    .add_local_file('../metric.py', '/root/metric.py')
    .add_local_file('../normalization.py', '/root/normalization.py')
    .add_local_dir('../data', '/root/data')
)

with image.imports():
    import pandas as pd
    from metric import *
    from normalization import *
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                              Trainer, TrainingArguments, set_seed)


os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]

DROP_IDS = [25, 51, 138, 157, 410, 446, 817, 917, 933, 1044, 1126, 1140, 1176, 1254, 1350] 
MODEL = 'lang-uk/OmniGEC-Minimal-8B'
MAX_TOKENS = 5924
OUTPUT = Path('lora-adapter')


SYSTEM = (
    "Ти коректор українських текстів. Виконуй мінімальне виправлення: змінюй лише явні граматичні, орфографічні та пунктуаційні помилки, зберігаючи слова автора. "
    "Зайве виправлення гірше за пропущену помилку, тож якщо сумніваєшся, залиш як є."
    "НЕ ЗМІНЮЙ"
    "- Зміст, лексику, порядок слів, стиль і регістр. Не добирай синонімів, не перебудовуй "
    "граматично правильних речень, не роби текст 'літературнішим'.\n"
    "- Поділ на абзаци й рядки, нумерацію, посилання, хештеги, @згадки, емодзі та смайлики "
    "( :) , ))) )."
    "- Тип лапок («», \"\", “”): не замінюй одні іншими і не перетворюй репліки в лапках на "
    "діалог із тире."
    "- Обидва нормативні варіанти: навчались/навчалися, з/із/зі, і/й, та/і, крім/окрім, "
    "що/який, їх/їхній, через/за."
    "- Відсутню крапку в самому кінці тексту не додавай."
    "- Дефіси в складних словах (по-друге, з-під, все-таки, міцно-міцно), числові діапазони,  подвійні пробіли."
    "- Рядки діалогу, що починаються з короткого тире '– ', лишай як є."
)


def encode_prompt(tokenizer, source):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": source}]
    return tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)



def predict_batch(model, tokenizer, sources, max_new_tokens=MAX_TOKENS, context_limit=8192, batch_size=2):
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

def failed_cases(dev) -> dict:
    fails = dict()

    for row_id, source, target, prd in zip(dev['id'], dev['source'], dev['target'], dev['prediction']):
        prd_edit = extract_edits(TOKEN.findall(normalize(source)), TOKEN.findall(normalize(prd)))
        gt_prd_edit = extract_edits(TOKEN.findall(normalize(source)), TOKEN.findall(normalize(target)))
        if prd_edit != gt_prd_edit:
            row_id = int(row_id)
            if row_id not in fails:
                fails[row_id] = []
            fails[row_id].append(sorted(gt_prd_edit))
            fails[row_id].append(sorted(prd_edit))

    return fails

def save_submission(path, rows, predictions):
    
    submission = Path(path)
    with submission.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('id', 'correction'))
        writer.writerows((row['id'], text) for row, (text, _) in zip(rows, predictions, strict=True))
    fallbacks = sum(outcome != 'generated' for _, outcome in predictions)
    print(f'Saved {len(predictions)} corrections to {submission.resolve()} | Fallbacks {fallbacks}')



def main():    
    init = pd.read_csv('/root/data/train.csv', encoding='utf-8-sig')
    init = init.drop(init.index[DROP_IDS])
    dev = init.sample(frac=0.2, random_state=0)
    train = init.drop(dev.index)
    test = pd.read_csv('/root/data/test.csv', keep_default_na=False, encoding='utf-8-sig')

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    tokenizer.padding_side = 'right'

    rows = train.to_dict(orient='records')

    examples = []
    for row in rows:
        prompt = encode_prompt(tokenizer, row['source'])
        correction = tokenizer.encode(row['target'], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt) + len(correction) <= MAX_TOKENS:
            examples.append({'input_ids': prompt + correction, 'labels': [-100] * len(prompt) + correction})

    if len(examples) < 1:
        raise ValueError('Too few training examples fit the token limit.')
    print(f'Training examples {len(examples)} | Skipped {len(rows) - len(examples)}')


    if not torch.cuda.is_available():
        raise RuntimeError('Select a CUDA GPU to run fine-tuning.')
    set_seed(42)
    bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16 if bf16 else torch.float16,
        device_map={'': 0}, attn_implementation='sdpa',
    )
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
    ))
    trainer = Trainer(
        model=model,
        train_dataset=examples,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
        args=TrainingArguments(
            output_dir=str(OUTPUT), num_train_epochs=1, max_steps=-1,
            per_device_train_batch_size=1, gradient_accumulation_steps=8,
            optim='adamw_torch', learning_rate=2e-4, lr_scheduler_type='cosine', warmup_steps=0.03,
            bf16=bf16, fp16=not bf16, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant': False},
            logging_steps=10, save_strategy='no', report_to='none',
        ),
    )
    trainer.train()
    trainer.save_model(str(OUTPUT))
    tokenizer.save_pretrained(str(OUTPUT))
    print(f'Saved LoRA adapter to {OUTPUT.resolve()}')

    del trainer
    gc.collect()
    torch.cuda.empty_cache()

    test_rows = test.to_dict(orient='records')
    if not test_rows or len({row['id'] for row in test_rows}) != len(test_rows):
        raise ValueError('test.csv must contain one row per test ID.')

    model.eval()
    predictions = predict_batch(
        model, tokenizer, [row['source'] for row in test_rows],
    )

    save_submission('submission-omni-ft.csv', test_rows, predictions)


@app.function(image=image, secrets=[modal.Secret.from_dotenv('../.env')], gpu='a100', volumes={'/hf-cache': hf_cache}, timeout=(24 * 3600))
def run():
    os.chdir('/root')
    out = Path('submission-omni-ft.csv')
    main()
    return Path('submission-omni-ft.csv').read_text(encoding='utf-8')

    
@app.local_entrypoint()
def local():
    out = Path('../submission-omni-ft-prompt.csv')
    out.write_text(run.remote(), encoding='utf-8')
    print("Saved omni ft submission")
