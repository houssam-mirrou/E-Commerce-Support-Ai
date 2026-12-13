from statistics import mean
from time import perf_counter

from bert_score import score
import pandas as pd
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU
import torch
from tqdm.auto import tqdm
from transformers import GenerationConfig

from src.config import ROOT


def generate_predictions(model, tokenizer, subset, batch_size, max_new_tokens):
    device = model.device
    cuda = device.type == "cuda"
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    settings = GenerationConfig(
        do_sample=False, pad_token_id=tokenizer.pad_token_id, eos_token_id=eos_ids,
    )

    prompts = [messages[:2] for messages in subset["messages"]]
    inputs = tokenizer.apply_chat_template(
        prompts[:batch_size], add_generation_prompt=True, padding=True,
        return_dict=True, return_tensors="pt",
    ).to(device)
    with torch.inference_mode():
        model.generate(**inputs, generation_config=settings, use_model_defaults=False, max_new_tokens=8)
    del inputs
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    records = []
    elapsed = 0.0
    for start in tqdm(range(0, len(subset), batch_size), desc="Generating responses"):
        batch = subset.iloc[start:start + batch_size]
        inputs = tokenizer.apply_chat_template(
            prompts[start:start + batch_size], add_generation_prompt=True, padding=True,
            return_dict=True, return_tensors="pt",
        ).to(device)
        if cuda:
            torch.cuda.synchronize()
        started = perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, generation_config=settings, use_model_defaults=False, max_new_tokens=max_new_tokens)
        if cuda:
            torch.cuda.synchronize()
        elapsed += perf_counter() - started

        completions = output[:, inputs["input_ids"].shape[1]:].tolist()
        for row, ids in zip(batch.itertuples(index=False), completions):
            for i, token in enumerate(ids):
                if token in eos_ids:
                    ids = ids[:i + 1]
                    break
            records.append({
                "example_id": row.example_id, "category": row.category, "intent": row.intent,
                "instruction": row.instruction, "reference": row.response,
                "prediction": tokenizer.decode(ids, skip_special_tokens=True).strip(),
                "generated_tokens": len(ids),
                "hit_token_limit": len(ids) == max_new_tokens and ids[-1] not in eos_ids,
            })
        del inputs, output

    frame = pd.DataFrame(records)
    tokens = int(frame["generated_tokens"].sum())
    stats = {
        "inference_seconds": elapsed, "generated_tokens": tokens,
        "generated_tokens_per_second": tokens / elapsed,
        "peak_gpu_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if cuda else None,
        "hit_token_limit": int(frame["hit_token_limit"].sum()),
        "device": torch.cuda.get_device_name() if cuda else "CPU",
        "dtype": str(model.dtype), "batch_size": batch_size,
        "max_new_tokens": max_new_tokens, "decoding": "greedy",
    }
    return frame, stats


def score_predictions(frame, device):
    predictions = frame["prediction"].tolist()
    references = frame["reference"].tolist()
    bleu = BLEU(tokenize="13a")
    bleu_value = bleu.corpus_score(predictions, [references]).score
    rouge_types = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(rouge_types, use_stemmer=True)
    rouge = [scorer.score(reference, prediction)
             for reference, prediction in zip(references, predictions)]
    bert_model = "distilbert/distilbert-base-uncased"
    bert_revision = "12040accade4e8a0f71eabdb258fecc2e7e948be"
    precision, recall, f1 = score(
        predictions, references, model_type=str(ROOT / "models/distilbert"), num_layers=5, device=device, batch_size=8, idf=False,
    )
    metrics = {
        "bleu": bleu_value, "bleu_signature": str(bleu.get_signature()),
        "bertscore_precision": precision.mean().item(), "bertscore_recall": recall.mean().item(),
        "bertscore_f1": f1.mean().item(), "bertscore_model": bert_model,
        "bertscore_revision": bert_revision, "bertscore_layers": 5,
    }
    for name in rouge_types:
        metrics[f"{name}_f1"] = mean(item[name].fmeasure for item in rouge)
    return metrics
