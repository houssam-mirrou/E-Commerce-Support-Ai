import json
from time import perf_counter

from datasets import load_from_disk
import matplotlib.pyplot as plt
import pandas as pd
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, EarlyStoppingCallback, set_seed
from trl import SFTConfig, SFTTrainer

from src.config import BASE, REVISION as MODEL_REVISION, ROOT


def split_messages(row):
    messages = row["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]
    return {"prompt": messages[:2], "completion": messages[2:]}


def train_local(method):
    processed = ROOT / "data" / "processed"
    metadata = json.loads((processed / "metadata.json").read_text(encoding="utf-8"))
    SEED = metadata["seed"]
    MAX_LENGTH = metadata["max_seq_length"]

    results = ROOT / "results" / "training" / method
    checkpoints = results / "checkpoints"
    adapter_dir = ROOT / "models" / method
    required_files = [
        "trainer_state.json", "adapter_model.safetensors", "adapter_config.json",
        "optimizer.pt", "scheduler.pt", "rng_state.pth",
    ]
    resume_checkpoint = None
    for candidate in sorted(checkpoints.glob("checkpoint-*"),
                            key=lambda path: int(path.name.split("-")[-1]), reverse=True):
        if all((candidate / name).is_file() and (candidate / name).stat().st_size
               for name in required_files):
            resume_checkpoint = candidate
            break
        print("Skipping incomplete checkpoint:", candidate.name)
    print("Resume checkpoint:", resume_checkpoint)
    results.mkdir(parents=True, exist_ok=True)

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("This experiment requires a CUDA GPU with native BF16 support.")

    raw_train = load_from_disk(str(processed / "train"))
    raw_validation = load_from_disk(str(processed / "validation"))
    print(torch.cuda.get_device_name(), "visible free MiB:", round(torch.cuda.mem_get_info()[0] / 1024**2))
    print(f"{len(raw_train):,} training rows, {len(raw_validation):,} validation rows, {MAX_LENGTH} tokens")

    train = raw_train.map(split_messages, remove_columns=raw_train.column_names, keep_in_memory=True)
    validation = raw_validation.map(
        split_messages, remove_columns=raw_validation.column_names, keep_in_memory=True
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE)
    END_TURN = "<|im_end|>"
    end_turn_id = tokenizer.convert_tokens_to_ids(END_TURN)
    assert end_turn_id == tokenizer.eos_token_id and end_turn_id != tokenizer.pad_token_id
    assistant_header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM", bias="none", revision=MODEL_REVISION,
    )

    def response_mask(row):
        ids = row["input_ids"]
        start = row["completion_mask"].index(1)
        if ids[start:start + len(assistant_header)] == assistant_header:
            start += len(assistant_header)
        else:
            assert ids[start - len(assistant_header):start] == assistant_header
        stop = ids.index(end_turn_id, start)
        assert start < stop and len(ids) <= MAX_LENGTH
        return {"completion_mask": [int(start <= i <= stop) for i in range(len(ids))]}

    set_seed(SEED)
    options = {}
    if method == "qlora":
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        )
        options = {"quantization_config": quantization, "device_map": {"": 0}}
    model = AutoModelForCausalLM.from_pretrained(
        BASE, dtype=torch.bfloat16,
        attn_implementation="sdpa", **options,
    )
    if method == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, lora_config)
    model.config.use_cache = False
    args = SFTConfig(
        output_dir=str(checkpoints), seed=SEED, data_seed=SEED,
        num_train_epochs=10,
        learning_rate=2e-4, optim="adamw_torch_fused",
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=16, max_length=MAX_LENGTH,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        packing=False, completion_only_loss=True, eos_token=END_TURN,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch", logging_steps=1,
        eval_on_start=False, prediction_loss_only=True,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        greater_is_better=False, restore_callback_states_from_checkpoint=True,
        report_to="none",
    )
    trainer = SFTTrainer(
        model=model, args=args, processing_class=tokenizer,
        train_dataset=train, eval_dataset=validation,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train_dataset = trainer.train_dataset.map(response_mask, keep_in_memory=True)
    trainer.eval_dataset = trainer.eval_dataset.map(response_mask, keep_in_memory=True)
    trainable, total = trainer.model.get_nb_trainable_parameters()
    print(f"Trainable: {trainable:,} | Frozen: {total - trainable:,} | Total: {total:,}")

    rows = [trainer.train_dataset[i] for i in range(2)]
    batch = trainer.data_collator(rows)
    ids, labels = batch["input_ids"], batch["labels"]
    padding = batch["attention_mask"] == 0
    assert padding.any() and (labels[padding] == -100).all()
    for i, row in enumerate(rows):
        start = row["completion_mask"].index(1)
        prompt = tokenizer.apply_chat_template(train[i]["prompt"], add_generation_prompt=True)
        assert row["input_ids"][:start] == prompt
        assert (labels[i, :start] == -100).all()
        supervised = labels[i][labels[i] != -100].tolist()
        assert supervised == ids[i][labels[i] != -100].tolist()
        assert supervised[-1] == end_turn_id
        assert tokenizer.decode(supervised[:-1]) == train[i]["completion"][0]["content"]
        assert (labels[i, start + len(supervised):] == -100).all()
    print("Verified prompt, assistant header, trailing newline and padding masks.")

    assert len(trainer.train_dataset) == len(raw_train)
    assert len(trainer.eval_dataset) == len(raw_validation)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    trainer.train(
        resume_from_checkpoint=str(resume_checkpoint) if resume_checkpoint is not None else None
    )
    torch.cuda.synchronize()
    training_seconds = perf_counter() - start
    peak_gpu_mib = torch.cuda.max_memory_allocated() / 1024**2

    assert trainer.state.best_model_checkpoint is not None
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    history = pd.DataFrame(trainer.state.log_history)
    history.to_csv(results / "history.csv", index=False)
    summary = {
        "model": "Qwen/Qwen2.5-1.5B-Instruct", "model_revision": MODEL_REVISION, "seed": SEED,
        "max_length": MAX_LENGTH, "train_examples": len(train), "validation_examples": len(validation),
        "epoch": trainer.state.epoch, "optimizer_steps": trainer.state.global_step,
        "best_checkpoint": Path(trainer.state.best_model_checkpoint).name,
        "best_validation_loss": trainer.state.best_metric,
        "training_seconds_this_session": training_seconds,
        "peak_gpu_allocated_mib_this_session": peak_gpu_mib,
    }
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(pd.Series(summary))

    fig, ax = plt.subplots(figsize=(8, 4))
    for column, label in [("loss", "Training"), ("eval_loss", "Validation")]:
        points = history.dropna(subset=[column])
        ax.plot(points["epoch"], points[column], marker="o", label=label)
    ax.set(xlabel="Epoch", ylabel="Loss", title=f"{method.upper()} training and validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "loss.png", dpi=150)
    plt.show()
