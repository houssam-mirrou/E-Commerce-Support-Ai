from peft import PeftModel
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import BASE, DOWNLOADS, NF4, ROOT


def load_model(method, merge=False):
    source = BASE
    adapter = None
    options = {}
    if method in DOWNLOADS:
        _, _, folder = DOWNLOADS[method]
        path = ROOT / "models/downloaded" / folder
        if (path / "adapter_config.json").is_file():
            adapter = path
            if method == "published_qlora_adapter":
                source = NF4
        else:
            source = path
            # Transformers 4 uses rope_theta directly.
            config = AutoConfig.from_pretrained(source)
            config.rope_theta = config.rope_parameters["rope_theta"]
            options["config"] = config
    elif method != "baseline":
        adapter = ROOT / "models" / method
        if method.startswith("local_lora_"):
            step = method.removeprefix("local_lora_")
            adapter = ROOT / f"results/training/lora/checkpoints/checkpoint-{step}"
        if method == "qlora":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
            )
    model = AutoModelForCausalLM.from_pretrained(
        source, dtype=torch.bfloat16, device_map={"": "cuda"}, **options,
    )
    if merge and getattr(model, "is_loaded_in_4bit", False):
        model.dequantize()
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter)
        if merge:
            model = model.merge_and_unload(safe_merge=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    return model.eval(), tokenizer
