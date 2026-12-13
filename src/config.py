from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "models/qwen-base"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PUBLISHER = "Moussa-Mohammed/qwen2.5-1.5b-customer-support"
NF4 = ROOT / "models/downloaded/unsloth-nf4"
DOWNLOADS = {
    "published_lora": ("-lora", "3109a706629c171512e12dd03cfd43c81c608980", "lora"),
    "published_qlora_adapter": ("-qlora-adapter", "a3677662d405f5ddb55cb50e9afd7439aae17995", "qlora-adapter"),
    "published_merged": ("", "0cbf0ac64c793d40e78431b72caa7190da4184ce", "merged"),
    "published_qlora_merged": ("-qlora", "b4db845be7bc92eec2d55a06d119cdfeba8619db", "qlora-merged"),
}
