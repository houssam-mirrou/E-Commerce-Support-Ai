# Customer support LLM

The seven notebooks cover Bitext data preparation, the Qwen baseline, optional LoRA and QLoRA training, evaluation, and vLLM deployment.

## Setup

Use Python 3.12 and the existing CUDA environment. For a fresh environment, run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
uv venv .venv-vllm --python .venv/bin/python
uv pip install --python .venv-vllm/bin/python --torch-backend=cu128 vllm==0.11.0 transformers==4.56.2
```

The notebooks use the local files in `data/` and `models/`. Open them in order with the project kernel, or execute one from the project root:

```bash
.venv/bin/jupyter-nbconvert --to notebook --execute --inplace notebooks/06_evaluation.ipynb
```

Notebooks 04 and 05 load published adapters by default. Set `TRAIN = True` only to train or resume a local adapter. Stop vLLM before running GPU model-loading cells or enabling the optional benchmark in notebook 07.

## Run the chatbot

Start the model server and the browser app in separate terminals from the project root.

```bash
./scripts/serve.sh
```

```bash
.venv/bin/python -m streamlit run app/streamlit_chat.py --server.address 127.0.0.1 --server.port 8501
```

Open [the chat](http://127.0.0.1:8501). The OpenAI-compatible API listens on port 8000. To use the CLI, run `.venv/bin/python app/chatbot.py "How can I track my order?"`. If the user services are active, use the existing endpoints. Stop the API with `systemctl --user stop customer-support-api` to free the GPU.

## Weights and results

- The baseline and local adapters use the pinned Qwen2.5-1.5B-Instruct weights in `models/qwen-base/`. The latest complete local LoRA checkpoint is step 4,029, with an epoch-three validation loss of 0.6055.
- The four published variants are from Moussa-Mohammed. Their cards are under `models/downloaded/`. The published LoRA adapter uses the same BF16 base weights, while the published QLoRA adapter uses the local Unsloth NF4 base. The published training splits are unknown.
- The published BF16 customer-support model led on the fixed 300-example test sample with **37.68 BLEU**, **0.4863 ROUGE-L F1**, and **0.8893 BERTScore F1**. The full table and human review worksheet are under `results/evaluation/`.
- vLLM reached **267.5 tokens/s** versus **187.0** for Transformers and peaked at **6,640 MiB** of device memory. The engines produced identical decoded text on 109 of 300 prompts. See `results/deployment/` for the benchmark.

[Published models (Apache 2.0)](https://huggingface.co/Moussa-Mohammed) · [Qwen (Apache 2.0)](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Bitext (CDLA-Sharing 1.0)](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
