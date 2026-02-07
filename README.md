# LoRA Causal LM Fine-Tuning

> Fine-tune any causal language model using LoRA (Low-Rank Adaptation) or DoRA with optional 4-bit quantization, powered by Hugging Face PEFT.

## Overview

### What is this?

This project provides a complete, config-driven workflow for adapting pre-trained language models to new tasks or domains. Instead of updating all model parameters (which can require hundreds of gigabytes of GPU memory), it injects small trainable adapter matrices into the model and trains only those — reducing memory requirements by orders of magnitude while preserving quality.

### Why use this?

Full fine-tuning of large language models demands expensive multi-GPU setups. LoRA lets you fine-tune models like LLaMA-2 7B on a single consumer GPU (e.g. 24 GB VRAM) by training less than 1% of the parameters. Combined with 4-bit quantization (QLoRA), even 7B–13B parameter models fit within 16 GB. The resulting adapter checkpoint is typically just a few megabytes — easy to save, share, and swap.

### When to use this?

Use this workflow when you have a text dataset and want to adapt a pre-trained decoder-only model (GPT-2, OPT, LLaMA, Mistral, etc.) for:

**Example use cases:**
- Instruction-following fine-tuning on custom prompts
- Domain-specific text generation (legal, medical, code)
- Language modeling on specialized corpora
- Chatbot persona customization

---

## Quick Start

### Prerequisites

- Python 3.10+
- A CUDA-capable GPU with at least 8 GB VRAM (for the default `opt-350m` config)
- For QLoRA with LLaMA-2 7B: 16+ GB VRAM recommended

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-huggingface-peft-lora-causal-lm-finetuning.git
cd workflow-huggingface-peft-lora-causal-lm-finetuning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Fine-tune OPT-350M with LoRA (default config)
python scripts/train.py --config config/default.yaml

# Fine-tune LLaMA-2 7B with QLoRA (4-bit quantization)
python scripts/train.py --config config/qlora_llama.yaml

# For gated models (e.g. LLaMA), set your HF token first:
export HF_TOKEN="your_huggingface_token"
```

---

## Project Structure

```
workflow-huggingface-peft-lora-causal-lm-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── default.yaml              # OPT-350M + LoRA (good for testing)
│   └── qlora_llama.yaml          # LLaMA-2 7B + QLoRA (production-like)
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py            # Dataset loading and tokenization
│   ├── models/
│   │   ├── __init__.py
│   │   ├── loader.py             # Base model + tokenizer loading
│   │   └── adapter.py            # LoRA config creation and application
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py            # HF Trainer setup and training loop
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loading and validation
│       └── helpers.py            # Device resolution, dtype helpers
└── scripts/
    ├── train.py                  # Main training entry point
    ├── evaluate.py               # Generate text with a trained adapter
    └── export.py                 # Merge adapter into base model
```

**Why this structure?** ML training workflows benefit from clear separation between data processing, model configuration, and training orchestration. The `config/` directory enables reproducible experiments without code changes. The `scripts/` directory provides clean entry points for each stage of the workflow (train → evaluate → export).

---

## Configuration

All hyperparameters live in YAML config files under `config/`. Override by copying `default.yaml` and editing.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `base_model` | Hugging Face model ID or local path | `facebook/opt-350m` |
| `dataset_name` | Hugging Face dataset ID | `timdettmers/openassistant-guanaco` |
| `lora.r` | LoRA rank (adapter capacity) | `16` |
| `lora.alpha` | Scaling factor (effective scale = alpha / r) | `32` |
| `lora.dropout` | Dropout on LoRA layers | `0.05` |
| `lora.target_modules` | Which model layers to adapt | `["q_proj", "v_proj"]` |
| `lora.use_dora` | Enable DoRA (weight-decomposed LoRA) | `false` |
| `quantization.enabled` | Enable 4-bit quantization (QLoRA) | `false` |
| `training.learning_rate` | Optimizer learning rate | `3e-4` |
| `training.num_epochs` | Number of training epochs | `1` |
| `training.per_device_train_batch_size` | Batch size per GPU | `4` |
| `training.gradient_accumulation_steps` | Gradient accumulation steps | `4` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows six sequential steps:

1. **Load Base Model and Tokenizer** — Download a pre-trained causal LM. With QLoRA, the model is loaded in 4-bit NF4 precision and prepared for k-bit training.

2. **Configure LoRA Adapter** — Define adapter rank, scaling, target modules, and optionally enable DoRA.

3. **Apply Adapter to Model** — Inject low-rank matrices into the target modules. The base model weights are frozen; only the adapter parameters (typically <1% of total) are trainable.

4. **Prepare Dataset** — Load and tokenize the dataset for causal language modeling (`labels = input_ids`).

5. **Train the Adapter** — Run training via the Hugging Face `Trainer` with the configured hyperparameters.

6. **Save Adapter Weights** — Save only the adapter checkpoint (a few MB) to disk.

### After Training

```bash
# Generate text with the trained adapter
python scripts/evaluate.py \
    --base_model facebook/opt-350m \
    --adapter_path ./outputs \
    --prompt "Once upon a time"

# Merge adapter into base model for deployment
python scripts/export.py \
    --base_model facebook/opt-350m \
    --adapter_path ./outputs \
    --merged_output ./merged_model
```

### Advanced Options

- **DoRA** — Set `lora.use_dora: true` in config for Weight-Decomposed LoRA, which decomposes weights into magnitude and direction for improved training.
- **Custom target modules** — Adapt MLP layers too by adding `gate_proj`, `up_proj`, `down_proj` to `lora.target_modules`.
- **Gated models** — Set `HF_TOKEN` environment variable for models like LLaMA that require authentication.

---

## References

- [PEFT Library (Hugging Face)](https://github.com/huggingface/peft) — Source implementation
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) — Original LoRA paper
- [DoRA: Weight-Decomposed Low-Rank Adaptation](https://arxiv.org/abs/2402.09353) — DoRA paper
- [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314) — QLoRA paper
- [PEFT Documentation](https://huggingface.co/docs/peft)

---

## License

Apache 2.0
