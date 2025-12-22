# Official Unsloth Fine-Tuning Guide

> **IMPORTANT**: This repository now follows the **official Unsloth patterns** from [docs.unsloth.ai](https://docs.unsloth.ai/get-started/fine-tuning-llms-guide). We have eliminated custom workarounds and complex patches.

## What Changed?

### ✅ Old Approach (DEPRECATED)
- Custom `UnslothTrainer` class
- Module-level Triton patches
- `sitecustomize.py` workaround
- Complex initialization

### ✅ New Approach (OFFICIAL)
- Direct `FastLanguageModel.from_pretrained()`
- Standard HuggingFace `Trainer`
- No workarounds - Unsloth handles compatibility
- Clean, simple, reliable

---

## Quick Start

### 1. Simple Colab Example (Recommended for beginners)

Open the official example notebook:

```bash
# Python script version
python examples/train_unsloth_official.py \
  --model-name "unsloth/TinyLlama-1.1B-Chat" \
  --num-samples 100 \
  --num-epochs 1 \
  --test-inference
```

### 2. Core Pattern

```python
from unsloth import FastLanguageModel
from transformers import TrainingArguments, Trainer
import torch

# 1️⃣ Load Model (Unsloth handles all compatibility)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/TinyLlama-1.1B-Chat",
    max_seq_length = 2048,
    load_in_4bit = True,  # QLoRA (memory efficient)
)

# 2️⃣ Setup LoRA
from unsloth import get_peft_model
model = get_peft_model(
    model,
    r = 16,
    lora_alpha = 16,
    target_modules = ["q_proj", "v_proj"],
    lora_dropout = 0.05,
    use_gradient_checkpointing = "unsloth",
)

# 3️⃣ Configure Training (standard HuggingFace)
training_args = TrainingArguments(
    output_dir = "./outputs",
    num_train_epochs = 1,
    per_device_train_batch_size = 4,
    learning_rate = 2e-4,
    logging_steps = 10,
    save_steps = 100,
)

# 4️⃣ Train (standard HuggingFace Trainer)
trainer = Trainer(
    model = model,
    tokenizer = tokenizer,
    args = training_args,
    train_dataset = dataset,
)
trainer.train()

# 5️⃣ Inference (2x faster with Unsloth)
FastLanguageModel.for_inference(model)
outputs = model.generate(input_ids, max_new_tokens=128)
```

---

## Model Selection

Choose the right model for your use case:

| Model | Size | VRAM | Use Case |
|-------|------|------|----------|
| `unsloth/TinyLlama-1.1B-Chat` | 1.1B | ~3GB (4-bit) | Testing, mobile |
| `unsloth/Llama-3.2-1B-Instruct` | 1B | ~3GB (4-bit) | Testing, edge |
| `unsloth/Phi-4-mini-instruct` | 3.8B | ~6GB (4-bit) | Light tasks |
| `unsloth/Gemma-2-9b-it` | 9B | ~12GB (4-bit) | Production |
| `unsloth/Llama-3.1-70B` | 70B | Requires enterprise GPU | Large-scale |

**Recommendation**: Start with `TinyLlama-1.1B` on Colab's free T4 (15GB VRAM).

---

## Training Methods

### QLoRA (Recommended for Colab)
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/TinyLlama-1.1B-Chat",
    load_in_4bit = True,  # 4-bit quantization
)
```
- **VRAM**: ~3-6GB
- **Speed**: 2-5x faster with Unsloth
- **Accuracy**: Excellent with dynamic 4-bit
- **Best for**: Colab, laptops, edge devices

### LoRA (16-bit)
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/TinyLlama-1.1B-Chat",
    load_in_16bit = True,  # 16-bit LoRA
)
```
- **VRAM**: ~6-12GB
- **Speed**: Fastest training
- **Accuracy**: Highest
- **Best for**: Servers with good VRAM

### Full Fine-tuning
```python
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/TinyLlama-1.1B-Chat",
    full_finetuning = True,  # Update all weights
)
```
- **VRAM**: ~12-24GB+
- **Speed**: Slower
- **Accuracy**: Best possible
- **Best for**: Large models on enterprise GPUs

---

## Hyperparameter Tuning

### Default Settings (Good for most cases)

```python
training_args = TrainingArguments(
    num_train_epochs = 1,                   # 1-3 epochs
    per_device_train_batch_size = 4,        # Adjust for VRAM
    gradient_accumulation_steps = 4,        # Simulates batch_size = 16
    learning_rate = 2e-4,                   # Try 1e-4, 5e-5
    warmup_steps = 10,                      # 5-10% of total steps
    logging_steps = 10,                     # Log frequency
    save_steps = 100,                       # Checkpoint frequency
    weight_decay = 0.01,                    # Regularization
)
```

### Fine-tuning Learning Rate
- **2e-4**: Default, works well
- **1e-4**: Slower but more conservative
- **5e-5**: Very slow, careful learning
- **1e-3**: Too fast, may diverge

### Training Loss
- **Good**: 0.5 - 1.0 (depends on task)
- **Bad**: Not decreasing (learning rate too low or data mismatch)
- **Warning**: Goes to 0 (overfitting on small datasets)

---

## Dataset Preparation

### Instruction-Following Format

```python
def format_dataset(examples, tokenizer):
    output_texts = []
    for i in range(len(examples["instruction"])):
        text = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{examples["instruction"][i]}

### Input:
{examples["input"][i]}

### Response:
{examples["output"][i]}"""
        output_texts.append(text)
    return {"text": output_texts}

# Apply formatting
dataset = dataset.map(lambda x: format_dataset(x, tokenizer), batched=True)
```

### Recommended Datasets
- **Alpaca**: Generic instruction-following (tatsu-lab/alpaca)
- **OpenMathReasoning**: Math reasoning (unsloth/OpenMathReasoning-mini)
- **FineTome**: General knowledge (mlabonne/FineTome-100k)
- **Custom data**: Your own QA pairs

---

## Troubleshooting

### ImportError with Triton
**Solution**: Already handled by Unsloth! No manual patches needed.

```python
# ✅ WORKS - No patches needed
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(...)
```

### Out of Memory (OOM)
1. Reduce `per_device_train_batch_size` (e.g., 2 or 1)
2. Increase `gradient_accumulation_steps` instead
3. Use `load_in_4bit = True` (QLoRA)
4. Reduce `max_seq_length`
5. Use smaller model

### Training loss not decreasing
1. Increase learning rate (try 5e-4)
2. Check dataset formatting
3. Verify data quality
4. Reduce warmup steps

### Inference is slow
Make sure to call `FastLanguageModel.for_inference(model)`:
```python
FastLanguageModel.for_inference(model)  # 2x faster inference
outputs = model.generate(...)
```

---

## Deployment

After training, you have several options:

### 1. Merged Model (Single file)
```python
merged_model, merged_tokenizer = model.merge_and_unload()
merged_model.save_pretrained("./merged_model")
```

### 2. LoRA Adapter (Small file, ~100MB)
```python
model.save_pretrained("./lora_model")
tokenizer.save_pretrained("./lora_model")
```

### 3. Export for Mobile (ExecuTorch)
```bash
# Uses QAT for phone deployment
python -m executorch.examples.models.qwen3.export_model ...
```

See: [Official Phone Deployment Guide](https://docs.unsloth.ai/new/deploy-llms-phone-unsloth)

---

## Example Workflows

### Minimal (1 GPU, Colab)
```bash
python examples/train_unsloth_official.py \
  --model-name "unsloth/TinyLlama-1.1B-Chat" \
  --num-samples 100 \
  --batch-size 4 \
  --num-epochs 1
```

### Production (Multiple GPUs)
```bash
python examples/train_unsloth_official.py \
  --model-name "unsloth/Llama-3.1-8B-Instruct" \
  --num-samples 10000 \
  --batch-size 8 \
  --gradient-accumulation-steps 2 \
  --num-epochs 3 \
  --learning-rate 1e-4
```

### Phone Deployment
```bash
# See: notebooks/unsloth_phone_deployment.ipynb
# Uses: qat_scheme = "phone-deployment"
# Exports: .pte file for iOS/Android
```

---

## Official Resources

- **Fine-tuning Guide**: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
- **Model Selection**: https://docs.unsloth.ai/get-started/what-model-should-i-use
- **Hyperparameters**: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- **Phone Deployment**: https://docs.unsloth.ai/new/deploy-llms-phone-unsloth
- **All Models**: https://docs.unsloth.ai/get-started/all-our-models
- **Inference**: https://docs.unsloth.ai/basics/inference-and-deployment

---

## Why This Works

Unsloth's approach is battle-tested and production-ready:

✅ **Handles compatibility internally** - No manual patches needed  
✅ **Optimized for edge cases** - Works on Colab, laptops, servers  
✅ **Official support** - Full Unsloth team backing  
✅ **Proven performance** - Used by thousands in production  
✅ **Clean codebase** - Standard Hugging Face patterns  

---

## Support

- **Discord**: https://discord.gg/unsloth
- **GitHub**: https://github.com/unslothai/unsloth
- **Docs**: https://docs.unsloth.ai/
- **Reddit**: https://www.reddit.com/r/unsloth/

---

*Last Updated: December 22, 2025*  
*Following: Official Unsloth v2.0 Patterns*
