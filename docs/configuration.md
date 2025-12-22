# Configuration Guide

This guide explains how to configure fine-tuning experiments using YAML configuration files.

## Configuration Structure

Configuration files use YAML format with the following main sections:

```yaml
model:          # Model configuration
lora:           # LoRA/PEFT configuration
quantization:   # Quantization settings (QLoRA)
dpo:            # DPO-specific settings
dataset:        # Dataset configuration
training:       # Training arguments
evaluation:     # Evaluation settings
logging:        # Logging configuration
seed:           # Random seed
```

## Model Configuration

```yaml
model:
  name: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # HF model ID
  trust_remote_code: false                     # Allow custom code
  revision: null                               # Specific commit/tag (optional)
  cache_dir: null                              # Cache directory (optional)
```

**Common Models**:
- `TinyLlama/TinyLlama-1.1B-Chat-v1.0` - Small, fast, good for testing
- `mistralai/Mistral-7B-v0.1` - Excellent 7B model
- `meta-llama/Llama-2-7b-hf` - LLaMA-2 7B (requires access)
- `tiiuae/falcon-7b` - Falcon 7B

## LoRA Configuration

```yaml
lora:
  r: 8                          # LoRA rank (4-64 typical)
  lora_alpha: 16                # LoRA alpha (often 2*r)
  lora_dropout: 0.05            # Dropout (0.0-0.1)
  target_modules:               # Which layers to adapt
    - q_proj                    # Query projection
    - v_proj                    # Value projection
    - k_proj                    # Key projection (optional)
    - o_proj                    # Output projection (optional)
  bias: "none"                  # Bias handling ("none", "all", "lora_only")
  task_type: "CAUSAL_LM"        # Task type
```

### LoRA Rank (`r`)

Controls the dimensionality of LoRA matrices. Trade-offs:

| Rank | Parameters | Performance | Use Case |
|------|-----------|-------------|----------|
| 4 | Minimal | Lower | Quick experiments |
| 8 | Low | Good | Standard choice |
| 16 | Moderate | Better | Complex tasks |
| 32+ | High | Best | When you need max performance |

**Rule of thumb**: Start with r=8, increase if underfitting.

### Target Modules

Common patterns:
```yaml
# Minimal (fastest, least memory)
target_modules: [q_proj, v_proj]

# Standard (recommended)
target_modules: [q_proj, v_proj, k_proj, o_proj]

# Comprehensive (best performance)
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
```

Find available modules:
```python
from transformers import AutoModel
model = AutoModel.from_pretrained("model-name")
print([name for name, _ in model.named_modules()])
```

## Quantization Configuration (QLoRA)

```yaml
quantization:
  load_in_4bit: true                      # Enable 4-bit quantization
  bnb_4bit_compute_dtype: "float16"       # Compute dtype
  bnb_4bit_quant_type: "nf4"             # Quantization type
  bnb_4bit_use_double_quant: true        # Nested quantization
```

**Compute Dtype Options**:
- `float16`: Standard, works everywhere
- `bfloat16`: Better for Ampere GPUs (RTX 30xx+, A100)
- `float32`: No mixed precision (slow)

**Quantization Types**:
- `nf4`: NormalFloat4 (recommended, better for neural nets)
- `fp4`: Standard 4-bit float

## Dataset Configuration

```yaml
dataset:
  name: "tatsu-lab/alpaca"      # HF dataset ID or path
  split: "train"                 # Dataset split
  max_samples: 1000             # Limit samples (null for all)
  streaming: false               # Stream large datasets
  num_proc: 4                    # Parallel processing
```

**Popular Instruction Datasets**:
- `tatsu-lab/alpaca` - General instruction following
- `databricks/databricks-dolly-15k` - Diverse instructions
- `OpenAssistant/oasst1` - Conversational
- `HuggingFaceH4/ultrachat_200k` - Large chat dataset

### Custom Dataset

```yaml
dataset:
  name: "json"
  data_files: "path/to/data.json"
  split: "train"
```

Data format:
```json
[
  {"instruction": "...", "input": "...", "output": "..."},
  {"instruction": "...", "input": "...", "output": "..."}
]
```

## Training Configuration

```yaml
training:
  # Output
  output_dir: "./outputs/lora"
  
  # Training duration
  num_train_epochs: 3
  max_steps: -1                           # -1 means use epochs
  
  # Batch size
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  # Effective batch size = 4 * 4 = 16
  
  # Learning rate
  learning_rate: 0.0002                   # 2e-4
  lr_scheduler_type: "cosine"             # LR schedule
  warmup_ratio: 0.03                      # Warmup 3% of steps
  
  # Optimization
  optim: "paged_adamw_8bit"              # Optimizer
  weight_decay: 0.0
  max_grad_norm: 0.3                     # Gradient clipping
  
  # Precision
  fp16: false                             # Use FP16
  bf16: true                              # Use BF16 (better)
  
  # Sequence length
  max_seq_length: 512
  
  # Checkpointing
  save_steps: 100
  save_total_limit: 3
  
  # Logging
  logging_steps: 10
  
  # Memory optimization
  gradient_checkpointing: false           # Enable if OOM
```

### Batch Size Guide

**Effective Batch Size** = `per_device_train_batch_size` × `gradient_accumulation_steps` × `num_gpus`

| GPU VRAM | Batch Size | Gradient Acc | Effective |
|----------|-----------|--------------|-----------|
| 4GB | 1 | 16 | 16 |
| 8GB | 4 | 4 | 16 |
| 16GB | 8 | 2 | 16 |
| 24GB+ | 16 | 1 | 16 |

**Recommendations**:
- Effective batch size: 16-32 is good for most tasks
- Larger is better but with diminishing returns
- Adjust based on your GPU memory

### Learning Rate Guide

| Method | Recommended LR | Notes |
|--------|---------------|-------|
| LoRA | 1e-4 to 3e-4 | Higher than full fine-tuning |
| QLoRA | 1e-4 to 2e-4 | Similar to LoRA |
| DPO | 5e-6 to 5e-5 | Much lower |

**Tips**:
- Start with 2e-4 for LoRA
- Lower if loss is unstable
- Higher if training is too slow
- Use warmup (0.03-0.1 ratio)

### LR Schedulers

```yaml
lr_scheduler_type: "cosine"    # Recommended
# Options: linear, cosine, constant, constant_with_warmup
```

- **cosine**: Smooth decay, good default
- **linear**: Linear decay
- **constant**: No decay (with warmup)

## Evaluation Configuration

```yaml
evaluation:
  eval_steps: 100                 # Evaluate every N steps
  eval_dataset_size: 100         # Limit eval set size
  evaluation_strategy: "steps"    # "steps" or "epoch"
  metric_for_best_model: "eval_loss"
  load_best_model_at_end: true
```

## Logging Configuration

```yaml
logging:
  report_to: "tensorboard"        # Logging backend
  logging_dir: "./logs/lora"      # Log directory
  logging_steps: 10               # Log every N steps
  logging_first_step: true
```

**Report Options**:
- `none`: No logging
- `tensorboard`: TensorBoard (default)
- `wandb`: Weights & Biases (requires wandb account)
- `all`: All available backends

### Weights & Biases

```yaml
logging:
  report_to: "wandb"
  run_name: "lora-tinyllama-alpaca"

# Set environment variables:
# export WANDB_API_KEY="your-key"
# export WANDB_PROJECT="llm-finetuning"
```

## Random Seed

```yaml
seed: 42    # For reproducibility
```

## Complete Example Configurations

### Quick Experiment (Fast Iteration)

```yaml
model:
  name: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

lora:
  r: 8
  lora_alpha: 16
  target_modules: [q_proj, v_proj]

dataset:
  name: "tatsu-lab/alpaca"
  max_samples: 100              # Small subset

training:
  output_dir: "./outputs/quick_test"
  num_train_epochs: 1          # Single epoch
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2e-4
  max_seq_length: 256          # Shorter sequences
  logging_steps: 5
  save_steps: 1000             # Don't save often

seed: 42
```

### Production Training (Best Quality)

```yaml
model:
  name: "mistralai/Mistral-7B-v0.1"

lora:
  r: 16                         # Higher rank
  lora_alpha: 32
  lora_dropout: 0.05
  target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]

dataset:
  name: "tatsu-lab/alpaca"
  max_samples: null             # Full dataset

training:
  output_dir: "./outputs/production"
  num_train_epochs: 3
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 8
  learning_rate: 1e-4
  lr_scheduler_type: "cosine"
  warmup_ratio: 0.05
  max_seq_length: 512
  logging_steps: 10
  save_steps: 100
  save_total_limit: 3
  evaluation_strategy: "steps"
  eval_steps: 100
  load_best_model_at_end: true
  metric_for_best_model: "eval_loss"
  bf16: true
  gradient_checkpointing: true

evaluation:
  eval_dataset_size: 500

logging:
  report_to: "wandb"
  run_name: "mistral-7b-alpaca-production"

seed: 42
```

### Memory Constrained (4GB VRAM)

```yaml
model:
  name: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

quantization:
  load_in_4bit: true
  bnb_4bit_compute_dtype: "float16"
  bnb_4bit_quant_type: "nf4"
  bnb_4bit_use_double_quant: true

lora:
  r: 8
  lora_alpha: 16
  target_modules: [q_proj, v_proj]

dataset:
  name: "tatsu-lab/alpaca"
  max_samples: 1000

training:
  output_dir: "./outputs/qlora_4gb"
  num_train_epochs: 3
  per_device_train_batch_size: 1      # Small batch
  gradient_accumulation_steps: 16     # Large accumulation
  learning_rate: 2e-4
  max_seq_length: 256                 # Shorter sequences
  logging_steps: 10
  save_steps: 200
  bf16: true
  gradient_checkpointing: true        # Save memory

seed: 42
```

## Command Line Overrides

Override config values from command line:

```bash
python examples/train_lora.py \
  --config configs/lora_config.yaml \
  --model-name "mistralai/Mistral-7B-v0.1" \
  --output-dir "./outputs/custom" \
  --dataset-name "custom-dataset"
```

## Environment Variables

```bash
# Hugging Face cache
export HF_HOME=/path/to/cache

# Hugging Face token (for gated models)
export HF_TOKEN="your_token"

# CUDA devices
export CUDA_VISIBLE_DEVICES=0,1

# Weights & Biases
export WANDB_API_KEY="your_key"
export WANDB_PROJECT="llm-finetuning"
```

## Tips & Best Practices

1. **Start Small**: Test with small config first
2. **Version Control**: Keep configs in git
3. **Document Changes**: Comment why you changed values
4. **Experiment Tracking**: Use wandb or tensorboard
5. **Save Configs**: Save config with model outputs

## Troubleshooting

### Out of Memory
- Reduce `per_device_train_batch_size`
- Increase `gradient_accumulation_steps`
- Reduce `max_seq_length`
- Enable `gradient_checkpointing`
- Use QLoRA

### Slow Training
- Increase `per_device_train_batch_size`
- Disable `gradient_checkpointing`
- Use `bf16` on Ampere GPUs
- Reduce `logging_steps`

### Poor Performance
- Increase `r` (LoRA rank)
- More `target_modules`
- Train for more epochs
- Increase learning rate
- Use full dataset

## Additional Resources

- [Transformers Training Arguments](https://huggingface.co/docs/transformers/main_classes/trainer#transformers.TrainingArguments)
- [PEFT Configuration](https://huggingface.co/docs/peft/package_reference/config)
- [Method Comparison](method_comparison.md)
