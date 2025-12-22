# Reproducibility Checklist

Ensuring reproducibility is critical for research and production ML. This checklist helps you create reproducible fine-tuning experiments.

## ✅ Environment Setup

- [ ] **Python Version**: Document exact Python version (e.g., 3.10.12)
- [ ] **Dependencies**: Use `requirements.txt` with pinned versions
- [ ] **Hardware**: Document GPU type, VRAM, CUDA version
- [ ] **Operating System**: Note OS and version
- [ ] **Random Seeds**: Set all random seeds (PyTorch, NumPy, Python)

### Example: Document Environment

```bash
# Save environment info
python --version > environment.txt
pip freeze >> environment.txt
nvidia-smi >> environment.txt
uname -a >> environment.txt
```

## ✅ Configuration Management

- [ ] **Save Configuration**: Use YAML configs, version control them
- [ ] **Config Versioning**: Include config hash or timestamp
- [ ] **No Hard-Coded Values**: All hyperparameters in config files
- [ ] **Document Defaults**: Note any implicit defaults used

### Example: Configuration Tracking

```yaml
experiment:
  name: "lora-tinyllama-alpaca-v1"
  timestamp: "2024-12-16T10:00:00Z"
  config_hash: "a1b2c3d4"  # Git commit or config hash
  
reproducibility:
  seed: 42
  deterministic: true
```

## ✅ Data Management

- [ ] **Dataset Version**: Note exact dataset version/commit
- [ ] **Data Splits**: Document train/val/test split strategy
- [ ] **Preprocessing**: Document all preprocessing steps
- [ ] **Data Order**: Use fixed random seed for shuffling
- [ ] **Sample Selection**: Document sampling strategy if using subset

### Example: Data Reproducibility

```python
from datasets import load_dataset

# Load specific revision
dataset = load_dataset(
    "tatsu-lab/alpaca",
    revision="main",  # Specific commit or tag
    split="train"
)

# Fixed split with seed
dataset = dataset.shuffle(seed=42)
train_dataset = dataset.select(range(900))
eval_dataset = dataset.select(range(900, 1000))

# Save split indices
import json
with open("data_splits.json", "w") as f:
    json.dump({
        "train_indices": list(range(900)),
        "eval_indices": list(range(900, 1000)),
        "seed": 42
    }, f)
```

## ✅ Model Configuration

- [ ] **Model Version**: Document exact model ID and revision
- [ ] **Initialization**: Note initialization strategy
- [ ] **LoRA Configuration**: Document all PEFT parameters
- [ ] **Quantization**: If using QLoRA, document all quantization settings

### Example: Model Tracking

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    revision="fe8a4ea1ffedaf415f4da2f062534de366a451e6",  # Specific commit
    torch_dtype=torch.float16,
)

# Save model info
model_info = {
    "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "revision": model.config._commit_hash,
    "dtype": str(model.dtype),
}
```

## ✅ Training Configuration

- [ ] **Learning Rate**: Document learning rate and schedule
- [ ] **Batch Size**: Note effective batch size (per_device × accumulation × devices)
- [ ] **Epochs**: Number of training epochs
- [ ] **Optimizer**: Optimizer type and hyperparameters
- [ ] **Gradient Clipping**: Max gradient norm if used
- [ ] **Mixed Precision**: FP16/BF16 settings

### Training Config Template

```yaml
training:
  # Optimizer
  learning_rate: 2.0e-4
  optim: "paged_adamw_8bit"
  weight_decay: 0.0
  adam_beta1: 0.9
  adam_beta2: 0.999
  adam_epsilon: 1.0e-8
  
  # Batch size
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4
  # Effective batch size = 4 * 4 = 16
  
  # Training
  num_train_epochs: 3
  max_steps: -1  # -1 means use epochs
  max_grad_norm: 0.3
  
  # Learning rate schedule
  lr_scheduler_type: "cosine"
  warmup_ratio: 0.03
  
  # Precision
  fp16: false
  bf16: true
```

## ✅ Logging and Checkpoints

- [ ] **Comprehensive Logging**: Log all important metrics
- [ ] **Save Checkpoints**: Regular checkpoint saving
- [ ] **Save Final Model**: Save final model state
- [ ] **Log Hyperparameters**: Save all configs with results
- [ ] **Git Commit**: Track code version used

### Example: Comprehensive Logging

```python
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./outputs/lora",
    logging_dir="./logs/lora",
    logging_steps=10,
    logging_first_step=True,
    save_steps=100,
    save_total_limit=3,
    save_strategy="steps",
    evaluation_strategy="steps",
    eval_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    report_to="tensorboard",  # or "wandb"
)
```

## ✅ Random Seed Management

- [ ] **Global Seed**: Set seed at the start
- [ ] **All Libraries**: Seed PyTorch, NumPy, Python random
- [ ] **Deterministic Operations**: Enable deterministic mode if needed
- [ ] **Document Limitations**: Note any non-deterministic operations

### Example: Complete Seed Setting

```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set for transformers
    import transformers
    transformers.set_seed(seed)

# Set at the very beginning
set_seed(42)
```

## ✅ Results Documentation

- [ ] **Metrics**: Log all evaluation metrics
- [ ] **Training Curves**: Save loss/metrics over time
- [ ] **System Metrics**: GPU memory, training time, etc.
- [ ] **Generated Samples**: Save example outputs
- [ ] **Comparison**: Compare against baselines

### Example: Results Structure

```
results/
├── config.yaml                    # Training configuration
├── environment.txt                # Environment details
├── metrics.json                   # Final metrics
├── training_log.txt              # Full training log
├── tensorboard_logs/             # TensorBoard events
├── checkpoints/                  # Model checkpoints
├── samples.txt                   # Generated samples
└── report.md                     # Human-readable report
```

## ✅ Testing Reproducibility

- [ ] **Run Multiple Times**: Verify results are consistent
- [ ] **Different Machines**: Test on different hardware
- [ ] **Fresh Environment**: Test from clean install
- [ ] **Document Variations**: Note any expected variations

### Testing Script

```bash
#!/bin/bash
# test_reproducibility.sh

# Run experiment 3 times with same seed
for i in 1 2 3; do
    echo "Run $i"
    python examples/train_lora.py \
        --config configs/lora_config.yaml \
        --output-dir outputs/lora_run_$i
done

# Compare results
python scripts/compare_runs.py \
    outputs/lora_run_1 \
    outputs/lora_run_2 \
    outputs/lora_run_3
```

## 📋 Pre-Experiment Checklist

Before starting an experiment:

1. ✅ Config file created and version controlled
2. ✅ Random seeds set in config
3. ✅ Dataset version documented
4. ✅ Model version documented
5. ✅ Git commit created
6. ✅ Output directory prepared
7. ✅ Logging configured

## 📋 Post-Experiment Checklist

After completing an experiment:

1. ✅ Results saved with config
2. ✅ Metrics logged
3. ✅ Model checkpoints saved
4. ✅ Environment documented
5. ✅ Generated samples saved
6. ✅ Report created
7. ✅ Results pushed to version control

## 🔍 Debugging Non-Reproducibility

If results aren't reproducible:

1. **Check Seeds**: Verify all random seeds are set
2. **Data Order**: Ensure data loading order is fixed
3. **Hardware Differences**: Note if using different GPUs
4. **Library Versions**: Compare exact package versions
5. **Non-Deterministic Ops**: Look for operations without deterministic implementation
6. **Floating Point**: Be aware FP16/BF16 may have small variations

## 📚 Additional Resources

- [PyTorch Reproducibility Guide](https://pytorch.org/docs/stable/notes/randomness.html)
- [Hugging Face Training Tips](https://huggingface.co/docs/transformers/perf_train_gpu_one)
- [ML Reproducibility Checklist](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)

## Example Complete Reproducible Experiment

See `examples/reproducible_experiment.py` for a complete example following all best practices.
