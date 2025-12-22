# Quick Reference Guide

## Installation

```bash
git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git
cd VSML_Fine_Tuning
pip install -r requirements.txt
```

## Quick Commands

### Train with LoRA
```bash
python examples/train_lora.py
```

### Train with QLoRA (Memory Efficient)
```bash
python examples/train_qlora.py
```

### Run Benchmarks
```bash
python examples/run_benchmark.py --methods lora qlora --max-samples 100
```

### Custom Configuration
```bash
python examples/train_lora.py --config configs/lora_config.yaml
```

## Common Parameters

### LoRA
- `r`: Rank (4-64), default 8
- `lora_alpha`: Alpha parameter, default 16
- `target_modules`: Layers to adapt, default `[q_proj, v_proj]`

### Training
- `learning_rate`: LR, default 2e-4
- `num_train_epochs`: Epochs, default 3
- `per_device_train_batch_size`: Batch size, default 4
- `gradient_accumulation_steps`: Accumulation, default 4

## File Structure

```
├── src/
│   ├── methods/      # LoRA, QLoRA, DPO implementations
│   ├── data/         # Dataset loading
│   ├── evaluation/   # Evaluation & benchmarking
│   └── utils/        # Config, logging utilities
├── configs/          # YAML configurations
├── examples/         # Training scripts
├── docs/            # Documentation
└── tests/           # Unit tests
```

## Configuration Files

- `configs/lora_config.yaml` - Standard LoRA
- `configs/qlora_config.yaml` - 4-bit quantized LoRA
- `configs/dpo_config.yaml` - Direct Preference Optimization

## Key Classes

### LoRATrainer
```python
from src.methods.lora import LoRATrainer

trainer = LoRATrainer(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
trainer.load_model()
trainer.setup_lora()
trainer.train(dataset)
```

### QLoRATrainer
```python
from src.methods.qlora import QLoRATrainer

trainer = QLoRATrainer(model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
trainer.load_model()  # Loads with 4-bit quantization
trainer.setup_lora()
trainer.train(dataset)
```

### DatasetLoader
```python
from src.data.loader import DatasetLoader

loader = DatasetLoader()
dataset = loader.load("tatsu-lab/alpaca", max_samples=1000)
dataset = loader.prepare_instruction_dataset(dataset)
```

### BenchmarkRunner
```python
from src.evaluation.benchmark import BenchmarkRunner

runner = BenchmarkRunner(output_dir="./results")
metrics = runner.run_benchmark(
    method_name="LoRA",
    trainer=trainer,
    train_dataset=train_data,
    eval_dataset=eval_data,
    training_config={...}
)
```

## Troubleshooting

### Out of Memory
```yaml
# Reduce batch size
training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 16
```

### Slow Training
```yaml
# Increase batch size if memory allows
training:
  per_device_train_batch_size: 8
  gradient_accumulation_steps: 2
```

### Poor Quality
```yaml
# Increase LoRA rank
lora:
  r: 16
  lora_alpha: 32
```

## Environment Variables

```bash
# Hugging Face token
export HF_TOKEN="your_token_here"

# Cache directory
export HF_HOME="/path/to/cache"

# CUDA device
export CUDA_VISIBLE_DEVICES=0
```

## Model Memory Requirements

| Model Size | LoRA | QLoRA |
|-----------|------|-------|
| 1B | 4GB | 2GB |
| 3B | 8GB | 4GB |
| 7B | 16GB | 8GB |
| 13B | 32GB | 16GB |

## Learning Rates

| Method | Recommended LR |
|--------|---------------|
| LoRA | 1e-4 to 3e-4 |
| QLoRA | 1e-4 to 2e-4 |
| DPO | 5e-6 to 5e-5 |

## Useful Links

- [Getting Started](docs/getting_started.md)
- [Method Comparison](docs/method_comparison.md)
- [Configuration Guide](docs/configuration.md)
- [FAQ](docs/faq.md)
- [Reproducibility](docs/reproducibility.md)

## Example: Custom Dataset

```python
from datasets import Dataset
from src.data.loader import DatasetLoader

# Create dataset
data = [
    {"instruction": "Question here", "input": "", "output": "Answer here"},
    # ... more examples
]
dataset = Dataset.from_list(data)

# Prepare for training
loader = DatasetLoader()
prepared = loader.prepare_instruction_dataset(dataset)

# Train
from src.methods.lora import LoRATrainer
trainer = LoRATrainer()
trainer.load_model()
trainer.setup_lora()
trainer.train(prepared)
```

## Example: Evaluation

```python
from src.evaluation.evaluator import ModelEvaluator

evaluator = ModelEvaluator(model, tokenizer)

# Calculate perplexity
ppl = evaluator.evaluate_perplexity(eval_dataset)

# Test generation
prompts = ["Explain AI in simple terms."]
outputs = evaluator.evaluate_generation(prompts)

# Get metrics
metrics = evaluator.get_metrics()
print(metrics.to_dict())
```

## Tips

1. **Start small**: Use 100-1000 samples for experimentation
2. **Monitor memory**: Use `nvidia-smi` to watch GPU usage
3. **Save checkpoints**: Enable regular checkpointing
4. **Version control**: Keep configs in git
5. **Test quickly**: Use short epochs first

## Support

- GitHub Issues: [Report bugs](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
- Documentation: Check `/docs` directory
- Examples: See `/examples` directory
