# Unsloth Integration

This document provides quick reference for using Unsloth fine-tuning in this project.

## Quick Start

### Installation

Unsloth requires additional dependencies. For production use, it's recommended to pin to a specific version:

```bash
# For production: pin to a specific commit or release tag
# Check https://github.com/unslothai/unsloth/releases for available versions
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git@main"

# Note: For reproducibility and security, consider pinning to a specific commit SHA:
# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git@<commit-sha>"
```

Or use the provided requirements.txt (which uses the colab-new branch):

```bash
pip install -r requirements.txt
```

**Security Note**: The requirements.txt uses the mutable `colab-new` branch for convenience. For production deployments, update requirements.txt to pin to a specific commit SHA or release tag.

### Basic Training

```bash
# Train with Unsloth (2-5x faster than standard LoRA)
python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

### Mobile Export

```bash
# Export trained model for mobile deployment
python examples/export_for_mobile.py \
    --model-path ./outputs/unsloth/final_model \
    --output-path ./outputs/mobile \
    --quantization q4_k_m
```

### Complete Workflow

```bash
# Run complete workflow: training + export
python examples/complete_unsloth_workflow.py
```

## Key Features

- **2-5x Faster Training**: Optimized kernels for faster fine-tuning
- **80% Less Memory**: Efficient quantization and memory management
- **Mobile Export**: GGUF export for Android/iOS deployment
- **Sequence Packing**: Optional 3x speedup for training
- **Compatible**: Works with all LoRA variants

## Configuration

Key configuration options in `configs/unsloth_config.yaml`:

```yaml
unsloth:
  max_seq_length: 2048        # Context length
  r: 16                       # LoRA rank
  lora_alpha: 16              # LoRA alpha
  lora_dropout: 0             # Dropout (0 recommended)
  load_in_4bit: true          # 4-bit quantization
  use_gradient_checkpointing: "unsloth"  # Memory optimization
  
training:
  packing: false              # Enable for 3x speedup
```

## API Usage

```python
from src.methods.unsloth import UnslothTrainer

# Initialize trainer
trainer = UnslothTrainer(
    model_name="unsloth/tinyllama-bnb-4bit",
    max_seq_length=2048,
    lora_r=16,
)

# Load model and setup LoRA
trainer.load_model()
trainer.setup_lora()

# Train
trainer.train(dataset)

# Save (multiple formats)
trainer.save_model("./output", save_method="merged_16bit")

# Export for mobile
trainer.export_for_mobile("./mobile", quantization="q4_k_m")
```

## Model Selection

Unsloth provides pre-quantized models for faster loading:

- `unsloth/tinyllama-bnb-4bit` - 1.1B params, fast, good for testing
- `unsloth/llama-3-8b-bnb-4bit` - 8B params, high quality
- `unsloth/mistral-7b-bnb-4bit` - 7B params, balanced
- `unsloth/Phi-3-mini-4k-instruct` - 3.8B params, efficient

Or use any HuggingFace model (will be quantized automatically).

## Quantization Options

For mobile deployment:

| Method | Size | Quality | Use Case |
|--------|------|---------|----------|
| `q4_k_m` | ~40% | Good | Recommended for mobile |
| `q5_k_m` | ~50% | Better | High-end mobile devices |
| `q8_0` | ~70% | Best | Desktop/server |
| `f16` | 100% | Perfect | No quantization |

## Performance Tips

1. **Use Pre-quantized Models**: Start with `unsloth/*-bnb-4bit` models
2. **Enable Sequence Packing**: Set `packing: true` for 3x speedup
3. **Adjust Batch Size**: Increase if you have memory headroom
4. **Use Gradient Checkpointing**: Set to "unsloth" for 30% memory reduction
5. **Optimize Context Length**: Shorter = faster (512-1024 for mobile)

## Troubleshooting

### ImportError: No module named 'unsloth'

Install Unsloth. For production, pin to a specific version:
```bash
# For development/testing
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git@main"

# For production (recommended): pin to a specific commit SHA or release tag
# pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git@<commit-sha>"
# Check https://github.com/unslothai/unsloth/releases for available versions
```

### CUDA Out of Memory

1. Reduce `per_device_train_batch_size`
2. Increase `gradient_accumulation_steps`
3. Reduce `max_seq_length`
4. Enable gradient checkpointing

### Slow Training

1. Enable sequence packing (`packing: true`)
2. Use pre-quantized models
3. Increase batch size if possible
4. Check GPU utilization

## References

- [Unsloth Documentation](https://docs.unsloth.ai)
- [Mobile Deployment Guide](../docs/MOBILE_DEPLOYMENT.md)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [LoRA Hyperparameters Guide](https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide)

## Support

For Unsloth-specific issues, see:
- [Unsloth Issues](https://github.com/unslothai/unsloth/issues)
- [Troubleshooting Guide](https://docs.unsloth.ai/basics/inference-and-deployment/troubleshooting-inference)

For project-specific issues:
- [Project Issues](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
