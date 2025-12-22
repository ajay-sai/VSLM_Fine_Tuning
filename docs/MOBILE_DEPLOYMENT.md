# Mobile Deployment Guide

This guide explains how to deploy your fine-tuned models on Android and iOS devices using Unsloth's mobile export capabilities.

## Overview

Unsloth enables efficient model deployment on mobile devices by:
- Exporting models to GGUF format (compatible with llama.cpp)
- Providing optimized quantization for mobile constraints
- Supporting both Android and iOS platforms

## Prerequisites

1. **Fine-tuned Model**: Train a model using Unsloth (see [Training Guide](#training-with-unsloth))
2. **Mobile Runtime**: Choose one:
   - [llama.cpp](https://github.com/ggerganov/llama.cpp) - Cross-platform C++ library
   - [Ollama](https://ollama.ai) - Easy-to-use model runner

## Quick Start

### Step 1: Train Your Model

```bash
# Train with Unsloth (faster and more memory efficient)
python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

### Step 2: Export for Mobile

```bash
# Export to GGUF format with 4-bit quantization (recommended)
python examples/export_for_mobile.py \
    --model-path ./outputs/unsloth/final_model \
    --output-path ./outputs/mobile \
    --format gguf \
    --quantization q4_k_m
```

### Step 3: Deploy to Mobile

Choose your platform and follow the instructions below.

## Android Deployment

### Option A: Using llama.cpp Android

1. **Build llama.cpp Android**:
   ```bash
   git clone https://github.com/ggerganov/llama.cpp
   cd llama.cpp
   # Follow Android build instructions in README
   ```

2. **Transfer Model**:
   - Copy the GGUF file to your Android device
   - Place it in the app's data directory

3. **Run Inference**:
   ```java
   // Android code example
   LlamaModel model = new LlamaModel("path/to/model.gguf");
   String response = model.generate("Your prompt here");
   ```

### Option B: Using Ollama on Android

1. **Install Ollama**:
   - Download Ollama for Android
   - Follow installation instructions

2. **Import Model**:
   ```bash
   # On Android device with Ollama installed
   ollama import path/to/model.gguf
   ```

3. **Run Inference**:
   ```bash
   ollama run your-model-name "Your prompt here"
   ```

## iOS Deployment

### Option A: Using llama.cpp iOS

1. **Build llama.cpp iOS**:
   ```bash
   git clone https://github.com/ggerganov/llama.cpp
   cd llama.cpp
   # Follow iOS build instructions in README
   ```

2. **Add Model to App**:
   - Add GGUF file to Xcode project
   - Include in app bundle

3. **Run Inference**:
   ```swift
   // iOS code example
   let model = LlamaModel(modelPath: "model.gguf")
   let response = model.generate(prompt: "Your prompt here")
   ```

### Option B: Using Ollama on iOS

1. **Install Ollama**:
   - Download Ollama for iOS
   - Follow installation instructions

2. **Import Model**:
   ```bash
   # On iOS device with Ollama installed
   ollama import path/to/model.gguf
   ```

3. **Run Inference**:
   ```bash
   ollama run your-model-name "Your prompt here"
   ```

## Quantization Options

Choose the right quantization method based on your mobile device constraints:

| Method | Size | Quality | Use Case |
|--------|------|---------|----------|
| `q4_k_m` | ~40% | Good | **Recommended** - Best balance for mobile |
| `q5_k_m` | ~50% | Better | More capable devices |
| `q8_0` | ~70% | Best | High-end devices with more RAM |
| `f16` | 100% | Perfect | Testing only (too large for most mobile) |

### Size Examples (7B Model)

- **q4_k_m**: ~2.5 GB (fits most modern phones)
- **q5_k_m**: ~3.0 GB
- **q8_0**: ~5.0 GB
- **f16**: ~13 GB

## Performance Optimization

### Memory Management

```python
# Configure for mobile constraints
unsloth_config = {
    "max_seq_length": 1024,  # Shorter context for mobile
    "load_in_4bit": True,    # Use quantization
}
```

### Batch Size

For mobile inference, use batch size = 1:
```python
# Mobile-optimized generation
response = model.generate(
    prompt,
    max_new_tokens=128,  # Shorter responses for faster inference
    batch_size=1,
)
```

### Context Length

Reduce context length for mobile:
- Desktop: 2048-4096 tokens
- Mobile: 512-1024 tokens (recommended)

## Training with Unsloth

Unsloth provides 2-5x faster training with 80% less memory usage:

```python
from src.methods.unsloth import UnslothTrainer

# Initialize trainer
trainer = UnslothTrainer(
    model_name="unsloth/tinyllama-bnb-4bit",
    max_seq_length=2048,
    lora_r=16,
)

# Train
trainer.load_model()
trainer.setup_lora()
trainer.train(dataset)

# Save for mobile export
trainer.save_model("./outputs/model", save_method="merged_16bit")
```

## Model Size Recommendations

| Device | RAM | Model Size | Quantization |
|--------|-----|------------|--------------|
| Entry-level | 4-6 GB | 1-3B params | q4_k_m |
| Mid-range | 6-8 GB | 3-7B params | q4_k_m |
| High-end | 8-12 GB | 7-13B params | q5_k_m |
| Flagship | 12+ GB | 13B+ params | q8_0 |

## Troubleshooting

### Model Too Large

**Problem**: Model doesn't fit in device memory

**Solutions**:
1. Use more aggressive quantization (`q4_k_m` → `q4_k_s`)
2. Use smaller base model (7B → 3B → 1B)
3. Reduce context length

### Slow Inference

**Problem**: Generation is too slow on mobile

**Solutions**:
1. Reduce `max_new_tokens`
2. Use smaller context window
3. Enable CPU optimizations in llama.cpp
4. Consider using smaller model

### Out of Memory

**Problem**: App crashes with OOM

**Solutions**:
1. Reduce `max_seq_length` during export
2. Use more aggressive quantization
3. Clear device cache before loading model
4. Use memory-mapped file loading

## Advanced Features

### Multi-GPU Training (Desktop)

Train faster before mobile deployment:

```bash
# Use DDP for multi-GPU training
CUDA_VISIBLE_DEVICES=0,1 python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

See: [Multi-GPU Training Guide](https://docs.unsloth.ai/basics/multi-gpu-training-with-unsloth)

### Sequence Packing

Speed up training by 3x:

```yaml
# In unsloth_config.yaml
training:
  packing: true  # Enable sequence packing
```

See: [Faster Training with Packing](https://docs.unsloth.ai/new/3x-faster-training-packing)

## Testing Before Mobile Deployment

Test your model locally before deploying:

```bash
# Test with llama.cpp on desktop
./llama.cpp/main -m outputs/mobile/model.gguf -p "Test prompt" -n 100

# Test with Ollama on desktop
ollama run model "Test prompt"
```

## Additional Resources

- **Unsloth Mobile Guide**: https://docs.unsloth.ai/new/deploy-llms-phone
- **llama.cpp Documentation**: https://github.com/ggerganov/llama.cpp
- **Ollama Documentation**: https://ollama.ai/docs
- **Unsloth Inference Guide**: https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference

## Example Workflow

Complete workflow from training to mobile:

```bash
# 1. Train model with Unsloth
python examples/train_unsloth.py --config configs/unsloth_config.yaml

# 2. Export for mobile
python examples/export_for_mobile.py \
    --model-path ./outputs/unsloth/final_model \
    --output-path ./outputs/mobile \
    --quantization q4_k_m

# 3. Test locally
ollama import ./outputs/mobile/model.gguf my-model
ollama run my-model "Test prompt"

# 4. Transfer to mobile device
adb push ./outputs/mobile/model.gguf /sdcard/models/  # Android
# or use iTunes/Finder for iOS

# 5. Run on mobile
# Use llama.cpp or Ollama mobile app
```

## Best Practices

1. **Start Small**: Begin with 1-3B parameter models
2. **Test Locally**: Validate model quality before mobile deployment
3. **Monitor Memory**: Track peak memory usage during inference
4. **Optimize Context**: Use shortest context that works for your use case
5. **Profile Performance**: Measure inference speed on target devices
6. **Version Control**: Keep track of quantization settings and model versions

## Support

For issues and questions:
- **Unsloth**: https://github.com/unslothai/unsloth/issues
- **This Project**: https://github.com/ajay-sai/VSML_Fine_Tuning/issues

## License

This guide is part of the VSML Fine-Tuning project, licensed under MIT.
