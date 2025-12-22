# Troubleshooting Out-of-Memory (OOM) Issues

This guide helps you resolve Out-of-Memory errors when fine-tuning with Unsloth or other methods.

## Quick Diagnosis

### Check Your System Resources

```bash
# Check available RAM
free -h

# Check GPU memory (if available)
nvidia-smi

# Check disk space
df -h
```

### Common OOM Symptoms

- `RuntimeError: CUDA out of memory`
- `Killed` (Linux) - Process terminated by OOM killer
- `MemoryError: Unable to allocate array`
- System freeze or crash during training

## Solutions by Priority

### 1. Use Cloud Platforms (Recommended)

**Best for:** Anyone experiencing persistent OOM issues locally

The fastest and most reliable solution is to use free cloud GPUs:

#### Google Colab (Free T4 GPU)
- **Memory:** 15GB VRAM
- **Time:** Complete fine-tuning in 10-15 minutes
- **Access:** [Unsloth Colab Notebook](https://github.com/ajay-sai/VSML_Fine_Tuning/blob/main/notebooks/unsloth_colab.ipynb)
- **Setup:** Runtime → Change runtime type → GPU (T4)

#### Kaggle Notebooks (Free T4/P100 GPU)
- **Memory:** Up to 16GB VRAM
- **Quota:** 30 hours/week GPU time
- **Access:** [Unsloth Kaggle Notebook](https://github.com/ajay-sai/VSML_Fine_Tuning/blob/main/notebooks/unsloth_kaggle.ipynb)
- **Setup:** Settings → Accelerator → GPU T4 x2

**Advantages:**
- ✅ No local installation
- ✅ Guaranteed GPU access
- ✅ Pre-configured environment
- ✅ Free to use

### 2. Use Minimal Memory Configuration

**Best for:** Testing locally with limited resources

Use our ultra-low-memory configuration:

```bash
python examples/train_unsloth.py --config configs/unsloth_minimal_config.yaml
```

**This configuration:**
- Uses smallest model (TinyLlama-1.1B, 4-bit quantized)
- Reduces batch size to 1
- Limits sequence length to 512 tokens
- Trains on only 50 samples
- Uses only 1 checkpoint

**Expected memory usage:**
- GPU: ~4-6GB VRAM
- RAM: ~8-12GB

### 3. Optimize Your Configuration

**Best for:** Fine-tuning the memory/performance tradeoff

Edit your config file (`configs/unsloth_config.yaml`) with these memory-saving options:

#### A. Reduce Batch Size
```yaml
training:
  per_device_train_batch_size: 1  # Minimum is 1
  gradient_accumulation_steps: 8  # Compensate with higher accumulation
```

#### B. Reduce Sequence Length
```yaml
unsloth:
  max_seq_length: 512  # Down from 2048
```

#### C. Reduce Dataset Size
```yaml
dataset:
  max_samples: 50  # Down from 100
```

#### D. Reduce LoRA Rank
```yaml
unsloth:
  r: 8  # Down from 16
```

#### E. Limit Checkpoints
```yaml
training:
  save_total_limit: 1  # Keep only 1 checkpoint
  save_steps: 1000  # Save less frequently
```

#### F. Use CPU Offloading (Advanced)
```yaml
training:
  # Add to training args
  gradient_checkpointing: true
  optim: "adamw_8bit"  # 8-bit optimizer
```

### 4. Close Other Applications

**Best for:** Freeing up system memory

Before training:
- Close browsers (especially Chrome/Firefox with many tabs)
- Close IDEs and editors
- Stop background applications
- Restart your system for a clean slate

```bash
# Linux: Check memory-hungry processes
ps aux --sort=-%mem | head -10

# Windows: Use Task Manager (Ctrl+Shift+Esc)
```

### 5. Upgrade Your System

**Best for:** Long-term local development

If you regularly fine-tune models locally:

#### Minimum Requirements
- **RAM:** 16GB (32GB recommended)
- **GPU:** 6GB VRAM (12GB+ recommended)
- **Storage:** 50GB free space

#### Recommended Setup
- **RAM:** 32GB+
- **GPU:** RTX 3060 (12GB), RTX 4060 Ti (16GB), or better
- **Storage:** SSD with 100GB+ free space

## Memory Requirements by Configuration

| Configuration | RAM | GPU VRAM | Training Time | Recommended For |
|--------------|-----|----------|---------------|-----------------|
| Minimal (50 samples) | 8GB | 4GB | 5 min | Quick tests |
| Standard (100 samples) | 16GB | 6GB | 10-15 min | Learning |
| Extended (1000 samples) | 32GB | 12GB | 1-2 hours | Production |
| Full Dataset | 64GB | 16GB+ | 4-8 hours | Research |

## Advanced Memory Optimization

### 1. Use Gradient Checkpointing
Trades compute for memory:
```yaml
unsloth:
  use_gradient_checkpointing: "unsloth"  # 30% memory reduction
```

### 2. Enable Mixed Precision
Automatic with Unsloth, but verify:
```python
# In code
training_args = TrainingArguments(
    fp16=True,  # For older GPUs
    bf16=True,  # For Ampere+ GPUs (better)
)
```

### 3. Use Data Streaming
For very large datasets:
```python
# In data loader
dataset = load_dataset("dataset_name", streaming=True)
```

### 4. Monitor Memory Usage
Track memory during training:
```bash
# GPU memory
watch -n 1 nvidia-smi

# System memory
watch -n 1 free -h
```

## Common Error Messages and Solutions

### `RuntimeError: CUDA out of memory`
**Solution:** Use cloud platform or reduce batch_size to 1

### `Killed` (Linux)
**Solution:** System OOM killer triggered. Add swap space or use cloud platform

### `torch.cuda.OutOfMemoryError`
**Solution:** 
```yaml
training:
  per_device_train_batch_size: 1
  gradient_accumulation_steps: 16
unsloth:
  max_seq_length: 512
```

### `Failed to allocate memory`
**Solution:** Clear cache before training:
```python
import torch
torch.cuda.empty_cache()
```

## When to Use Each Solution

```mermaid
graph TD
    A[OOM Error] --> B{Have GPU?}
    B -->|No| C[Use Colab/Kaggle]
    B -->|Yes| D{Local GPU >= 8GB?}
    D -->|No| C
    D -->|Yes| E[Try Minimal Config]
    E --> F{Still OOM?}
    F -->|Yes| C
    F -->|No| G[Success!]
```

## Getting Help

If you're still experiencing issues:

1. **Check System Requirements:**
   ```bash
   python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
   ```

2. **Share Your Configuration:**
   - OS and version
   - RAM amount
   - GPU model and VRAM
   - Config file you're using
   - Full error message

3. **Open an Issue:**
   - [GitHub Issues](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
   - Include the information above
   - Tag with `OOM` or `memory`

## Additional Resources

- [Unsloth Memory Optimization Guide](https://docs.unsloth.ai/)
- [Hugging Face Memory Management](https://huggingface.co/docs/transformers/perf_train_gpu_one)
- [PyTorch Memory Management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [VSML FAQ](faq.md)

---

**Quick Links:**
- [Google Colab Notebook](../notebooks/unsloth_colab.ipynb)
- [Kaggle Notebook](../notebooks/unsloth_kaggle.ipynb)
- [Minimal Config](../configs/unsloth_minimal_config.yaml)
- [Main README](../README.md)
