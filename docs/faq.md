# Frequently Asked Questions (FAQ)

## General Questions

### Q: What is parameter-efficient fine-tuning?

**A**: Parameter-efficient fine-tuning (PEFT) methods allow you to adapt large language models while only training a small fraction of parameters. Instead of updating all billions of parameters, methods like LoRA train only millions of additional parameters, reducing memory, compute, and time requirements by 90%+ while maintaining comparable performance.

### Q: Which method should I use?

**A**: Quick decision guide:
- **LoRA**: Best for most use cases. Fast, efficient, well-tested.
- **QLoRA**: When you have limited GPU memory (<8GB) or want to fine-tune larger models.
- **DPO**: When you have preference data and need alignment/safety improvements.

See [Method Comparison](method_comparison.md) for detailed comparison.

### Q: Can I use this on CPU?

**A**: Technically yes, but not recommended. Training will be 10-100x slower. QLoRA specifically requires CUDA. For CPU-only setups, consider using smaller models or standard LoRA with very small batch sizes.

## Installation & Setup

### Q: Installation fails with "No matching distribution for torch"

**A**: Install PyTorch first:
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Then install other requirements
pip install -r requirements.txt
```

### Q: bitsandbytes installation fails

**A**: bitsandbytes requires CUDA. Solutions:
1. Ensure CUDA toolkit is installed: `nvcc --version`
2. Install from source: `pip install bitsandbytes --no-binary bitsandbytes`
3. Use pre-compiled wheels for your platform
4. If on Windows, use WSL2 or Docker

### Q: How do I check if CUDA is working?

**A**: Run:
```python
import torch
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"CUDA version: {torch.version.cuda}")
print(f"Device count: {torch.cuda.device_count()}")
print(f"Device name: {torch.cuda.get_device_name(0)}")
```

## Training Issues

### Q: CUDA Out of Memory error

**A**: Try these solutions in order:

1. **Reduce batch size**:
```yaml
training:
  per_device_train_batch_size: 2  # or 1
  gradient_accumulation_steps: 8  # increase to maintain effective batch size
```

2. **Reduce sequence length**:
```yaml
training:
  max_seq_length: 256  # from 512
```

3. **Enable gradient checkpointing**:
```yaml
training:
  gradient_checkpointing: true
```

4. **Use QLoRA instead of LoRA**

5. **Use smaller model or less data**

### Q: Training is very slow

**A**: Check:
1. **GPU utilization**: Run `nvidia-smi` in another terminal. Should be >80%.
2. **Batch size**: If GPU utilization is low, increase batch size.
3. **Data loading**: Increase `num_workers` if CPU-bound.
4. **Mixed precision**: Ensure FP16 or BF16 is enabled.
5. **Hardware**: Training on CPU is 10-100x slower.

### Q: Loss is not decreasing / Model not learning

**A**: Troubleshooting steps:

1. **Check learning rate**: Try 1e-4 to 2e-4 for LoRA
2. **Verify data**: Print first few examples, ensure format is correct
3. **Check LoRA rank**: Try increasing rank (r=16 or r=32)
4. **Warmup**: Ensure warmup_ratio > 0 (e.g., 0.03)
5. **Gradient clipping**: Check max_grad_norm (0.3 to 1.0)
6. **Batch size**: Effective batch size should be 8-32+

### Q: Training crashes after some steps

**A**: Common causes:
1. **Memory leak**: Clear CUDA cache periodically
2. **Invalid data**: Check for NaN values or corrupted samples
3. **Checkpoint saving**: Ensure enough disk space
4. **Driver issues**: Update NVIDIA drivers

## Model & Data Questions

### Q: Can I use my own dataset?

**A**: Yes! Format your data as:
```python
from datasets import Dataset

data = [
    {"instruction": "What is ML?", "input": "", "output": "Machine learning..."},
    {"instruction": "Summarize:", "input": "Long text...", "output": "Summary..."},
]

dataset = Dataset.from_list(data)
```

Or load from CSV/JSON:
```python
from datasets import load_dataset

dataset = load_dataset("csv", data_files="my_data.csv")
```

### Q: Can I use a different base model?

**A**: Yes! Most decoder-only models work:
- LLaMA/LLaMA-2 family
- Mistral/Mixtral
- GPT-2/GPT-J/GPT-NeoX
- Falcon
- MPT
- Phi models

Just change `model_name` in config:
```yaml
model:
  name: "mistralai/Mistral-7B-v0.1"
```

### Q: How much data do I need?

**A**: Depends on task:
- **General instruction following**: 1,000-10,000 examples
- **Task-specific**: 100-1,000 examples may be enough
- **Domain adaptation**: 500-5,000 examples
- **Style transfer**: 100-500 examples

More data generally helps, but quality > quantity.

### Q: Should I use the full dataset or a subset?

**A**: For experimentation, start with a subset (1000 examples). Once you're happy with hyperparameters, scale to full dataset. Benefits:
- Faster iteration
- Find issues early
- Save compute costs

## Evaluation & Results

### Q: How do I evaluate my fine-tuned model?

**A**: Use the evaluation utilities:
```python
from src.evaluation.evaluator import ModelEvaluator

evaluator = ModelEvaluator(model, tokenizer)
perplexity = evaluator.evaluate_perplexity(eval_dataset)
generations = evaluator.evaluate_generation(prompts)
```

Or run benchmarks:
```bash
python examples/run_benchmark.py --methods lora
```

### Q: What's a good perplexity score?

**A**: Depends on the task and model:
- TinyLlama base: ~15-20
- After fine-tuning: ~8-12 (lower is better)
- Well-trained large models: ~5-8

But perplexity alone doesn't tell the whole story. Also evaluate:
- Generation quality (manual inspection)
- Task-specific metrics
- Human evaluation

### Q: How do I know if training was successful?

**A**: Check:
1. **Loss decreased**: Training loss should go down
2. **Perplexity improved**: Lower than base model
3. **Generations make sense**: Test on sample prompts
4. **Task performance**: Measure on your specific task

### Q: Results are not reproducible

**A**: See [Reproducibility Checklist](reproducibility.md). Key points:
- Set all random seeds
- Use same data order
- Document environment
- Use deterministic operations

## Advanced Usage

### Q: Can I merge LoRA weights into base model?

**A**: Yes:
```python
from peft import PeftModel
import torch

# Load base model and adapter
base_model = AutoModelForCausalLM.from_pretrained("base-model")
model = PeftModel.from_pretrained(base_model, "path/to/adapter")

# Merge and save
merged_model = model.merge_and_unload()
merged_model.save_pretrained("path/to/merged")
```

### Q: Can I use multiple LoRA adapters?

**A**: Yes, you can train multiple adapters and swap them:
```python
# Train adapter 1 for task A
# Train adapter 2 for task B

# Use adapter 1
model = PeftModel.from_pretrained(base_model, "adapter1")

# Switch to adapter 2
model.load_adapter("adapter2", adapter_name="task_b")
model.set_adapter("task_b")
```

### Q: How do I deploy my fine-tuned model?

**A**: Options:
1. **Local inference**: Load model + adapter, run locally
2. **Hugging Face Spaces**: Deploy as Gradio/Streamlit app
3. **API**: Use FastAPI or similar to create API
4. **Merge & quantize**: Merge adapter, quantize for production

See deployment examples in `examples/deployment/`.

### Q: Can I continue training from a checkpoint?

**A**: Yes:
```python
trainer.train(resume_from_checkpoint="path/to/checkpoint")
```

Or in script:
```bash
python examples/train_lora.py --resume-from-checkpoint outputs/lora/checkpoint-100
```

## Performance Optimization

### Q: How can I speed up training?

**A**: Optimization strategies:

1. **Use larger batch size** (if memory allows)
2. **Enable BF16** (faster than FP16 on Ampere GPUs)
3. **Gradient checkpointing** (trades compute for memory)
4. **Flash Attention** (if model supports it)
5. **Better hardware** (A100 > V100 > A10 > T4)

### Q: I'm getting Out-of-Memory (OOM) errors. What should I do?

**A**: OOM errors are common when fine-tuning locally. We have comprehensive solutions:

**🌩️ Recommended: Use Cloud Platforms (Free GPU)**
- **Google Colab**: [Open Unsloth Colab Notebook](https://github.com/ajay-sai/VSML_Fine_Tuning/blob/main/notebooks/unsloth_colab.ipynb)
  - Free T4 GPU (15GB VRAM)
  - Complete fine-tuning in 10-15 minutes
- **Kaggle**: [Open Unsloth Kaggle Notebook](https://github.com/ajay-sai/VSML_Fine_Tuning/blob/main/notebooks/unsloth_kaggle.ipynb)
  - Free T4/P100 GPU (up to 16GB VRAM)
  - 30 hours/week GPU time

**💻 If Training Locally:**
```bash
# Use minimal memory configuration
python examples/train_unsloth.py --config configs/unsloth_minimal_config.yaml
```

**📚 For detailed troubleshooting:** See [Troubleshooting OOM Guide](TROUBLESHOOTING_OOM.md)

### Q: How can I reduce memory usage?

**A**: Memory optimization strategies:

1. **Use Unsloth** (2-5x faster, 80% less memory)
2. **Use QLoRA** (50-75% reduction vs standard LoRA)
3. **Reduce batch size** + increase gradient accumulation
4. **Reduce sequence length** (e.g., 512 instead of 2048)
5. **Gradient checkpointing**
6. **8-bit optimizers** (already default)
7. **Limit dataset size** (use max_samples parameter)

See [Troubleshooting OOM Guide](TROUBLESHOOTING_OOM.md) for complete details.

### Q: What hardware do I need?

**A**: Minimum requirements by model size:

| Model Size | LoRA | QLoRA |
|-----------|------|-------|
| 1-3B (TinyLlama) | 8GB | 4GB |
| 7B (Mistral) | 24GB | 12GB |
| 13B | 40GB | 20GB |
| 70B | 160GB+ | 80GB |

## Troubleshooting

### Q: "RuntimeError: CUDA error: invalid device ordinal"

**A**: GPU not found or wrong GPU ID. Check:
```bash
nvidia-smi  # See available GPUs
export CUDA_VISIBLE_DEVICES=0  # Use GPU 0
```

### Q: "OSError: [Errno 28] No space left on device"

**A**: Out of disk space. Check:
```bash
df -h  # Check disk usage
```

Clear cache:
```bash
rm -rf ~/.cache/huggingface/transformers/
```

Or set cache directory:
```bash
export HF_HOME=/path/to/large/disk
```

### Q: "Connection error" when downloading models

**A**: Network issues or Hugging Face down. Solutions:
1. Wait and retry
2. Download manually and load locally
3. Use `export HF_ENDPOINT=https://hf-mirror.com` (for mirrors)
4. Check firewall/proxy settings

### Q: Training works but generation is gibberish

**A**: Possible causes:
1. **Undertrained**: Train for more epochs
2. **Wrong prompt format**: Match training format
3. **Overfitted**: Reduce training or use regularization
4. **Temperature too high**: Lower temperature (0.7 → 0.3)

## Getting Help

### Q: Where can I get more help?

**A**: Resources:
1. **GitHub Issues**: [Report bugs or ask questions](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
2. **Documentation**: Check other docs in `/docs`
3. **Hugging Face Forums**: [Community discussions](https://discuss.huggingface.co/)
4. **Discord**: Many ML communities have helpful Discord servers

### Q: How can I contribute?

**A**: Contributions welcome! Ways to help:
1. Report bugs
2. Improve documentation
3. Add new methods
4. Share benchmark results
5. Create tutorials

See CONTRIBUTING.md for guidelines.

### Q: Is this production-ready?

**A**: This framework is designed for:
- ✅ Research and experimentation
- ✅ Learning and education
- ✅ Prototyping
- ⚠️ Production (with additional testing and optimization)

For production, consider:
- Comprehensive testing
- Error handling and monitoring
- Optimization for your specific use case
- Security review
- Scaling considerations

## Additional Resources

- [Getting Started Guide](getting_started.md)
- [Method Comparison](method_comparison.md)
- [Reproducibility Checklist](reproducibility.md)
- [Configuration Guide](configuration.md)
- [Onboarding Playbook](onboarding.md)
