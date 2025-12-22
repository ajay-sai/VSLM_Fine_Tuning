# Getting Started Guide

Welcome to the VSML Fine-Tuning framework! This guide will help you get up and running with parameter-efficient fine-tuning methods.

## Prerequisites

### System Requirements

- **OS**: Linux (recommended), macOS, or Windows with WSL2
- **Python**: 3.8 or higher
- **GPU**: NVIDIA GPU with CUDA support (recommended)
  - Minimum: 4GB VRAM for QLoRA with TinyLlama
  - Recommended: 8GB+ VRAM for LoRA
- **RAM**: 16GB+ recommended
- **Storage**: 10GB+ free space for models and datasets

### Software Dependencies

- CUDA 11.8 or higher (for GPU support)
- PyTorch 2.0 or higher
- Git

## Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git
cd VSML_Fine_Tuning
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Using venv
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n vsml-finetune python=3.10
conda activate vsml-finetune
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}')"
```

Expected output:
```
PyTorch: 2.x.x
CUDA Available: True
```

## Quick Start Tutorial

### 1. CPU-Friendly "Learning Mode"

If you are on a laptop or machine without a dedicated GPU, start here! We use `SmolLM2-135M`, a tiny but capable model that runs fast on CPU.

```bash
# Run the CPU configuration
python examples/train_lora.py --config configs/cpu_config.yaml
```

This will:
1. Download `HuggingFaceTB/SmolLM2-135M-Instruct` (~270MB)
2. Train on a small subset of Alpaca
3. Save the adapter to `outputs/lora_cpu_real`
4. Generate a sample response

### 2. Your First GPU LoRA Fine-Tune

If you have a GPU (NVIDIA with 8GB+ VRAM), try the standard configuration:

```bash
# Run with default configuration (100 samples for quick test)
python examples/train_lora.py
```

This will:
1. Download TinyLlama-1.1B model (~2.2GB)
2. Load 1000 samples from Alpaca dataset
3. Train for 3 epochs with LoRA
4. Save the trained adapter

Expected time: ~10-15 minutes on RTX 3090

### 3. Hyperparameter Tuning

Want to find the best settings automatically? Use the tuning script:

```bash
python examples/tune_lora.py
```

This uses Optuna to try different learning rates and LoRA ranks, reporting the best configuration for your dataset.

### 4. Customize Training

Edit `configs/lora_config.yaml` to adjust:

```yaml
dataset:
  max_samples: 500  # Reduce for faster experimentation

training:
  num_train_epochs: 1  # Single epoch for quick testing
  per_device_train_batch_size: 8  # Increase if you have more memory
```

Then run:
```bash
python examples/train_lora.py --config configs/lora_config.yaml
```

### 3. Try QLoRA (Memory Efficient)

If you have limited GPU memory:

```bash
python examples/train_qlora.py --config configs/qlora_config.yaml
```

QLoRA uses 4-bit quantization to reduce memory by ~50-75%.

### 4. Test Your Model

After training, test generation:

```python
from src.methods.lora import LoRATrainer
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

# Load your trained adapter
model = PeftModel.from_pretrained(model, "outputs/lora/final_model")

# Generate
prompt = "### Instruction:\nExplain what is machine learning.\n\n### Response:\n"
inputs = tokenizer(prompt, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=100)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Understanding the Output

After training, you'll find:

```
outputs/lora/
├── checkpoint-100/       # Training checkpoints
├── checkpoint-200/
├── final_model/         # Final trained adapter
│   ├── adapter_config.json
│   ├── adapter_model.bin
│   └── ...
└── runs/               # TensorBoard logs
```

The adapter files are small (~10-50MB) compared to the full model.

## Running Benchmarks

Compare multiple methods:

```bash
python examples/run_benchmark.py \
    --methods lora qlora \
    --max-samples 100 \
    --output-dir ./my_benchmark
```

View results:
```bash
cat my_benchmark/report.md
cat my_benchmark/comparison.json
```

## Common First-Time Issues

### Issue: SSL Certificate Errors (Windows/Corporate)

If you see `SSLCertVerificationError` or connection errors to Hugging Face:
- The repository now includes `truststore` support automatically in example scripts.
- Ensure you have installed dependencies: `pip install -r requirements.txt`
- If issues persist, try setting: `$env:HF_HUB_DISABLE_SSL_VERIFICATION="1"` (PowerShell)

### Issue: CUDA Out of Memory

**Solution**: Try these in order:
1. Reduce `per_device_train_batch_size` to 2 or 1
2. Increase `gradient_accumulation_steps` to 8 or 16
3. Reduce `max_seq_length` to 256
4. Switch to QLoRA
5. Use smaller model or less data

### Issue: Slow Download

**Solution**: Models are cached. First download is slow (~2GB), subsequent runs are fast.

```bash
# Pre-download model
python -c "from transformers import AutoModel; AutoModel.from_pretrained('TinyLlama/TinyLlama-1.1B-Chat-v1.0')"
```

### Issue: bitsandbytes not found

**Solution**: Install bitsandbytes separately:
```bash
pip install bitsandbytes>=0.41.0
```

Note: Requires CUDA toolkit installed.

## Next Steps

1. **Read the Documentation**:
   - [Method Comparison](method_comparison.md) - Understand different approaches
   - [Configuration Guide](configuration.md) - Advanced configuration options
   - [Reproducibility Checklist](reproducibility.md) - Ensure reproducible results

2. **Experiment**:
   - Try different LoRA ranks (r=4, 8, 16, 32)
   - Experiment with learning rates
   - Test on your own datasets

3. **Evaluate**:
   - Run comprehensive benchmarks
   - Compare methods on your specific task
   - Measure resource usage

4. **Learn More**:
   - Read the original papers (linked in README)
   - Check [Onboarding Playbook](onboarding.md) for learning path
   - Join discussions in GitHub Issues

## Getting Help

- **Documentation**: Check `/docs` directory
- **Examples**: See `/examples` for more scripts
- **Issues**: [GitHub Issues](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
- **FAQ**: See [faq.md](faq.md) for common questions

## What's Next?

Once you're comfortable with the basics:

1. **Advanced Training**: Experiment with hyperparameters
2. **Custom Datasets**: Load your own data
3. **Production Deployment**: Optimize for inference
4. **Contribute**: Add new methods or improvements

Happy fine-tuning! 🚀
