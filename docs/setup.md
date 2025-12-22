# Setup Configuration

This document explains how to properly set up the project for development and usage.

## Installation Methods

### Method 1: Direct Installation (Recommended for Development)

Install the package in editable mode so you can modify the code:

```bash
# Clone the repository
git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git
cd VSML_Fine_Tuning

# Install in editable mode with dependencies
pip install -e .
```

Then you can import modules directly:
```python
from src.methods.lora import LoRATrainer
from src.data.loader import DatasetLoader
```

### Method 2: Quick Setup (For Quick Testing)

If you just want to run the examples without installation:

```bash
# Install dependencies only
pip install -r requirements.txt

# Run examples (they handle paths internally)
python examples/train_lora.py
```

### Method 3: Manual Path Setup

If neither of the above works, you can manually add to PYTHONPATH:

```bash
export PYTHONPATH="${PYTHONPATH}:/path/to/VSML_Fine_Tuning/src"
python examples/train_lora.py
```

## Creating setup.py

To enable `pip install -e .`, create a `setup.py`:

```python
from setuptools import setup, find_packages

setup(
    name="vsml-finetuning",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.35.0",
        "datasets>=2.14.0",
        "peft>=0.7.0",
        # ... other dependencies from requirements.txt
    ],
    python_requires=">=3.8",
)
```

## For Production Deployment

For production use:

1. Create a proper Python package structure
2. Use `setup.py` or `pyproject.toml`
3. Install with `pip install -e .`
4. Remove sys.path manipulations from code

## Current Setup

The current implementation uses sys.path manipulation in example scripts and tests for simplicity and to avoid requiring installation. This is acceptable for:
- Demos and tutorials
- Quick testing
- Educational purposes

But should be replaced with proper installation for:
- Production use
- Distributed packages
- Team development

## Windows Configuration

For Windows users, especially in corporate environments with SSL interception:

1. **SSL Certificates**: Install `truststore` to use system certificates:
   ```bash
   pip install truststore
   ```
   The training scripts are configured to automatically use `truststore` if installed.

2. **Path Length**: Enable long paths in Windows registry if you encounter file path errors.

3. **CPU Training**: Ensure you have the CPU-specific PyTorch version if not using a GPU.

## Next Steps

To make this a proper installable package:

1. Add `setup.py` or `pyproject.toml`
2. Move source code to a proper package directory
3. Update imports to use absolute imports
4. Remove sys.path manipulations
5. Publish to PyPI (optional)
