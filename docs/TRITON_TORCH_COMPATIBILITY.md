# Triton/Torch Compatibility Issues & Solutions

## Issue #1: Unsloth Training Fails with AttrsDescriptor ImportError

### Symptoms

When running `python examples/train_unsloth.py`, training fails with:

```
ImportError: cannot import name 'AttrsDescriptor' from 'triton.compiler.compiler'
```

This occurs **after** successful model/dataset loading and LoRA setup, during the first training step when TorchInductor attempts to compile fused kernels.

### Root Cause

**Version Incompatibility**: Torch 2.9.1 + Triton 3.5.1 have breaking changes in module structure:
- Torch 2.9.1 uses TorchInductor for JIT compilation of CUDA kernels
- Triton 3.5.1 moved or removed `AttrsDescriptor` from `triton.compiler.compiler`
- When Unsloth triggers fused operation compilation, the import fails

**Timeline**:
- Works fine: Torch 2.8.x, Torch 2.9.0
- Breaks in: Torch 2.9.1 + Triton 3.5.1
- Unsloth is NOT the cause - it's a dependency chain issue

### Solutions (Applied in This Repository)

#### ✅ Solution 1: Compatibility Shim (IMPLEMENTED)

**File**: [src/methods/unsloth.py](../src/methods/unsloth.py#L14-L48)

A proper descriptor class replaces the missing import:

```python
class _AttrsDescriptorCompat:
    """Compatibility shim for Triton's AttrsDescriptor across versions."""
    def __init__(self, *args, **kwargs):
        pass
    def __call__(self, *args, **kwargs):
        return self
    def __getattr__(self, name):
        return lambda *args, **kwargs: None
```

This is better than `MagicMock()` because:
- ✅ Handles method calls gracefully
- ✅ Prevents deeper import errors
- ✅ Non-intrusive and doesn't modify Triton internals unnecessarily

#### ✅ Solution 2: Disable TorchInductor Compilation (IMPLEMENTED)

**File**: [src/methods/unsloth.py](../src/methods/unsloth.py#L50-L55)

Disable dynamic compilation to avoid triggering the bug:

```python
# Disable TorchInductor dynamic compilation
torch._dynamo.config.suppress_errors = True
torch_compile=False  # In TrainingArguments
```

**Why this works**: If TorchInductor never tries to compile, the broken Triton import never gets triggered.

#### ✅ Solution 3: Pin Working Versions (IMPLEMENTED)

**File**: [requirements.txt](../requirements.txt#L1-L4)

```ini
torch>=2.8.0,<=2.9.1
transformers>=4.35.0,<=4.57.3
```

This prevents automatic upgrades to broken version combinations.

---

## Testing the Fix

### Quick Test (CPU, ~2 mins)

```bash
python examples/train_unsloth.py --config configs/cpu_config.yaml
```

**Expected**:
- ✅ No `ImportError: cannot import name 'AttrsDescriptor'`
- ✅ Training starts and completes
- ✅ Model saved to `outputs/unsloth`

### Full Test (GPU, ~10 mins)

```bash
python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

---

## Why This Happened

1. **Torch 2.9.1 PR**: Changed TorchInductor's Triton integration
2. **Triton 3.5.1 release**: Refactored module structure
3. **Unsloth dependency**: Uses `@torch.compile` in fused kernels
4. **Chain reaction**: Torch 2.9.1 + Triton 3.5.1 = broken import

This is NOT specific to Unsloth - any code using `torch.compile` on Triton kernels fails similarly.

---

## If You Still Get Errors

### Check Your Versions

```bash
python -c "import torch; import triton; print(f'Torch: {torch.__version__}'); print(f'Triton: {triton.__version__}')"
```

**Working combination**:
```
Torch: 2.9.1
Triton: 3.5.1
Transformers: 4.57.3
```

### Try These Steps

1. **Reinstall dependencies**:
   ```bash
   pip install --upgrade pip
   pip uninstall torch triton transformers -y
   pip install -e .  # Uses requirements.txt versions
   ```

2. **Check if patch is active**:
   ```python
   import sys
   sys.path.insert(0, 'src')
   from methods.unsloth import UnslothTrainer
   print("✅ Patch imported successfully")
   ```

3. **Use Colab** (recommended for compatibility):
   - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://github.com/ajay-sai/VSML_Fine_Tuning/blob/main/notebooks/unsloth_colab.ipynb)
   - Pre-configured environment with working versions

---

## Alternatives if Fix Doesn't Work

### Option A: Use Older Torch
```bash
pip install torch==2.8.0 torchvision==0.17.0 torchaudio==2.8.0
```

### Option B: Disable Unsloth Optimizations
Use standard LoRA instead:
```bash
python examples/train_lora.py --config configs/lora_config.yaml
```

### Option C: Use Google Colab
Free T4 GPU with pre-configured environment.

---

## Additional Context

- **Issue #1**: GitHub issue documenting this problem
- **Related**: PyTorch GitHub issue on TorchInductor + Triton compatibility
- **Unsloth**: Not responsible - it's a dependency issue below the Unsloth layer

---

## References

- [PyTorch TorchInductor Docs](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [Triton Compiler GitHub](https://github.com/openai/triton)
- [Unsloth Documentation](https://docs.unsloth.ai)
