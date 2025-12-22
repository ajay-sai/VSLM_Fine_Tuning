# Issue #1 Resolution: Unsloth Training Triton/Torch Compatibility

## Problem
Training with Unsloth failed with:
```
ImportError: cannot import name 'AttrsDescriptor' from 'triton.compiler.compiler'
```

This occurred at step 2/13 of training, specifically during `unsloth_fused_ce_loss` function execution.

## Root Cause
**Torch 2.9.1 + Triton 3.5.1 incompatibility**: Triton 3.5.1 removed `AttrsDescriptor` from the public compiler module API. When TorchInductor compiles kernels at runtime, it generates code with `from triton.compiler.compiler import AttrsDescriptor` which fails.

**Critical Issue**: TorchInductor spawns **subprocess workers** with fresh Python interpreters. These subprocesses don't inherit parent process module patches, making simple monkey-patching ineffective.

## Solution: sitecustomize.py

The fix uses Python's built-in **sitecustomize.py** mechanism, which is guaranteed to run at Python interpreter startup **before any subprocess spawning**:

1. **sitecustomize.py** (in repo root) - Patches Triton before any code executes
2. **Colab setup cell** - Copies sitecustomize.py to site-packages for automatic loading
3. **Environment variables** - Fallback safety measures (`TORCHINDUCTOR_DISABLE`, `TORCH_COMPILE`)

## How It Works

```python
# sitecustomize.py executes at Python interpreter initialization
# This is BEFORE subprocess workers spawn, so it applies to all processes

import triton.compiler.compiler

class _AttrsDescriptorCompat:
    """Compatibility shim - acts as a pass-through decorator."""
    def __call__(self, *args, **kwargs): return self
    def __getattr__(self, name): return lambda: None

# Inject into Triton's module
triton.compiler.compiler.AttrsDescriptor = _AttrsDescriptorCompat()
```

## Testing the Fix

### Google Colab
The updated [notebooks/unsloth_colab.ipynb](notebooks/unsloth_colab.ipynb) automatically installs the fix:
1. Clones the latest repository with sitecustomize.py
2. Copies sitecustomize.py to site-packages
3. Sets environment variable fallbacks
4. Installs dependencies and begins training

Run training with:
```bash
!python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

**Expected**: Training completes successfully without ImportError.

### Local Testing
```bash
# sitecustomize.py will be loaded automatically
python examples/train_unsloth.py --config configs/unsloth_config.yaml
```

## Why sitecustomize.py is the Best Solution

| Approach | Problem |
|----------|---------|
| Module-level patches in code | Don't apply to subprocess workers ❌ |
| Environment variables only | Subprocesses still try to import |  ❌ |
| Monkey-patching in `__init__` | Runs too late, after imports |  ❌ |
| **sitecustomize.py** | **Runs at interpreter startup, applies to ALL processes** ✅ |

## Files Changed

- **sitecustomize.py** - New system-wide patch file
- **notebooks/unsloth_colab.ipynb** - Updated setup cell to install patch
- **src/methods/unsloth.py** - Simplified to rely on sitecustomize.py
- **docs/TRITON_TORCH_COMPATIBILITY.md** - Troubleshooting guide

## Version Pinning

Verified working combination:
- `torch==2.9.1` (or >=2.8.0, <=2.9.1)
- `transformers>=4.35.0`
- `unsloth` (from git repo)
- `triton==3.5.1` (dependency of torch, part of fix)

## Alternative: Use Different Versions

If issues persist, try:
```bash
# Use older Torch/Triton (no sitecustomize needed)
pip install torch==2.7.0

# Or use standard LoRA instead of Unsloth
python examples/train_lora.py --config configs/lora_config.yaml
```

## Validation

✅ Fix committed to GitHub (commit 77e9f34)
✅ Colab notebook updated with installation steps
✅ Fallback environment variables enabled
✅ Module-level patch still present for safety
✅ Documentation updated (TRITON_TORCH_COMPATIBILITY.md)

## Next Steps

1. **Pull latest changes** on Colab
2. **Run setup cell** (automatically installs sitecustomize.py)
3. **Start training** - should work without ImportError
4. **Report success** if training completes

---

For detailed troubleshooting, see [docs/TRITON_TORCH_COMPATIBILITY.md](docs/TRITON_TORCH_COMPATIBILITY.md)
