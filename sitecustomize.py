"""
sitecustomize.py - Triton/Torch Compatibility Patch

This file is automatically executed by Python BEFORE any user code runs.
It's the most reliable way to patch Triton across ALL processes and subprocesses.

See: https://docs.python.org/3/site.html
"""

import sys

# Patch Triton's missing AttrsDescriptor BEFORE any imports that might use it
try:
    import triton.compiler.compiler
    import triton.backends.compiler
    
    # Create compatibility shim
    class _AttrsDescriptorCompat:
        """Triton 3.5.1 compatibility shim for AttrsDescriptor."""
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return self
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
    
    # Inject into both modules (critical for subprocesses)
    if hasattr(triton.backends.compiler, "AttrsDescriptor"):
        triton.compiler.compiler.AttrsDescriptor = triton.backends.compiler.AttrsDescriptor
    else:
        compat = _AttrsDescriptorCompat()
        triton.compiler.compiler.AttrsDescriptor = compat
        triton.backends.compiler.AttrsDescriptor = compat
        
except (ImportError, AttributeError):
    pass

# Also ensure triton module exports AttrsDescriptor at top level
try:
    import triton
    if not hasattr(triton, 'AttrsDescriptor'):
        class _AttrsDescriptorCompat:
            def __init__(self, *args, **kwargs): pass
            def __call__(self, *args, **kwargs): return self
            def __getattr__(self, name): return lambda *args, **kwargs: None
        triton.AttrsDescriptor = _AttrsDescriptorCompat()
except:
    pass
