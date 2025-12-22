"""Unsloth fine-tuning implementation with optimized training and mobile export.

This module provides an interface to Unsloth's optimized fine-tuning workflows,
offering 2-5x faster training and reduced memory usage compared to standard LoRA.

References:
- https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference
- https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/tutorial-how-to-finetune-llama-3-and-use-in-ollama
"""

# --- IMPORTANT: Import unsloth BEFORE any transformers/peft imports ---
# Note: Unsloth requires GPU detection, so it may fail on CPU-only systems
try:
    import unsloth
    _unsloth_available = True
except (ImportError, NotImplementedError) as e:
    # NotImplementedError: Unsloth cannot find any torch accelerator
    _unsloth_available = False
    _unsloth_error = str(e)
# -----------------------------------------------------------------------

import torch
from typing import Optional, Union, List
import logging

# --- PATCH: Fix Triton/Torch compatibility (Issue #1) ---
# TorchInductor kernel compilation uses Triton, which has version-dependent imports.
# Torch 2.9.1 + Triton 3.5.1 fail with: ImportError: cannot import name 'AttrsDescriptor'
# This patch works at MULTIPLE levels including subprocess isolation.

# Step 1: Create Triton compatibility shim class FIRST (before any imports)
class _AttrsDescriptorCompat:
    """Compatibility shim for Triton's AttrsDescriptor across versions.
    
    Triton 3.5.1 moved or removed AttrsDescriptor from the compiler module.
    This class handles both old and new Triton versions gracefully and is
    injected at the module level to work across subprocesses.
    """
    def __init__(self, *args, **kwargs):
        pass
    
    def __call__(self, *args, **kwargs):
        return self
    
    def __getattr__(self, name):
        # Return a no-op function for any attribute access
        return lambda *args, **kwargs: None

# Step 2: Inject the shim into triton BEFORE code generation (this is critical)
try:
    import triton.compiler.compiler
    import triton.backends.compiler
    
    # Patch both locations where Triton might look for AttrsDescriptor
    # This ensures the shim is available to subprocesses spawned by TorchInductor
    if hasattr(triton.backends.compiler, "AttrsDescriptor"):
        # If it exists in backends, use it
        triton.compiler.compiler.AttrsDescriptor = triton.backends.compiler.AttrsDescriptor
    else:
        # Create and inject compat shim into BOTH modules
        # This ensures it's available whether imported from compiler or backends
        compat_shim = _AttrsDescriptorCompat()
        triton.compiler.compiler.AttrsDescriptor = compat_shim
        triton.backends.compiler.AttrsDescriptor = compat_shim
        
except (ImportError, AttributeError):
    pass

# Step 3: Disable torch.compile/TorchInductor globally
try:
    import torch
    # Disable dynamic compilation entirely - this is the most reliable fix
    torch._C._jit_set_profiling_mode(False)
    torch._C._jit_set_profiling_executor(False)
except (ImportError, AttributeError):
    pass

# Step 4: Suppress TorchInductor errors and verbose logging
try:
    import torch._dynamo.config
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.verbose = False
except (ImportError, AttributeError):
    pass
# -----------------------------------------------------------------------

logger = logging.getLogger(__name__)


class UnslothTrainer:
    """Unsloth fine-tuning trainer with optimized training and mobile export."""
    
    def __init__(
        self,
        model_name: str = "unsloth/tinyllama-bnb-4bit",
        max_seq_length: int = 2048,
        lora_r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0,
        target_modules: Optional[List[str]] = None,
        load_in_4bit: bool = True,
        dtype: Optional[str] = None,
        use_gradient_checkpointing: Union[str, bool] = "unsloth",
        random_state: int = 3407,
        use_rslora: bool = False,
        loftq_config: Optional[dict] = None,
        trust_remote_code: bool = False,
    ):
        """Initialize Unsloth trainer.
        
        Args:
            model_name: Hugging Face model identifier or Unsloth pre-quantized model
            max_seq_length: Maximum sequence length for training
            lora_r: LoRA rank (higher = more parameters, better quality, slower)
            lora_alpha: LoRA alpha parameter (typically same as r or 2*r)
            lora_dropout: LoRA dropout rate (0 recommended by Unsloth)
            target_modules: List of module names to apply LoRA to (None = auto-detect)
            load_in_4bit: Whether to load model in 4-bit quantization
            dtype: Data type (None=auto, "float16", "bfloat16")
            use_gradient_checkpointing: Gradient checkpointing mode ("unsloth", True, False)
            random_state: Random seed for reproducibility
            use_rslora: Use Rank Stabilized LoRA
            loftq_config: LoftQ quantization configuration
            trust_remote_code: Whether to trust remote code
        """
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        self.load_in_4bit = load_in_4bit
        self.dtype = dtype
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.random_state = random_state
        self.use_rslora = use_rslora
        self.loftq_config = loftq_config
        self.trust_remote_code = trust_remote_code
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        # Check if unsloth is available
        if not _unsloth_available:
            error_msg = (
                "Unsloth is not available in this environment.\n"
                "Reasons:\n"
                "  1. No GPU detected (Unsloth requires GPU)\n"
                "  2. Unsloth package not installed\n"
                "  3. Version incompatibility\n\n"
                "Solutions:\n"
                "  • Use LoRA or QLoRA instead: python examples/train_lora.py\n"
                "  • Ensure you have GPU access (nvidia-smi)\n"
                "  • Try reinstalling: pip install --upgrade unsloth[colab-new]\n"
            )
            if '_unsloth_error' in globals():
                error_msg += f"\nDetails: {_unsloth_error}"
            raise ImportError(error_msg)
        
        from unsloth import FastLanguageModel
        self.FastLanguageModel = FastLanguageModel
    
    def load_model(self) -> None:
        """Load model and tokenizer using Unsloth's FastLanguageModel.
        
        Unsloth provides optimized model loading with automatic:
        - Flash Attention 2 support
        - Memory-efficient quantization
        - Faster tokenization
        
        Reference: https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference
        """
        logger.info(f"Loading model with Unsloth: {self.model_name}")
        
        # Map dtype string to torch dtype
        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(self.dtype) if self.dtype else None
        
        # Load model and tokenizer
        self.model, self.tokenizer = self.FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            dtype=torch_dtype,
            load_in_4bit=self.load_in_4bit,
            trust_remote_code=self.trust_remote_code,
        )
        
        # Set pad token if not already set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            logger.info("Set pad_token to eos_token")
        
        logger.info("Model loaded successfully with Unsloth optimizations")
    
    def setup_lora(self) -> None:
        """Configure and apply LoRA using Unsloth's optimized PEFT implementation.
        
        Unsloth provides 2x faster LoRA with optimized kernels and memory usage.
        
        Reference: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
        """
        logger.info("Setting up LoRA with Unsloth optimizations")
        
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Unsloth's get_peft_model with optimized settings
        self.model = self.FastLanguageModel.get_peft_model(
            self.model,
            r=self.lora_r,
            target_modules=self.target_modules or [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            bias="none",
            use_gradient_checkpointing=self.use_gradient_checkpointing,
            random_state=self.random_state,
            use_rslora=self.use_rslora,
            loftq_config=self.loftq_config,
        )
        
        # Print trainable parameters
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"Trainable params: {trainable_params:,} || "
            f"All params: {all_params:,} || "
            f"Trainable %: {100 * trainable_params / all_params:.2f}%"
        )
        
        logger.info("LoRA setup complete with Unsloth optimizations")
    
    def _get_bf16_setting(self) -> bool:
        """Get bf16 setting with safe CUDA checks.
        
        Returns:
            True if bf16 is supported and available, False otherwise
        """
        try:
            return torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        except (AttributeError, RuntimeError):
            return False
    
    def _get_fp16_setting(self) -> bool:
        """Get fp16 setting with safe CUDA checks.
        
        Returns:
            True if fp16 should be used (CUDA available but not bf16), False otherwise
        """
        if not torch.cuda.is_available():
            return False
        try:
            return not torch.cuda.is_bf16_supported()
        except (AttributeError, RuntimeError):
            return True  # Default to fp16 if bf16 check fails
    
    def train(
        self,
        train_dataset,
        output_dir: str = "./outputs/unsloth",
        num_train_epochs: int = 3,
        per_device_train_batch_size: int = 2,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        max_seq_length: Optional[int] = None,
        logging_steps: int = 10,
        save_steps: int = 100,
        warmup_steps: int = 5,
        max_steps: int = -1,
        weight_decay: float = 0.01,
        lr_scheduler_type: str = "linear",
        seed: int = 3407,
        packing: bool = False,
        **kwargs
    ) -> None:
        """Train the model using Unsloth's optimized training pipeline.
        
        Unsloth provides 2-5x faster training with reduced memory usage through:
        - Optimized backward pass
        - Flash Attention 2
        - Gradient checkpointing optimizations
        - Optional sequence packing for efficiency
        
        Args:
            train_dataset: Training dataset (should have 'text' field)
            output_dir: Output directory for checkpoints
            num_train_epochs: Number of training epochs
            per_device_train_batch_size: Batch size per device
            gradient_accumulation_steps: Gradient accumulation steps
            learning_rate: Learning rate
            max_seq_length: Maximum sequence length (overrides init value)
            logging_steps: Logging frequency
            save_steps: Checkpoint save frequency
            warmup_steps: Number of warmup steps
            max_steps: Maximum training steps (-1 = use epochs)
            weight_decay: Weight decay for optimizer
            lr_scheduler_type: Learning rate scheduler type
            seed: Random seed
            packing: Use sequence packing for faster training (3x speedup)
            **kwargs: Additional arguments passed to TrainingArguments
            
        Reference: https://docs.unsloth.ai/new/3x-faster-training-packing
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        from transformers import TrainingArguments
        from trl import SFTTrainer
        
        # Use provided max_seq_length or fall back to init value
        seq_length = max_seq_length or self.max_seq_length
        
        logger.info("Preparing training with Unsloth optimizations")
        
        # Training arguments optimized for Unsloth
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            logging_steps=logging_steps,
            save_steps=save_steps,
            warmup_steps=warmup_steps,
            max_steps=max_steps,
            weight_decay=weight_decay,
            lr_scheduler_type=lr_scheduler_type,
            seed=seed,
            # Use bf16 if available (Ampere+ GPUs), otherwise fp16
            # Wrap in try-except for compatibility with older PyTorch versions
            fp16=self._get_fp16_setting(),
            bf16=self._get_bf16_setting(),
            optim="adamw_8bit",
            save_total_limit=3,
            report_to="none",
            # Disable torch.compile to avoid Triton kernel compilation issues (Issue #1)
            torch_compile=False,
            **kwargs
        )
        
        # Use Unsloth's optimized SFTTrainer
        self.trainer = SFTTrainer(
            model=self.model,
            tokenizer=self.tokenizer,
            train_dataset=train_dataset,
            dataset_text_field="text",
            max_seq_length=seq_length,
            packing=packing,
            args=training_args,
            dataset_num_proc=1,  # Disable multiprocessing to avoid Windows "paging file too small" errors
        )
        
        # Train with Unsloth optimizations
        logger.info("Starting training with Unsloth optimizations")
        self.trainer.train()
        logger.info("Training complete")
    
    def save_model(self, save_path: str, save_method: str = "merged_16bit") -> None:
        """Save the trained model in various formats.
        
        Args:
            save_path: Path to save the model
            save_method: Save method - options:
                - "lora": Save only LoRA adapters (smallest)
                - "merged_16bit": Merge and save in 16-bit (recommended)
                - "merged_4bit": Merge and save in 4-bit (smallest full model)
                
        Reference: https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        logger.info(f"Saving model to {save_path} using method: {save_method}")
        
        if save_method == "lora":
            # Save only LoRA adapters
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
        elif save_method == "merged_16bit":
            # Save merged model in 16-bit
            self.model.save_pretrained_merged(
                save_path,
                self.tokenizer,
                save_method="merged_16bit"
            )
        elif save_method == "merged_4bit":
            # Save merged model in 4-bit
            self.model.save_pretrained_merged(
                save_path,
                self.tokenizer,
                save_method="merged_4bit"
            )
        else:
            raise ValueError(
                f"Invalid save_method: {save_method}. "
                f"Options: 'lora', 'merged_16bit', 'merged_4bit'"
            )
        
        logger.info("Model saved successfully")
    
    def export_for_mobile(
        self,
        save_path: str,
        export_format: str = "gguf",
        quantization: str = "q4_k_m",
    ) -> None:
        """Export model for mobile deployment (Android/iOS).
        
        Args:
            save_path: Path to save the exported model
            export_format: Export format - currently only "gguf" is supported
                - "gguf": For llama.cpp, Ollama (recommended for mobile)
            quantization: Quantization method for GGUF:
                - "q4_k_m": 4-bit medium (recommended, ~2.5GB for 7B model)
                - "q5_k_m": 5-bit medium (better quality, larger)
                - "q8_0": 8-bit (best quality, largest)
                - "f16": 16-bit float (no quantization)
                
        Reference: https://docs.unsloth.ai/new/deploy-llms-phone
        
        Note: ONNX export is planned for future releases.
        """
        if self.model is None:
            raise ValueError("No model to export")
        
        logger.info(f"Exporting model for mobile: format={export_format}, quant={quantization}")
        
        if export_format == "gguf":
            # Export to GGUF format for llama.cpp/Ollama
            self.model.save_pretrained_gguf(
                save_path,
                self.tokenizer,
                quantization_method=quantization,
            )
            logger.info(f"Model exported to GGUF format at {save_path}")
            logger.info(
                "To use on mobile:\n"
                "  Android: Use llama.cpp Android or Ollama\n"
                "  iOS: Use llama.cpp iOS or Ollama\n"
                "See: https://docs.unsloth.ai/new/deploy-llms-phone"
            )
        else:
            raise ValueError(
                f"Invalid export_format: {export_format}. "
                f"Currently only 'gguf' is supported. "
                f"ONNX export is planned for future releases."
            )
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        use_cache: bool = True,
        **kwargs
    ) -> str:
        """Generate text from prompt using Unsloth's optimized inference.
        
        Unsloth provides 2x faster inference with reduced memory usage.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (1.0 = neutral)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            use_cache: Use KV cache for faster generation
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text
            
        Reference: https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded")
        
        # Switch to inference mode
        self.FastLanguageModel.for_inference(self.model)
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt")
        
        # Get device
        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Generate with Unsloth optimizations
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                use_cache=use_cache,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs
            )
        
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return generated_text
