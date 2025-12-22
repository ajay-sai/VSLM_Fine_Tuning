"""QLoRA (Quantized LoRA) fine-tuning implementation."""

import torch
from typing import Optional
from unittest.mock import MagicMock

# --- PATCH: Fix Triton/Torch compatibility on Windows ---
try:
    import triton.compiler.compiler
    if not hasattr(triton.compiler.compiler, "AttrsDescriptor"):
        triton.compiler.compiler.AttrsDescriptor = MagicMock()
except ImportError:
    pass

try:
    import triton.backends.compiler
    if not hasattr(triton.backends.compiler, "AttrsDescriptor"):
        triton.backends.compiler.AttrsDescriptor = MagicMock()
except ImportError:
    pass
# --------------------------------------------------------

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import prepare_model_for_kbit_training
from .lora import LoRATrainer
import logging

logger = logging.getLogger(__name__)


class QLoRATrainer(LoRATrainer):
    """QLoRA fine-tuning trainer with 4-bit quantization."""
    
    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[list] = None,
        load_in_4bit: bool = True,
        bnb_4bit_compute_dtype: str = "float16",
        bnb_4bit_quant_type: str = "nf4",
        bnb_4bit_use_double_quant: bool = True,
        trust_remote_code: bool = False,
    ):
        """Initialize QLoRA trainer.
        
        Args:
            model_name: Hugging Face model identifier
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout rate
            target_modules: List of module names to apply LoRA to
            load_in_4bit: Whether to load model in 4-bit
            bnb_4bit_compute_dtype: Compute dtype for 4-bit quantization
            bnb_4bit_quant_type: Quantization type (nf4 or fp4)
            bnb_4bit_use_double_quant: Whether to use nested quantization
            trust_remote_code: Whether to trust remote code
        """
        super().__init__(
            model_name=model_name,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            trust_remote_code=trust_remote_code,
        )
        
        self.load_in_4bit = load_in_4bit
        self.bnb_4bit_compute_dtype = bnb_4bit_compute_dtype
        self.bnb_4bit_quant_type = bnb_4bit_quant_type
        self.bnb_4bit_use_double_quant = bnb_4bit_use_double_quant
    
    def load_model(self) -> None:
        """Load base model with 4-bit quantization."""
        logger.info(f"Loading model with 4-bit quantization: {self.model_name}")
        
        # Check CUDA availability
        if not torch.cuda.is_available():
            logger.warning("CUDA not available. QLoRA requires GPU. Falling back to CPU (not recommended).")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )
        
        # Set pad token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Configure 4-bit quantization
        compute_dtype = getattr(torch, self.bnb_4bit_compute_dtype)
        
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=self.load_in_4bit,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type=self.bnb_4bit_quant_type,
            bnb_4bit_use_double_quant=self.bnb_4bit_use_double_quant,
        )
        
        # Load model with quantization
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=bnb_config,
            trust_remote_code=self.trust_remote_code,
            device_map="auto",
        )
        
        # Prepare model for k-bit training
        self.model = prepare_model_for_kbit_training(self.model)
        
        logger.info("Quantized model loaded successfully")
        logger.info(f"Model memory footprint: {self.model.get_memory_footprint() / 1e9:.2f} GB")
    
    def setup_lora(self) -> None:
        """Configure and apply LoRA to the quantized model."""
        logger.info("Setting up LoRA for quantized model")
        super().setup_lora()
        
        # Enable gradient checkpointing for memory efficiency
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable()
        
        logger.info("QLoRA setup complete")
