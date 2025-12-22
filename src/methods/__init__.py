"""Fine-tuning method implementations."""

from .lora import LoRATrainer
from .qlora import QLoRATrainer
from .dpo import DPOTrainer

# Unsloth is optional - only import if available
try:
    from .unsloth import UnslothTrainer
    __all__ = ["LoRATrainer", "QLoRATrainer", "DPOTrainer", "UnslothTrainer"]
except ImportError:
    __all__ = ["LoRATrainer", "QLoRATrainer", "DPOTrainer"]

