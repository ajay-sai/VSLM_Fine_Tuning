"""Configuration management utilities."""

import yaml
import os
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training configuration."""
    
    # Model
    model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    trust_remote_code: bool = False
    
    # Dataset
    dataset_name: str = "tatsu-lab/alpaca"
    dataset_split: str = "train"
    max_samples: Optional[int] = None
    
    # Training
    output_dir: str = "./outputs"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    
    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3
    
    # Generation
    max_seq_length: int = 512
    
    # Optimization
    optim: str = "paged_adamw_8bit"
    fp16: bool = False
    bf16: bool = True
    
    # Weights & Biases
    report_to: str = "none"
    run_name: Optional[str] = None
    
    # Seed
    seed: int = 42


@dataclass
class LoRAConfig:
    """LoRA configuration."""
    
    r: int = 8
    lora_alpha: int = 16
    target_modules: list = field(default_factory=lambda: ["q_proj", "v_proj"])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class QLoRAConfig(LoRAConfig):
    """QLoRA configuration (extends LoRA with quantization)."""
    
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True


@dataclass
class UnslothConfig(LoRAConfig):
    """Unsloth configuration (extends LoRA with Unsloth-specific optimizations)."""
    
    r: int = 16  # Unsloth recommends higher rank for better quality
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    dtype: Optional[str] = None  # None = auto detect. Options: "float16", "bfloat16"
    use_gradient_checkpointing: str = "unsloth"  # Options: "unsloth", True, False
    random_state: int = 3407
    use_rslora: bool = False  # Use Rank Stabilized LoRA
    loftq_config: Optional[dict] = None  # LoftQ quantization config


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded config from {config_path}")
    return config


def save_config(config: Dict[str, Any], save_path: str) -> None:
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        save_path: Path to save YAML file
    """
    dir_path = os.path.dirname(save_path)
    if dir_path:  # Only create directory if path includes a directory component
        os.makedirs(dir_path, exist_ok=True)
    
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    logger.info(f"Saved config to {save_path}")


def merge_configs(*configs: Dict[str, Any]) -> Dict[str, Any]:
    """Merge multiple configuration dictionaries.
    
    Later configs override earlier ones.
    
    Args:
        *configs: Configuration dictionaries to merge
        
    Returns:
        Merged configuration
    """
    result = {}
    for config in configs:
        result.update(config)
    return result
