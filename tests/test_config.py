"""Tests for configuration utilities."""

import pytest
import tempfile
import os
from src.utils.config import (
    TrainingConfig,
    LoRAConfig,
    QLoRAConfig,
    UnslothConfig,
    save_config,
    load_config,
    merge_configs,
)


def test_training_config_defaults():
    """Test TrainingConfig default values."""
    config = TrainingConfig()
    assert config.model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert config.num_train_epochs == 3
    assert config.learning_rate == 2e-4
    assert config.seed == 42


def test_lora_config_defaults():
    """Test LoRAConfig default values."""
    config = LoRAConfig()
    assert config.r == 8
    assert config.lora_alpha == 16
    assert config.lora_dropout == 0.05
    assert config.task_type == "CAUSAL_LM"


def test_qlora_config_defaults():
    """Test QLoRAConfig default values."""
    config = QLoRAConfig()
    assert config.load_in_4bit is True
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True
    # Check inherited LoRA configs
    assert config.r == 8
    assert config.lora_alpha == 16


def test_unsloth_config_defaults():
    """Test UnslothConfig default values."""
    config = UnslothConfig()
    assert config.max_seq_length == 2048
    assert config.load_in_4bit is True
    assert config.dtype is None
    assert config.use_gradient_checkpointing == "unsloth"
    assert config.random_state == 3407
    assert config.use_rslora is False
    assert config.loftq_config is None
    # Check inherited LoRA configs (note: r is overridden to 16 in UnslothConfig)
    assert config.r == 16
    assert config.lora_alpha == 16


def test_save_and_load_config():
    """Test saving and loading configuration."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = os.path.join(tmpdir, "test_config.yaml")
        
        # Create test config
        test_config = {
            "model": {"name": "test-model"},
            "training": {"epochs": 5},
        }
        
        # Save config
        save_config(test_config, config_path)
        assert os.path.exists(config_path)
        
        # Load config
        loaded_config = load_config(config_path)
        assert loaded_config["model"]["name"] == "test-model"
        assert loaded_config["training"]["epochs"] == 5


def test_merge_configs():
    """Test configuration merging."""
    config1 = {"a": 1, "b": 2}
    config2 = {"b": 3, "c": 4}
    config3 = {"c": 5, "d": 6}
    
    merged = merge_configs(config1, config2, config3)
    
    assert merged["a"] == 1  # From config1
    assert merged["b"] == 3  # Overridden by config2
    assert merged["c"] == 5  # Overridden by config3
    assert merged["d"] == 6  # From config3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
