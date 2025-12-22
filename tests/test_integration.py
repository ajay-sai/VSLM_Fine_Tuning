"""Basic integration test for training pipeline.

Note: These tests use sys.path manipulation for simplicity.

For production testing, install the package and set PYTHONPATH:
    pip install -e .
    export PYTHONPATH=/path/to/project
    pytest tests/

Or use tox or similar testing frameworks that handle environment setup.
"""

import pytest
import os
import sys

# For demo: add src to path (use proper installation for production testing)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


def test_imports():
    """Test that all modules can be imported."""
    # Test method imports
    from src.methods.lora import LoRATrainer
    from src.methods.qlora import QLoRATrainer
    from src.methods.dpo import DPOTrainer
    
    # Test data imports
    from src.data.loader import DatasetLoader, create_prompt_template
    
    # Test evaluation imports
    from src.evaluation.evaluator import ModelEvaluator, BenchmarkMetrics
    from src.evaluation.benchmark import BenchmarkRunner
    
    # Test utils imports
    from src.utils.config import TrainingConfig, LoRAConfig, QLoRAConfig
    from src.utils.logging import setup_logging, MetricsLogger
    
    assert True  # If we get here, all imports worked


def test_triton_compatibility():
    """Test that QLoRA and Unsloth trainers can be imported without Triton errors.
    
    This specifically checks for the 'AttrsDescriptor' import error which can occur
    due to mismatches between torch, triton, and torchao.
    """
    try:
        from src.methods.qlora import QLoRATrainer
        from src.methods.unsloth import UnslothTrainer
    except ImportError as e:
        if "AttrsDescriptor" in str(e):
            pytest.fail(f"Triton compatibility issue detected: {e}. "
                        "Try uninstalling torchao: pip uninstall torchao")
        else:
            raise e


def test_lora_trainer_initialization():
    """Test LoRATrainer can be initialized."""
    from src.methods.lora import LoRATrainer
    
    trainer = LoRATrainer(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        lora_r=8,
        lora_alpha=16,
    )
    
    assert trainer.model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert trainer.lora_r == 8
    assert trainer.lora_alpha == 16
    assert trainer.model is None  # Not loaded yet


def test_qlora_trainer_initialization():
    """Test QLoRATrainer can be initialized."""
    from src.methods.qlora import QLoRATrainer
    
    trainer = QLoRATrainer(
        model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        lora_r=8,
        lora_alpha=16,
    )
    
    assert trainer.model_name == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert trainer.load_in_4bit is True
    assert trainer.model is None  # Not loaded yet


def test_dataset_loader_initialization():
    """Test DatasetLoader can be initialized."""
    from src.data.loader import DatasetLoader
    
    loader = DatasetLoader()
    assert loader.cache_dir is not None
    assert len(loader.SUPPORTED_DATASETS) > 0


def test_benchmark_runner_initialization():
    """Test BenchmarkRunner can be initialized."""
    from src.evaluation.benchmark import BenchmarkRunner
    import tempfile
    
    with tempfile.TemporaryDirectory() as tmpdir:
        runner = BenchmarkRunner(output_dir=tmpdir)
        assert runner.output_dir.exists()
        assert isinstance(runner.results, dict)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
