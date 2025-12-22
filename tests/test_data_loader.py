"""Tests for dataset loader."""

import pytest
from datasets import Dataset
from src.data.loader import DatasetLoader, create_prompt_template


def test_create_prompt_template():
    """Test prompt template creation."""
    # Test alpaca style
    template = create_prompt_template("alpaca")
    assert "Instruction" in template
    assert "Response" in template
    
    # Test vicuna style
    template = create_prompt_template("vicuna")
    assert "USER" in template
    assert "ASSISTANT" in template


def test_dataset_loader_initialization():
    """Test DatasetLoader initialization."""
    loader = DatasetLoader()
    assert loader.cache_dir is not None
    assert hasattr(loader, "SUPPORTED_DATASETS")


def test_prepare_instruction_dataset():
    """Test instruction dataset preparation."""
    # Create mock dataset
    data = [
        {"instruction": "Test instruction", "input": "Test input", "output": "Test output"},
        {"instruction": "Another test", "input": "", "output": "Another output"},
    ]
    dataset = Dataset.from_list(data)
    
    # Prepare dataset
    loader = DatasetLoader()
    prepared = loader.prepare_instruction_dataset(dataset)
    
    # Check that text field exists
    assert "text" in prepared.column_names
    assert len(prepared) == 2
    
    # Check formatting
    assert "Instruction" in prepared[0]["text"]
    assert "Response" in prepared[0]["text"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
