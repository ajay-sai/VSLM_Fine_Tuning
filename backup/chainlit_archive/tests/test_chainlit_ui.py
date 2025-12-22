"""Tests for Chainlit UI application."""

import pytest
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Check if optional dependencies are available
CHAINLIT_AVAILABLE = False
TORCH_AVAILABLE = False

try:
    import chainlit  # noqa: F401
    CHAINLIT_AVAILABLE = True
except ImportError:
    pass

try:
    import torch  # noqa: F401
    TORCH_AVAILABLE = True
except ImportError:
    pass


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch not installed")
def test_chainlit_app_imports():
    """Test that chainlit_app.py can be imported without errors."""
    # We can't fully test Chainlit without running it, but we can check imports
    try:
        import yaml
        from src.methods.lora import LoRATrainer
        from src.data.loader import DatasetLoader
        from src.utils.config import load_config, save_config
        from src.utils.logging import setup_logging
        assert True
    except ImportError as e:
        pytest.fail(f"Failed to import required modules: {e}")


@pytest.mark.skipif(not CHAINLIT_AVAILABLE, reason="chainlit not installed")
def test_available_configs_exist():
    """Test that all referenced config files exist."""
    # Extract WORKFLOWS by parsing the file instead of importing
    # This avoids torch dependency issues
    import re
    
    repo_root = Path(__file__).parent.parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    # Extract config paths from the WORKFLOWS dict
    # Look for pattern: "config": "path/to/config.yaml"
    pattern = r'"config":\s*"(configs/[^"]+\.yaml)"'
    config_paths = re.findall(pattern, content)
    
    assert len(config_paths) > 0, "No configurations found in WORKFLOWS in chainlit_app.py"
    
    for config_path in config_paths:
        full_path = repo_root / config_path
        assert full_path.exists(), f"Config file not found: {config_path}"


@pytest.mark.skipif(not CHAINLIT_AVAILABLE, reason="chainlit not installed")
def test_workflows_structure():
    """Test that WORKFLOWS dictionary is properly structured."""
    import re
    
    repo_root = Path(__file__).parent.parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    # Look for WORKFLOWS dictionary definition
    workflows_match = re.search(r'WORKFLOWS\s*=\s*{', content)
    assert workflows_match, "WORKFLOWS dictionary not found in chainlit_app.py"
    
    # Verify it has expected workflow entries
    expected_workflows = [
        "Standard LoRA Training",
        "Efficient QLoRA Training",
        "Unsloth Mobile-Ready Training",
        "CPU (Quick Experiment)"
    ]
    
    for workflow in expected_workflows:
        assert workflow in content, f"Expected workflow '{workflow}' not found in WORKFLOWS"


@pytest.mark.skipif(not CHAINLIT_AVAILABLE, reason="chainlit not installed")
def test_tooltips_structure():
    """Test that tooltips dictionary is properly structured."""
    # Extract TOOLTIPS by parsing the file instead of importing
    import re
    
    repo_root = Path(__file__).parent.parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    # Look for TOOLTIPS dictionary definition
    tooltips_match = re.search(r'TOOLTIPS\s*=\s*{([^}]+)}', content, re.DOTALL)
    assert tooltips_match, "TOOLTIPS dictionary not found in chainlit_app.py"
    
    # Extract individual tooltip entries
    tooltip_pattern = r'"([^"]+)":\s*"([^"]+)"'
    tooltips = dict(re.findall(tooltip_pattern, tooltips_match.group(1)))
    
    assert len(tooltips) > 0, "No tooltips found in chainlit_app.py"
    
    # Check that all values are non-empty strings
    for key, value in tooltips.items():
        assert isinstance(key, str), f"Tooltip key {key} should be a string"
        assert isinstance(value, str), f"Tooltip value for {key} should be a string"
        assert len(value) > 0, f"Tooltip for {key} should not be empty"


def test_chainlit_config_exists():
    """Test that Chainlit configuration file exists."""
    repo_root = Path(__file__).parent.parent
    config_path = repo_root / ".chainlit" / "config.toml"
    
    assert config_path.exists(), "Chainlit config file .chainlit/config.toml not found"


def test_chainlit_app_file_exists():
    """Test that main chainlit_app.py exists."""
    repo_root = Path(__file__).parent.parent
    app_path = repo_root / "chainlit_app.py"
    
    assert app_path.exists(), "chainlit_app.py not found in repository root"


def test_chainlit_docs_exist():
    """Test that Chainlit documentation exists."""
    repo_root = Path(__file__).parent.parent
    docs_path = repo_root / "docs" / "CHAINLIT_UI.md"
    
    assert docs_path.exists(), "Chainlit UI documentation not found at docs/CHAINLIT_UI.md"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
