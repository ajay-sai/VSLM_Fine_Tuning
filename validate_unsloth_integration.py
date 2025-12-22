#!/usr/bin/env python3
"""Validate Unsloth integration without requiring Unsloth installation.

This script checks if all the Unsloth integration components are properly
structured and importable (excluding actual Unsloth dependencies).
"""

import sys
import os

# Add src to path - script is in project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def validate_config():
    """Validate UnslothConfig."""
    print("✓ Testing UnslothConfig...")
    from src.utils.config import UnslothConfig
    
    config = UnslothConfig()
    assert config.max_seq_length == 2048
    assert config.load_in_4bit is True
    assert config.use_gradient_checkpointing == "unsloth"
    print("  ✓ UnslothConfig works correctly")

def validate_yaml_config():
    """Validate YAML configuration."""
    print("✓ Testing YAML configuration...")
    from src.utils.config import load_config
    
    config = load_config("configs/unsloth_config.yaml")
    assert "unsloth" in config
    assert "model" in config
    assert "training" in config
    assert config["unsloth"]["max_seq_length"] == 2048
    print("  ✓ YAML configuration is valid")

def validate_example_scripts():
    """Validate example scripts exist and have proper structure."""
    print("✓ Testing example scripts...")
    
    scripts = [
        "examples/train_unsloth.py",
        "examples/export_for_mobile.py",
        "examples/complete_unsloth_workflow.py",
    ]
    
    for script in scripts:
        assert os.path.exists(script), f"Script not found: {script}"
        with open(script, 'r') as f:
            content = f.read()
            assert "#!/usr/bin/env python3" in content, f"Missing shebang: {script}"
            assert "import" in content, f"No imports: {script}"
    
    print(f"  ✓ All {len(scripts)} example scripts exist")

def validate_documentation():
    """Validate documentation files."""
    print("✓ Testing documentation...")
    
    docs = [
        "docs/MOBILE_DEPLOYMENT.md",
        "docs/UNSLOTH_QUICKSTART.md",
    ]
    
    for doc in docs:
        assert os.path.exists(doc), f"Documentation not found: {doc}"
        with open(doc, 'r') as f:
            content = f.read()
            assert len(content) > 100, f"Documentation too short: {doc}"
    
    print(f"  ✓ All {len(docs)} documentation files exist")

def validate_trainer_structure():
    """Validate UnslothTrainer structure (without importing due to dependencies)."""
    print("✓ Testing UnslothTrainer structure...")
    
    trainer_file = "src/methods/unsloth.py"
    assert os.path.exists(trainer_file), "Trainer file not found"
    
    with open(trainer_file, 'r') as f:
        content = f.read()
        
        # Check required methods
        required_methods = [
            "def __init__",
            "def load_model",
            "def setup_lora",
            "def train",
            "def save_model",
            "def export_for_mobile",
            "def generate",
        ]
        
        for method in required_methods:
            assert method in content, f"Missing method: {method}"
    
    print("  ✓ UnslothTrainer has all required methods")

def validate_tests():
    """Validate test structure."""
    print("✓ Testing test files...")
    
    test_file = "tests/test_unsloth.py"
    assert os.path.exists(test_file), "Test file not found"
    
    with open(test_file, 'r') as f:
        content = f.read()
        
        # Check test methods
        test_methods = [
            "def test_initialization",
            "def test_load_model",
            "def test_setup_lora",
            "def test_train",
            "def test_save_model",
            "def test_export_for_mobile",
            "def test_generate",
        ]
        
        for method in test_methods:
            assert method in content, f"Missing test: {method}"
    
    print("  ✓ Test file has all required tests")

def validate_readme():
    """Validate README updates."""
    print("✓ Testing README updates...")
    
    with open("README.md", 'r') as f:
        content = f.read()
        
        # Check for Unsloth mentions
        assert "Unsloth" in content, "Unsloth not mentioned in README"
        assert "mobile" in content.lower(), "Mobile deployment not mentioned"
        assert "MOBILE_DEPLOYMENT.md" in content, "Mobile deployment guide not linked"
        assert "UNSLOTH_QUICKSTART.md" in content, "Unsloth quickstart not linked"
    
    print("  ✓ README properly updated")

def main():
    print("=" * 70)
    print("Validating Unsloth Integration")
    print("=" * 70)
    print()
    
    try:
        validate_config()
        validate_yaml_config()
        validate_example_scripts()
        validate_documentation()
        validate_trainer_structure()
        validate_tests()
        validate_readme()
        
        print()
        print("=" * 70)
        print("✅ All validation checks passed!")
        print("=" * 70)
        print()
        print("Integration Summary:")
        print("  • UnslothTrainer implemented with all required methods")
        print("  • UnslothConfig dataclass created")
        print("  • Configuration YAML created")
        print("  • 3 example scripts created")
        print("  • 2 documentation guides created")
        print("  • Comprehensive unit tests added")
        print("  • README updated with Unsloth information")
        print()
        print("Next Steps:")
        print("  1. Install Unsloth: pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'")
        print("  2. Run training: python examples/train_unsloth.py")
        print("  3. Export for mobile: python examples/export_for_mobile.py")
        print()
        return 0
        
    except AssertionError as e:
        print()
        print("=" * 70)
        print(f"❌ Validation failed: {e}")
        print("=" * 70)
        return 1
    except Exception as e:
        print()
        print("=" * 70)
        print(f"❌ Unexpected error: {e}")
        print("=" * 70)
        return 1

if __name__ == "__main__":
    sys.exit(main())
