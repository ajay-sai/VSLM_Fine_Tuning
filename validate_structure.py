#!/usr/bin/env python3
"""
Simple validation script to check project structure without requiring dependencies.
Run this before installing dependencies to ensure everything is in place.
"""

import os
import sys
import re


def check_structure():
    """Check that all expected directories and files exist."""
    print("🔍 Checking project structure...\n")
    
    required_dirs = [
        "src",
        "src/methods",
        "src/data",
        "src/evaluation",
        "src/utils",
        "configs",
        "docs",
        "examples",
        "tests",
    ]
    
    required_files = [
        "README.md",
        "requirements.txt",
        "LICENSE",
        ".gitignore",
        # Source files
        "src/__init__.py",
        "src/methods/__init__.py",
        "src/methods/lora.py",
        "src/methods/qlora.py",
        "src/methods/dpo.py",
        "src/data/__init__.py",
        "src/data/loader.py",
        "src/evaluation/__init__.py",
        "src/evaluation/evaluator.py",
        "src/evaluation/benchmark.py",
        "src/utils/__init__.py",
        "src/utils/config.py",
        "src/utils/logging.py",
        # Configs
        "configs/lora_config.yaml",
        "configs/qlora_config.yaml",
        "configs/dpo_config.yaml",
        # Examples
        "examples/train_lora.py",
        "examples/train_qlora.py",
        "examples/run_benchmark.py",
        # Docs
        "docs/getting_started.md",
        "docs/method_comparison.md",
        "docs/configuration.md",
        "docs/reproducibility.md",
        "docs/faq.md",
        "docs/onboarding.md",
        # Tests
        "tests/__init__.py",
        "tests/test_integration.py",
    ]
    
    all_good = True
    
    # Check directories
    for dir_path in required_dirs:
        if os.path.isdir(dir_path):
            print(f"✅ Directory: {dir_path}")
        else:
            print(f"❌ Missing directory: {dir_path}")
            all_good = False
    
    print()
    
    # Check files
    for file_path in required_files:
        if os.path.isfile(file_path):
            size = os.path.getsize(file_path)
            print(f"✅ File: {file_path} ({size} bytes)")
        else:
            print(f"❌ Missing file: {file_path}")
            all_good = False
    
    return all_good


def check_requirements():
    """Check requirements.txt has expected dependencies."""
    print("\n🔍 Checking requirements.txt...\n")
    
    if not os.path.exists("requirements.txt"):
        print("❌ requirements.txt not found")
        return False
    
    required_packages = [
        "torch",
        "transformers",
        "datasets",
        "peft",
        "accelerate",
        "bitsandbytes",
    ]
    
    try:
        with open("requirements.txt", "r") as f:
            content = f.read()
    except Exception as e:
        print(f"❌ Error reading requirements.txt: {e}")
        return False
    
    all_found = True
    for package in required_packages:
        # Use word boundary to avoid false positives (e.g., 'torch' in 'pytorch-lightning')
        pattern = r'\b' + re.escape(package) + r'\b'
        if re.search(pattern, content, re.IGNORECASE):
            print(f"✅ Found: {package}")
        else:
            print(f"❌ Missing: {package}")
            all_found = False
    
    return all_found


def main():
    """Run all validation checks."""
    print("=" * 60)
    print("VSML Fine-Tuning Project Structure Validation")
    print("=" * 60)
    print()
    
    structure_ok = check_structure()
    requirements_ok = check_requirements()
    
    print("\n" + "=" * 60)
    if structure_ok and requirements_ok:
        print("✅ All validation checks passed!")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Read docs/getting_started.md")
        print("3. Try: python examples/train_lora.py")
    else:
        print("❌ Some validation checks failed")
        print("\nPlease check the output above to see which files or directories are missing.")
        print("Ensure all required project files are present before proceeding.")
        sys.exit(1)
    print("=" * 60)


if __name__ == "__main__":
    main()
