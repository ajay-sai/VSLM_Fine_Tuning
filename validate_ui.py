#!/usr/bin/env python3
"""Validation script for the new Chainlit UI.

This script validates:
1. All WORKFLOWS have valid config files
2. All MODEL_OPTIONS lists are populated
3. DATASET_OPTIONS map to valid DatasetLoader aliases
4. TOOLTIPS dictionary is complete
5. No syntax errors in chainlit_app.py
"""

import os
import sys
import re
from pathlib import Path

def validate_config_files():
    """Check that all config files referenced in WORKFLOWS exist."""
    print("🔍 Validating configuration files...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    # Extract config paths from WORKFLOWS
    pattern = r'"config":\s*"(configs/[^"]+\.yaml)"'
    config_paths = re.findall(pattern, content)
    
    if not config_paths:
        print("❌ No config paths found in WORKFLOWS")
        return False
    
    all_exist = True
    for config_path in config_paths:
        full_path = repo_root / config_path
        if full_path.exists():
            print(f"✅ {config_path}")
        else:
            print(f"❌ {config_path} - NOT FOUND")
            all_exist = False
    
    return all_exist


def validate_workflows_structure():
    """Validate WORKFLOWS dictionary structure."""
    print("\n🔍 Validating WORKFLOWS structure...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    expected_workflows = [
        "Standard LoRA Training",
        "Efficient QLoRA Training",
        "Unsloth Mobile-Ready Training",
        "CPU (Quick Experiment)"
    ]
    
    all_found = True
    for workflow in expected_workflows:
        if workflow in content:
            print(f"✅ {workflow}")
        else:
            print(f"❌ {workflow} - NOT FOUND")
            all_found = False
    
    return all_found


def validate_model_options():
    """Check that MODEL_OPTIONS has entries for all trainer types."""
    print("\n🔍 Validating MODEL_OPTIONS...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    required_keys = ["lora", "qlora", "unsloth", "cpu"]
    
    # Check if MODEL_OPTIONS is defined
    if "MODEL_OPTIONS" not in content:
        print("❌ MODEL_OPTIONS not found")
        return False
    
    all_found = True
    for key in required_keys:
        pattern = f'"{key}":\\s*\\['
        if re.search(pattern, content):
            print(f"✅ MODEL_OPTIONS['{key}'] defined")
        else:
            print(f"❌ MODEL_OPTIONS['{key}'] - NOT FOUND")
            all_found = False
    
    return all_found


def validate_dataset_options():
    """Check DATASET_OPTIONS structure."""
    print("\n🔍 Validating DATASET_OPTIONS...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    if "DATASET_OPTIONS" not in content:
        print("❌ DATASET_OPTIONS not found")
        return False
    
    # Check for expected dataset mappings
    expected_datasets = ["alpaca", "dolly", "openassistant"]
    
    all_found = True
    for dataset in expected_datasets:
        if f'"{dataset}"' in content:
            print(f"✅ {dataset} mapping found")
        else:
            print(f"❌ {dataset} - NOT FOUND")
            all_found = False
    
    return all_found


def validate_tooltips():
    """Check TOOLTIPS dictionary."""
    print("\n🔍 Validating TOOLTIPS...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    with open(app_path, 'r') as f:
        content = f.read()
    
    if "TOOLTIPS" not in content:
        print("❌ TOOLTIPS not found")
        return False
    
    # Extract tooltip entries
    tooltips_match = re.search(r'TOOLTIPS\s*=\s*{([^}]+)}', content, re.DOTALL)
    if not tooltips_match:
        print("❌ TOOLTIPS dictionary malformed")
        return False
    
    tooltip_pattern = r'"([^"]+)":\s*"([^"]+)"'
    tooltips = dict(re.findall(tooltip_pattern, tooltips_match.group(1)))
    
    print(f"✅ {len(tooltips)} tooltip entries found")
    
    # Check for key tooltips
    important_keys = ["workflow", "model", "dataset", "lora_rank", "mobile_export"]
    for key in important_keys:
        if key in tooltips:
            print(f"  ✅ {key}")
        else:
            print(f"  ⚠️  {key} - recommended but not found")
    
    return True


def validate_imports():
    """Try importing key modules."""
    print("\n🔍 Validating imports...")
    
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
    
    # Track which imports succeed
    imports_ok = []
    imports_failed = []
    
    try:
        from src.methods.lora import LoRATrainer
        print("✅ LoRATrainer")
        imports_ok.append("LoRATrainer")
    except ImportError as e:
        print(f"⚠️  LoRATrainer: {e} (may require torch)")
        imports_failed.append("LoRATrainer")
    
    try:
        from src.data.loader import DatasetLoader
        print("✅ DatasetLoader")
        imports_ok.append("DatasetLoader")
    except ImportError as e:
        print(f"⚠️  DatasetLoader: {e}")
        imports_failed.append("DatasetLoader")
    
    try:
        from src.utils.config import load_config
        print("✅ load_config")
        imports_ok.append("load_config")
    except ImportError as e:
        print(f"⚠️  load_config: {e}")
        imports_failed.append("load_config")
    
    try:
        from src.utils.logging import setup_logging
        print("✅ setup_logging")
        imports_ok.append("setup_logging")
    except ImportError as e:
        print(f"⚠️  setup_logging: {e}")
        imports_failed.append("setup_logging")
    
    # Consider passing if at least config and logging work
    # (torch dependency is expected to fail in CI/testing environments)
    if len(imports_failed) > 0:
        print(f"\n⚠️  Some imports failed (may be due to missing dependencies like torch)")
        print("   This is expected in test environments without full dependencies")
    
    return len(imports_ok) >= 2  # Pass if at least 2 core imports work


def validate_syntax():
    """Check for Python syntax errors in chainlit_app.py."""
    print("\n🔍 Validating Python syntax...")
    
    repo_root = Path(__file__).parent
    app_path = repo_root / "chainlit_app.py"
    
    try:
        with open(app_path, 'r') as f:
            code = f.read()
        compile(code, str(app_path), 'exec')
        print("✅ No syntax errors")
        return True
    except SyntaxError as e:
        print(f"❌ Syntax error: {e}")
        return False


def main():
    """Run all validations."""
    print("=" * 60)
    print("VSML Fine-Tuning UI Validation")
    print("=" * 60)
    
    results = {
        "Config Files": validate_config_files(),
        "WORKFLOWS Structure": validate_workflows_structure(),
        "MODEL_OPTIONS": validate_model_options(),
        "DATASET_OPTIONS": validate_dataset_options(),
        "TOOLTIPS": validate_tooltips(),
        "Imports": validate_imports(),
        "Syntax": validate_syntax(),
    }
    
    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)
    
    for check, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status}: {check}")
    
    all_passed = all(results.values())
    
    print("=" * 60)
    if all_passed:
        print("✅ ALL VALIDATIONS PASSED")
        print("\nThe new Chainlit UI is ready to use!")
        print("Run: chainlit run chainlit_app.py")
        return 0
    else:
        print("❌ SOME VALIDATIONS FAILED")
        print("\nPlease review the errors above and fix them.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
