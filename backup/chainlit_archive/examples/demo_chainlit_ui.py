#!/usr/bin/env python3
"""Demo script showing Chainlit UI structure and commands.

This script demonstrates the key features of the Chainlit UI without
actually running training. It's useful for testing and documentation.
"""

import os
import sys

# Add parent directory to path to allow imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.config import load_config

# Configuration files available in the UI
CONFIGS = {
    "LoRA": "configs/lora_config.yaml",
    "QLoRA": "configs/qlora_config.yaml",
    # "DPO": "configs/dpo_config.yaml",  # DPO not yet available in UI
    "CPU": "configs/cpu_config.yaml",
}

print("=" * 70)
print("VSML Fine-Tuning Chainlit UI Demo")
print("=" * 70)
print()

print("📋 Available Configurations:")
print("-" * 70)
for name, path in CONFIGS.items():
    if os.path.exists(path):
        config = load_config(path)
        model_name = config.get("model", {}).get("name", "Unknown")
        dataset = config.get("dataset", {}).get("name", "Unknown")
        print(f"  {name:15} | Model: {model_name:45} | Dataset: {dataset}")
    else:
        print(f"  {name:15} | ❌ Config file not found: {path}")
print()

print("🎯 Example Workflow:")
print("-" * 70)
print("""
1. Start the Chainlit UI:
   $ chainlit run chainlit_app.py

2. In the browser, type commands:
   User: start
   Bot: [Shows configuration options]

3. Select a configuration:
   User: select: CPU
   Bot: [Loads CPU-friendly config for quick experiments]

4. Customize parameters:
   User: edit: max_samples = 50
   Bot: [Updates configuration and shows tooltip]

   User: edit: num_train_epochs = 1
   Bot: [Updates configuration]

5. Start training:
   User: train
   Bot: [Shows progress through stages:
         📁 Loading Dataset
         🤖 Loading Model
         ⚙️ Setting up LoRA
         🏋️ Training
         💾 Saving Model]

6. Get help anytime:
   User: help
   Bot: [Shows all available commands]

   User: info
   Bot: [Educational content about LoRA, QLoRA, DPO]
""")

print("📊 Training Stages Visualization:")
print("-" * 70)
stages = [
    "1. 📁 Loading Dataset - Prepares instruction-following data",
    "2. 🤖 Loading Model - Loads base model and tokenizer",
    "3. ⚙️ Setting up LoRA - Applies parameter-efficient adaptation",
    "4. 🏋️ Training - Fine-tunes with real-time progress",
    "5. 💾 Saving Model - Saves trained weights",
]
for stage in stages:
    print(f"  {stage}")
print()

print("🎓 Educational Features:")
print("-" * 70)
print("  • Parameter tooltips explain what each setting does")
print("  • Method information teaches LoRA, QLoRA, and DPO concepts")
print("  • Real-time feedback during configuration")
print("  • Suggested values for quick experiments")
print()

print("💡 Quick Commands Reference:")
print("-" * 70)
commands = {
    "start": "Begin configuration setup",
    "select: <name>": "Choose a preset configuration",
    "edit: <param> = <value>": "Modify a parameter",
    "show config": "Display current configuration",
    "train": "Start training process",
    "help": "Show all commands",
    "info": "Learn about fine-tuning methods",
}
for cmd, desc in commands.items():
    print(f"  {cmd:25} - {desc}")
print()

print("✅ Demo complete! Run 'chainlit run chainlit_app.py' to start the UI")
print("=" * 70)
