#!/usr/bin/env python3
"""Example script for fine-tuning with QLoRA.

For best results, install the package first:
    pip install -e .

Then you can import directly without path manipulation:
    from src.methods.qlora import QLoRATrainer

This script uses sys.path for demo purposes to work without installation.
"""

import os
import sys
import argparse
import logging

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

# For demo: add src to path (install package with 'pip install -e .' to avoid this)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from methods.qlora import QLoRATrainer
from data.loader import DatasetLoader
from utils.config import load_config
from utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune with QLoRA")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/qlora_config.yaml",
        help="Path to config file"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Model name (overrides config)"
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset name (overrides config)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (overrides config)"
    )
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Load configuration
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)
    
    # Override with command line args
    if args.model_name:
        config["model"]["name"] = args.model_name
    if args.dataset_name:
        config["dataset"]["name"] = args.dataset_name
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    
    # Load dataset
    logger.info("Loading dataset")
    loader = DatasetLoader()
    dataset = loader.load(
        config["dataset"]["name"],
        split=config["dataset"]["split"],
        num_samples=config["dataset"].get("max_samples")
    )
    
    # Prepare dataset for instruction following
    dataset = loader.prepare_instruction_dataset(dataset)
    
    logger.info(f"Dataset size: {len(dataset)}")
    
    # Initialize trainer
    logger.info("Initializing QLoRA trainer")
    trainer = QLoRATrainer(
        model_name=config["model"]["name"],
        lora_r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        target_modules=config["lora"]["target_modules"],
        load_in_4bit=config["quantization"]["load_in_4bit"],
        bnb_4bit_compute_dtype=config["quantization"]["bnb_4bit_compute_dtype"],
        bnb_4bit_quant_type=config["quantization"]["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=config["quantization"]["bnb_4bit_use_double_quant"],
        trust_remote_code=config["model"]["trust_remote_code"],
    )
    
    # Load and setup model
    trainer.load_model()
    trainer.setup_lora()
    
    # Train
    logger.info("Starting training")
    trainer.train(
        train_dataset=dataset,
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        max_seq_length=config["training"]["max_seq_length"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
    )
    
    # Save final model
    final_output = os.path.join(config["training"]["output_dir"], "final_model")
    logger.info(f"Saving final model to {final_output}")
    trainer.save_model(final_output)
    
    # Test generation
    logger.info("Testing generation")
    test_prompt = "### Instruction:\nExplain what is machine learning.\n\n### Response:\n"
    generated = trainer.generate(test_prompt, max_new_tokens=100)
    logger.info(f"Generated text:\n{generated}")
    
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
