#!/usr/bin/env python3
"""Example script for fine-tuning with Unsloth.

Unsloth provides 2-5x faster training and 80% less memory usage compared to
standard LoRA training. This script demonstrates how to use Unsloth for
efficient fine-tuning on small to medium-sized models.

For best results, install the package first:
    pip install -e .

Then you can import directly without path manipulation:
    from src.methods.unsloth import UnslothTrainer

This script uses sys.path for demo purposes to work without installation.

References:
- https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/tutorial-how-to-finetune-llama-3-and-use-in-ollama
- https://docs.unsloth.ai/new/3x-faster-training-packing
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
    # If truststore is unavailable or fails, fall back to the default SSL configuration.
    pass

# For demo: add src to path (install package with 'pip install -e .' to avoid this)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from methods.unsloth import UnslothTrainer
from data.loader import DatasetLoader
from utils.config import load_config
from utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Fine-tune with Unsloth")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/unsloth_config.yaml",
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
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to use (overrides config)"
    )
    parser.add_argument(
        "--packing",
        action="store_true",
        help="Enable sequence packing for 3x faster training"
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
    if args.max_samples:
        config["dataset"]["max_samples"] = args.max_samples
    if args.packing:
        config["training"]["packing"] = True
    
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
    
    # Get Unsloth config
    unsloth_config = config.get("unsloth", {})
    
    # Initialize trainer
    logger.info("Initializing Unsloth trainer")
    logger.info("Unsloth provides 2-5x faster training with optimized kernels")
    trainer = UnslothTrainer(
        model_name=config["model"]["name"],
        max_seq_length=unsloth_config.get("max_seq_length", 2048),
        lora_r=unsloth_config.get("r", 16),
        lora_alpha=unsloth_config.get("lora_alpha", 16),
        lora_dropout=unsloth_config.get("lora_dropout", 0),
        target_modules=unsloth_config.get("target_modules"),
        load_in_4bit=unsloth_config.get("load_in_4bit", True),
        dtype=unsloth_config.get("dtype"),
        use_gradient_checkpointing=unsloth_config.get("use_gradient_checkpointing", "unsloth"),
        random_state=unsloth_config.get("random_state", 3407),
        use_rslora=unsloth_config.get("use_rslora", False),
        loftq_config=unsloth_config.get("loftq_config"),
        trust_remote_code=config["model"]["trust_remote_code"],
    )
    
    # Load and setup model
    trainer.load_model()
    trainer.setup_lora()
    
    # Train
    logger.info("Starting training with Unsloth optimizations")
    if config["training"].get("packing", False):
        logger.info("Sequence packing enabled - expect 3x faster training!")
    
    trainer.train(
        train_dataset=dataset,
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        max_seq_length=unsloth_config.get("max_seq_length", 2048),
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
        warmup_steps=config["training"].get("warmup_steps", 5),
        max_steps=config["training"].get("max_steps", -1),
        weight_decay=config["training"].get("weight_decay", 0.01),
        lr_scheduler_type=config["training"].get("lr_scheduler_type", "linear"),
        seed=config.get("seed", 3407),
        packing=config["training"].get("packing", False),
    )
    
    # Save final model
    final_output = os.path.join(config["training"]["output_dir"], "final_model")
    logger.info(f"Saving final model to {final_output}")
    
    # Save merged model in 16-bit for best compatibility
    trainer.save_model(final_output, save_method="merged_16bit")
    
    # Test generation
    logger.info("Testing generation with Unsloth's optimized inference")
    test_prompt = "### Instruction:\nExplain what is machine learning.\n\n### Response:\n"
    generated = trainer.generate(test_prompt, max_new_tokens=100)
    logger.info(f"Generated text:\n{generated}")
    
    logger.info("Training complete!")
    logger.info(
        "\nNext steps:\n"
        "  1. Export for mobile: python examples/export_for_mobile.py\n"
        "  2. Test with Ollama: See https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/tutorial-how-to-finetune-llama-3-and-use-in-ollama\n"
        "  3. Deploy to phone: See https://docs.unsloth.ai/new/deploy-llms-phone"
    )


if __name__ == "__main__":
    main()
