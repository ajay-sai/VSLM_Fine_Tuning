#!/usr/bin/env python3
"""Example script for exporting Unsloth models for mobile deployment.

This script demonstrates how to export fine-tuned models for deployment on
Android and iOS devices using GGUF format (compatible with llama.cpp).

The exported models can be used with:
- Android: llama.cpp Android, Ollama
- iOS: llama.cpp iOS, Ollama

For best results, install the package first:
    pip install -e .

References:
- https://docs.unsloth.ai/new/deploy-llms-phone
- https://docs.unsloth.ai/basics/inference-and-deployment/unsloth-inference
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
    # truststore is optional; if unavailable or injection fails, continue with defaults.
    pass

# For demo: add src to path (install package with 'pip install -e .' to avoid this)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from methods.unsloth import UnslothTrainer
from utils.config import load_config
from utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Export Unsloth model for mobile deployment"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="Path to trained model directory"
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="./outputs/mobile",
        help="Output path for exported model"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="gguf",
        choices=["gguf"],
        help="Export format (gguf recommended for mobile)"
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default="q4_k_m",
        choices=["q4_k_m", "q5_k_m", "q8_0", "f16"],
        help="Quantization method (q4_k_m recommended for mobile)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/unsloth_config.yaml",
        help="Path to config file (for model specs)"
    )
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    logger.info("=" * 60)
    logger.info("Unsloth Mobile Export Tool")
    logger.info("=" * 60)
    
    # Check if model path exists
    if not os.path.exists(args.model_path):
        logger.error(f"Model path does not exist: {args.model_path}")
        logger.info(
            "Please train a model first using:\n"
            "  python examples/train_unsloth.py"
        )
        return
    
    # Load configuration
    logger.info(f"Loading config from {args.config}")
    config = load_config(args.config)
    unsloth_config = config.get("unsloth", {})
    
    # Initialize trainer (to load the model)
    logger.info("Initializing Unsloth trainer")
    trainer = UnslothTrainer(
        model_name=args.model_path,  # Load from saved path
        max_seq_length=unsloth_config.get("max_seq_length", 2048),
        lora_r=unsloth_config.get("r", 16),
        lora_alpha=unsloth_config.get("lora_alpha", 16),
        lora_dropout=unsloth_config.get("lora_dropout", 0),
        load_in_4bit=unsloth_config.get("load_in_4bit", True),
        dtype=unsloth_config.get("dtype"),
        trust_remote_code=config["model"]["trust_remote_code"],
    )
    
    # Load model
    logger.info(f"Loading model from {args.model_path}")
    trainer.load_model()
    
    # Export for mobile
    logger.info("=" * 60)
    logger.info(f"Exporting model for mobile deployment")
    logger.info(f"  Format: {args.format}")
    logger.info(f"  Quantization: {args.quantization}")
    logger.info(f"  Output: {args.output_path}")
    logger.info("=" * 60)
    
    # Create output directory
    os.makedirs(args.output_path, exist_ok=True)
    
    # Export
    trainer.export_for_mobile(
        save_path=args.output_path,
        export_format=args.format,
        quantization=args.quantization,
    )
    
    logger.info("=" * 60)
    logger.info("Export complete!")
    logger.info("=" * 60)
    
    # Print quantization info
    quant_info = {
        "q4_k_m": "4-bit medium (recommended, ~2.5GB for 7B model)",
        "q5_k_m": "5-bit medium (better quality, ~3GB for 7B model)",
        "q8_0": "8-bit (best quality, ~5GB for 7B model)",
        "f16": "16-bit float (no quantization, ~13GB for 7B model)",
    }
    
    logger.info(f"\nQuantization: {quant_info[args.quantization]}")
    
    # Print mobile deployment instructions
    logger.info("\n" + "=" * 60)
    logger.info("Mobile Deployment Instructions")
    logger.info("=" * 60)
    
    logger.info("\n📱 Android Deployment:")
    logger.info("  1. Use llama.cpp Android:")
    logger.info("     - Download: https://github.com/ggerganov/llama.cpp")
    logger.info("     - Copy GGUF file to device")
    logger.info("     - Run with llama.cpp Android app")
    logger.info("\n  2. Use Ollama:")
    logger.info("     - Install Ollama on Android")
    logger.info("     - Import GGUF model")
    logger.info("     - Run inference")
    
    logger.info("\n🍎 iOS Deployment:")
    logger.info("  1. Use llama.cpp iOS:")
    logger.info("     - Download: https://github.com/ggerganov/llama.cpp")
    logger.info("     - Build iOS app")
    logger.info("     - Add GGUF file to app bundle")
    logger.info("\n  2. Use Ollama:")
    logger.info("     - Install Ollama on iOS")
    logger.info("     - Import GGUF model")
    logger.info("     - Run inference")
    
    logger.info("\n📚 Documentation:")
    logger.info("  - Unsloth Mobile Guide: https://docs.unsloth.ai/new/deploy-llms-phone")
    logger.info("  - llama.cpp: https://github.com/ggerganov/llama.cpp")
    logger.info("  - Ollama: https://ollama.ai")
    
    logger.info("\n" + "=" * 60)
    
    # Print model size estimate
    logger.info("\n💾 Estimated Model Size:")
    model_sizes = {
        "q4_k_m": "~40% of original",
        "q5_k_m": "~50% of original",
        "q8_0": "~70% of original",
        "f16": "100% of original",
    }
    logger.info(f"  {model_sizes[args.quantization]}")
    
    logger.info("\n✨ Next Steps:")
    logger.info("  1. Test the model locally with llama.cpp")
    logger.info("  2. Transfer to mobile device")
    logger.info("  3. Run inference with mobile app")
    logger.info("  4. Optimize batch size and context length for mobile")


if __name__ == "__main__":
    main()
