#!/usr/bin/env python3
"""Complete workflow: Unsloth training + mobile export.

This example demonstrates the complete workflow from training a model
with Unsloth to exporting it for mobile deployment.

Steps:
1. Load and prepare dataset
2. Initialize Unsloth trainer
3. Fine-tune model (2-5x faster than standard LoRA)
4. Save model in multiple formats
5. Export for mobile (Android/iOS)
6. Test inference

References:
- https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/tutorial-how-to-finetune-llama-3-and-use-in-ollama
- https://docs.unsloth.ai/new/deploy-llms-phone
"""

import os
import sys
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
    # Setup logging
    setup_logging(log_level="INFO")
    
    logger.info("=" * 70)
    logger.info("Complete Unsloth Workflow: Training → Mobile Deployment")
    logger.info("=" * 70)
    
    # ========================================================================
    # Step 1: Load Configuration
    # ========================================================================
    logger.info("\n📋 Step 1: Loading Configuration")
    config = load_config("configs/unsloth_config.yaml")
    
    # Use small dataset for demo
    config["dataset"]["max_samples"] = 50
    config["training"]["num_train_epochs"] = 1
    
    logger.info(f"Model: {config['model']['name']}")
    logger.info(f"Dataset: {config['dataset']['name']} (limited to 50 samples)")
    
    # ========================================================================
    # Step 2: Prepare Dataset
    # ========================================================================
    logger.info("\n📊 Step 2: Preparing Dataset")
    loader = DatasetLoader()
    dataset = loader.load(
        config["dataset"]["name"],
        split=config["dataset"]["split"],
        num_samples=config["dataset"].get("max_samples")
    )
    dataset = loader.prepare_instruction_dataset(dataset)
    logger.info(f"Dataset size: {len(dataset)} samples")
    
    # ========================================================================
    # Step 3: Initialize Unsloth Trainer
    # ========================================================================
    logger.info("\n🚀 Step 3: Initializing Unsloth Trainer")
    logger.info("Unsloth provides 2-5x faster training with 80% less memory!")
    
    unsloth_config = config.get("unsloth", {})
    trainer = UnslothTrainer(
        model_name=config["model"]["name"],
        max_seq_length=unsloth_config.get("max_seq_length", 2048),
        lora_r=unsloth_config.get("r", 16),
        lora_alpha=unsloth_config.get("lora_alpha", 16),
        lora_dropout=unsloth_config.get("lora_dropout", 0),
        load_in_4bit=unsloth_config.get("load_in_4bit", True),
        use_gradient_checkpointing=unsloth_config.get("use_gradient_checkpointing", "unsloth"),
    )
    
    # ========================================================================
    # Step 4: Load and Setup Model
    # ========================================================================
    logger.info("\n🔧 Step 4: Loading Model with Unsloth Optimizations")
    trainer.load_model()
    trainer.setup_lora()
    
    # ========================================================================
    # Step 5: Fine-Tune Model
    # ========================================================================
    logger.info("\n🎯 Step 5: Starting Training")
    logger.info("Training with Unsloth's optimized kernels...")
    
    trainer.train(
        train_dataset=dataset,
        output_dir=config["training"]["output_dir"],
        num_train_epochs=config["training"]["num_train_epochs"],
        per_device_train_batch_size=config["training"]["per_device_train_batch_size"],
        gradient_accumulation_steps=config["training"]["gradient_accumulation_steps"],
        learning_rate=config["training"]["learning_rate"],
        logging_steps=config["training"]["logging_steps"],
        save_steps=config["training"]["save_steps"],
    )
    
    logger.info("✅ Training complete!")
    
    # ========================================================================
    # Step 6: Save Model (Multiple Formats)
    # ========================================================================
    logger.info("\n💾 Step 6: Saving Model in Multiple Formats")
    
    base_output = config["training"]["output_dir"]
    
    # Format 1: LoRA adapters only (smallest, requires base model)
    lora_path = os.path.join(base_output, "lora_adapters")
    logger.info(f"Saving LoRA adapters to {lora_path}")
    trainer.save_model(lora_path, save_method="lora")
    
    # Format 2: Merged 16-bit (recommended for deployment)
    merged_path = os.path.join(base_output, "merged_16bit")
    logger.info(f"Saving merged 16-bit model to {merged_path}")
    trainer.save_model(merged_path, save_method="merged_16bit")
    
    # Format 3: Merged 4-bit (smallest full model)
    merged_4bit_path = os.path.join(base_output, "merged_4bit")
    logger.info(f"Saving merged 4-bit model to {merged_4bit_path}")
    trainer.save_model(merged_4bit_path, save_method="merged_4bit")
    
    # ========================================================================
    # Step 7: Test Generation
    # ========================================================================
    logger.info("\n🧪 Step 7: Testing Generation")
    test_prompts = [
        "### Instruction:\nExplain what is machine learning.\n\n### Response:\n",
        "### Instruction:\nWrite a Python function to sort a list.\n\n### Response:\n",
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        logger.info(f"\nTest {i}:")
        logger.info(f"Prompt: {prompt[:50]}...")
        generated = trainer.generate(prompt, max_new_tokens=100)
        logger.info(f"Generated: {generated[:200]}...")
    
    # ========================================================================
    # Step 8: Export for Mobile Deployment
    # ========================================================================
    logger.info("\n📱 Step 8: Exporting for Mobile Deployment")
    
    mobile_export_config = config.get("mobile_export", {})
    mobile_path = mobile_export_config.get("output_path", os.path.join(base_output, "mobile"))
    quantization = mobile_export_config.get("quantization", "q4_k_m")
    
    logger.info(f"Export format: GGUF")
    logger.info(f"Quantization: {quantization}")
    logger.info(f"Output path: {mobile_path}")
    
    os.makedirs(mobile_path, exist_ok=True)
    
    try:
        trainer.export_for_mobile(
            save_path=mobile_path,
            export_format="gguf",
            quantization=quantization,
        )
        logger.info("✅ Mobile export complete!")
    except Exception as e:
        logger.warning(f"Mobile export failed: {e}")
        logger.info("This is expected if using a non-merged model or if export is not supported.")
    
    # ========================================================================
    # Summary
    # ========================================================================
    logger.info("\n" + "=" * 70)
    logger.info("🎉 Workflow Complete!")
    logger.info("=" * 70)
    
    logger.info("\n📦 Model Outputs:")
    logger.info(f"  • LoRA adapters: {lora_path}")
    logger.info(f"  • Merged 16-bit: {merged_path}")
    logger.info(f"  • Merged 4-bit: {merged_4bit_path}")
    logger.info(f"  • Mobile (GGUF): {mobile_path}")
    
    logger.info("\n🚀 Next Steps:")
    logger.info("  1. Test model locally:")
    logger.info("     llama.cpp: ./main -m model.gguf -p 'Your prompt'")
    logger.info("     Ollama: ollama run model 'Your prompt'")
    logger.info("\n  2. Deploy to mobile:")
    logger.info("     See docs/MOBILE_DEPLOYMENT.md for detailed instructions")
    logger.info("\n  3. Optimize for your use case:")
    logger.info("     - Adjust quantization (q4_k_m, q5_k_m, q8_0)")
    logger.info("     - Tune context length (max_seq_length)")
    logger.info("     - Test on target device")
    
    logger.info("\n📚 Resources:")
    logger.info("  • Unsloth Mobile Guide: https://docs.unsloth.ai/new/deploy-llms-phone")
    logger.info("  • llama.cpp: https://github.com/ggerganov/llama.cpp")
    logger.info("  • Ollama: https://ollama.ai")
    
    logger.info("\n" + "=" * 70)


if __name__ == "__main__":
    main()
