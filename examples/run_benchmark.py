#!/usr/bin/env python3
"""Benchmark runner script to compare fine-tuning methods.

For best results, install the package first:
    pip install -e .

Then you can import directly without path manipulation.

This script uses sys.path for demo purposes to work without installation.
"""

import os
import sys
import argparse
import logging

import torch

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

# For demo: add src to path (install package with 'pip install -e .' to avoid this)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from methods.lora import LoRATrainer
from methods.qlora import QLoRATrainer
from data.loader import DatasetLoader
from evaluation.benchmark import BenchmarkRunner
from utils.config import load_config
from utils.logging import setup_logging

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run benchmark comparison")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["lora", "qlora"],
        help="Methods to benchmark (lora, qlora, dpo)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./benchmark_results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=100,
        help="Maximum samples for quick benchmarking"
    )
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(log_level="INFO")
    
    # Initialize benchmark runner
    runner = BenchmarkRunner(output_dir=args.output_dir)
    
    # Load dataset once for all methods
    logger.info("Loading dataset")
    loader = DatasetLoader()
    dataset = loader.load(
        "tatsu-lab/alpaca",
        split="train",
        num_samples=args.max_samples
    )
    dataset = loader.prepare_instruction_dataset(dataset)
    
    # Split into train/eval
    split_point = int(len(dataset) * 0.9)
    train_dataset = dataset.select(range(split_point))
    eval_dataset = dataset.select(range(split_point, len(dataset)))
    
    logger.info(f"Train size: {len(train_dataset)}, Eval size: {len(eval_dataset)}")
    
    # Test prompts for generation evaluation
    eval_prompts = [
        "### Instruction:\nExplain machine learning in simple terms.\n\n### Response:\n",
        "### Instruction:\nWhat is the capital of France?\n\n### Response:\n",
        "### Instruction:\nWrite a haiku about coding.\n\n### Response:\n",
    ]
    
    # Benchmark each method
    for method_name in args.methods:
        logger.info(f"\n{'='*60}")
        logger.info(f"Benchmarking: {method_name.upper()}")
        logger.info(f"{'='*60}\n")
        
        try:
            # Use a consistent base model for quick comparisons.
            base_config = load_config("configs/cpu_config.yaml")

            if method_name in ("lora",) or method_name.startswith("lora_r"):
                config = base_config

                # Parse method variations
                if method_name.startswith("lora_r"):
                    rank = int(method_name.split("_r")[1])
                    config["lora"]["r"] = rank
                    config["lora"]["lora_alpha"] = rank * 2  # Standard heuristic
                    display_name = f"LoRA (r={rank})"
                else:
                    display_name = "LoRA (Default)"

                trainer = LoRATrainer(
                    model_name=config["model"]["name"],
                    lora_r=config["lora"]["r"],
                    lora_alpha=config["lora"]["lora_alpha"],
                    lora_dropout=config["lora"]["lora_dropout"],
                    target_modules=config["lora"]["target_modules"],
                    trust_remote_code=config["model"].get("trust_remote_code", False),
                )

            elif method_name == "qlora":
                if not torch.cuda.is_available():
                    logger.warning("Skipping QLoRA: CUDA not available")
                    continue

                config = load_config("configs/qlora_config.yaml")
                display_name = "QLoRA (4-bit)"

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
                    trust_remote_code=config["model"].get("trust_remote_code", False),
                )

            else:
                logger.warning(f"Skipping unknown method: {method_name}")
                continue
            
            runner.run_benchmark(
                method_name=display_name,
                trainer=trainer,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                training_config={
                    "num_train_epochs": 1,
                    "per_device_train_batch_size": 1,
                    "gradient_accumulation_steps": 4,
                    "learning_rate": 2e-4,
                    "max_seq_length": 256,
                    "logging_steps": 5,
                    "save_steps": 1000,
                },
                eval_prompts=eval_prompts,
            )
                
        except Exception as e:
            logger.error(f"Benchmark failed for {method_name}: {e}", exc_info=True)
            continue
    
    # Generate comparison and report
    logger.info("\n" + "="*60)
    logger.info("Generating comparison report")
    logger.info("="*60 + "\n")
    
    runner.compare_methods()
    report = runner.generate_report()
    
    print("\n" + report)
    
    logger.info(f"\nBenchmark complete! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
