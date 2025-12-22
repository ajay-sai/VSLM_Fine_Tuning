#!/usr/bin/env python3
"""Hyperparameter tuning script using Optuna.

Finds the best LoRA configuration for the CPU-friendly SmolLM2 model.
"""

import os
import sys
import argparse
import logging
import optuna
import torch

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from methods.lora import LoRATrainer
from data.loader import DatasetLoader
from utils.config import load_config
from utils.logging import setup_logging

logger = logging.getLogger(__name__)

def objective(trial):
    # 1. Suggest hyperparameters
    lr = trial.suggest_float("learning_rate", 1e-5, 1e-3, log=True)
    rank = trial.suggest_categorical("lora_r", [4, 8, 16])
    alpha = trial.suggest_categorical("lora_alpha", [8, 16, 32])
    
    # 2. Load base config (CPU friendly)
    config = load_config("configs/lora_cpu_smoke.yaml")
    
    # 3. Override with suggested params
    config["training"]["learning_rate"] = lr
    config["lora"]["r"] = rank
    config["lora"]["lora_alpha"] = alpha
    
    # Use a unique output dir for this trial
    trial_dir = os.path.join(config["training"]["output_dir"], f"trial_{trial.number}")
    
    # 4. Load Dataset (small subset for speed)
    loader = DatasetLoader()
    dataset = loader.load(
        config["dataset"]["name"],
        split="train",
        num_samples=30  # Keep it very fast
    )
    dataset = loader.prepare_instruction_dataset(dataset)
    
    # Split train/eval
    split_point = int(len(dataset) * 0.8)
    train_dataset = dataset.select(range(split_point))
    eval_dataset = dataset.select(range(split_point, len(dataset)))
    
    # 5. Initialize Trainer
    trainer = LoRATrainer(
        model_name=config["model"]["name"],
        lora_r=config["lora"]["r"],
        lora_alpha=config["lora"]["lora_alpha"],
        lora_dropout=config["lora"]["lora_dropout"],
        target_modules=config["lora"]["target_modules"],
    )
    
    trainer.load_model()
    trainer.setup_lora()
    
    # 6. Train
    # We need to capture the final loss. The standard trainer.train() logs it but doesn't return it easily.
    # For this demo, we'll trust the training loop runs and then evaluate on the holdout set.
    
    trainer.train(
        train_dataset=train_dataset,
        output_dir=trial_dir,
        num_train_epochs=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=config["training"]["learning_rate"],
        max_seq_length=128,
        logging_steps=10,
        save_steps=1000, # Don't save checkpoints to save space
    )
    
    # 7. Evaluate (Calculate Perplexity on holdout)
    # Simple manual evaluation loop since we don't have a dedicated eval method in the Trainer wrapper yet
    model = trainer.model
    tokenizer = trainer.tokenizer
    model.eval()
    
    total_loss = 0
    with torch.no_grad():
        for i in range(len(eval_dataset)):
            inputs = tokenizer(
                eval_dataset[i]["text"], 
                return_tensors="pt", 
                truncation=True, 
                max_length=128
            )
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item()
            
    avg_loss = total_loss / len(eval_dataset)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return perplexity

def main():
    setup_logging(log_level="INFO")
    
    logger.info("Starting Hyperparameter Tuning with Optuna...")
    
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=5)  # Run 5 trials
    
    logger.info("\n" + "="*60)
    logger.info("Tuning Complete!")
    logger.info("="*60)
    logger.info(f"Best Trial: {study.best_trial.number}")
    logger.info(f"Best Perplexity: {study.best_value:.4f}")
    logger.info("Best Params:")
    for key, value in study.best_params.items():
        logger.info(f"  {key}: {value}")

if __name__ == "__main__":
    main()
