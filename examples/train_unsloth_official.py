#!/usr/bin/env python3
"""
Official Unsloth Fine-Tuning Example
Following: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide

This script demonstrates the OFFICIAL Unsloth pattern for fine-tuning LLMs.
No custom trainers, no workarounds - just standard Unsloth + HuggingFace.
"""

import torch
from typing import Optional
from unsloth import FastLanguageModel, get_peft_model
from transformers import TrainingArguments, Trainer, DataCollatorForSeq2Seq
from datasets import load_dataset
import argparse
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Official Unsloth fine-tuning example",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Model arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default="unsloth/TinyLlama-1.1B-Chat",
        help="HuggingFace model ID (preferably unsloth versions)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length for training",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        default=True,
        help="Load model in 4-bit quantization (QLoRA)",
    )
    parser.add_argument(
        "--load-in-16bit",
        action="store_true",
        help="Load model in 16-bit (LoRA, uses more VRAM)",
    )
    
    # LoRA arguments
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    
    # Training arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="tatsu-lab/alpaca",
        help="Dataset name from HuggingFace",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of samples to use (for quick testing)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/unsloth_official",
        help="Output directory for checkpoints",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=1,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per GPU",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=10,
        help="Number of warmup steps",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    
    # Inference arguments
    parser.add_argument(
        "--test-inference",
        action="store_true",
        help="Test inference after training",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Max new tokens for inference",
    )
    
    return parser.parse_args()


def format_dataset(examples, tokenizer):
    """Format dataset for instruction following"""
    output_texts = []
    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        input_text = examples["input"][i]
        output = examples["output"][i]
        
        text = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        
        output_texts.append(text)
    
    return {"text": output_texts}


def load_model_and_tokenizer(args):
    """Load model and tokenizer using official Unsloth pattern"""
    logger.info(f"Loading model: {args.model_name}")
    
    # Handle 4-bit vs 16-bit loading
    load_in_4bit = args.load_in_4bit and not args.load_in_16bit
    load_in_16bit = args.load_in_16bit
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        dtype=torch.float16,
        load_in_4bit=load_in_4bit,
        load_in_16bit=load_in_16bit,
    )
    
    logger.info(f"✅ Model loaded: {args.model_name}")
    return model, tokenizer


def setup_lora(model, args):
    """Setup LoRA using official Unsloth pattern"""
    logger.info(f"Setting up LoRA with r={args.lora_r}, alpha={args.lora_alpha}")
    
    model = get_peft_model(
        model,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",
        use_rslora=False,
    )
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"✅ LoRA configured | Trainable params: {trainable:,}")
    return model


def prepare_dataset(args, tokenizer):
    """Prepare and format dataset"""
    logger.info(f"Loading dataset: {args.dataset}")
    
    dataset = load_dataset(args.dataset, split="train").select(
        range(min(args.num_samples, 1000))
    )
    
    logger.info(f"✅ Dataset loaded: {len(dataset)} samples")
    
    # Format for instruction following
    dataset = dataset.map(
        lambda x: format_dataset(x, tokenizer),
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    logger.info(f"✅ Dataset formatted")
    return dataset


def train(model, tokenizer, dataset, args):
    """Train the model using official Unsloth pattern"""
    logger.info("Starting training...")
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        warmup_steps=args.warmup_steps,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        bf16=torch.cuda.is_available(),
        optim="paged_adamw_8bit",
        max_grad_norm=1.0,
    )
    
    trainer = Trainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )
    
    trainer.train()
    logger.info("✅ Training complete!")
    
    # Save the model
    model.save_pretrained(f"{args.output_dir}/lora_model")
    tokenizer.save_pretrained(f"{args.output_dir}/lora_model")
    logger.info(f"✅ Model saved to {args.output_dir}/lora_model")
    
    return model


def test_inference(model, tokenizer, args):
    """Test inference using official Unsloth pattern"""
    logger.info("Testing inference...")
    
    # Switch to inference mode (2x faster with Unsloth)
    FastLanguageModel.for_inference(model)
    
    test_prompts = [
        "What is machine learning?",
        "Explain quantum computing in simple terms.",
        "Write a haiku about artificial intelligence.",
    ]
    
    for prompt in test_prompts:
        full_prompt = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{prompt}

### Input:


### Response:"""
        
        inputs = tokenizer(full_prompt, return_tensors="pt").to("cuda")
        
        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=0.7,
                top_p=0.95,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response_part = response.split("### Response:")[-1].strip()
        
        print(f"\n📝 Prompt: {prompt}")
        print(f"✨ Response: {response_part}\n")


def main():
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("Official Unsloth Fine-Tuning Example")
    logger.info("=" * 80)
    
    # Step 1: Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(args)
    
    # Step 2: Setup LoRA
    model = setup_lora(model, args)
    
    # Step 3: Prepare dataset
    dataset = prepare_dataset(args, tokenizer)
    
    # Step 4: Train
    model = train(model, tokenizer, dataset, args)
    
    # Step 5: Test inference (optional)
    if args.test_inference:
        test_inference(model, tokenizer, args)
    
    logger.info("=" * 80)
    logger.info("✅ ALL DONE!")
    logger.info("=" * 80)
    logger.info(f"\n📁 Model saved to: {args.output_dir}/lora_model")
    logger.info("\n📚 Next steps:")
    logger.info("  1. Use the merged model with any inference framework")
    logger.info("  2. Deploy to Ollama, vLLM, or ExecuTorch")
    logger.info("  3. Try phone deployment: https://docs.unsloth.ai/new/deploy-llms-phone-unsloth")
    logger.info("\n🔗 Resources:")
    logger.info("  - Fine-tuning Guide: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide")
    logger.info("  - Hyperparameters: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide")
    logger.info("  - Models: https://docs.unsloth.ai/get-started/all-our-models")


if __name__ == "__main__":
    main()
