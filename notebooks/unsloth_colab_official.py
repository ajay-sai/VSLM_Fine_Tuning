"""
# 🚀 Unsloth Fine-Tuning on Google Colab (Official Pattern)

This notebook demonstrates fine-tuning using OFFICIAL Unsloth patterns from docs.unsloth.ai
Following: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
"""

# Cell 1: Install Dependencies
# ============================================================================

print("Installing Unsloth and dependencies...")
import os
import torch

# Check Python version
import sys
print(f"Python: {sys.version}")

# Install unsloth (includes all necessary patches internally)
import subprocess
result = subprocess.run(
    ["pip", "install", "-q", "--upgrade", "unsloth[colab-new]", "unsloth_zoo"],
    capture_output=True,
    text=True
)
if result.returncode == 0:
    print("✅ Unsloth installed successfully")
else:
    print(f"⚠️ Installation message: {result.stderr}")

# Install TRL for training
subprocess.run(["pip", "install", "-q", "trl", "datasets"], capture_output=True)
print("✅ All dependencies installed")


# Cell 2: Verify GPU
# ============================================================================

if torch.cuda.is_available():
    print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("⚠️ No GPU detected! Go to Runtime → Change runtime type → GPU")


# Cell 3: Load Model (Official Pattern)
# ============================================================================

from unsloth import FastLanguageModel
import torch

# Step 1: Choose your model and settings
# For Colab T4 (15GB VRAM), we recommend:
model_config = {
    "model_name": "unsloth/TinyLlama-1.1B-Chat",  # Small model for testing
    "max_seq_length": 2048,                        # Context length
    "load_in_4bit": True,                          # 4-bit quantization (QLoRA)
    # Other options:
    # "load_in_16bit": True,  # 16-bit LoRA (uses more VRAM)
    # "full_finetuning": True, # Full fine-tuning (uses most VRAM)
}

print(f"Loading model: {model_config['model_name']}...")

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_config["model_name"],
    max_seq_length=model_config["max_seq_length"],
    dtype=torch.float16,  # Use float16 for Ampere GPUs
    load_in_4bit=model_config["load_in_4bit"],
)

print("✅ Model loaded successfully")
print(f"Model type: {type(model)}")
print(f"Tokenizer type: {type(tokenizer)}")


# Cell 4: Prepare Dataset
# ============================================================================

from datasets import load_dataset

print("Loading dataset...")

# Load a small instruction-following dataset
dataset = load_dataset("tatsu-lab/alpaca", split="train").select(range(100))

print(f"✅ Dataset loaded: {len(dataset)} samples")
print(f"Sample keys: {dataset.column_names}")


# Cell 5: Format Dataset for Instruction Following
# ============================================================================

# Format dataset according to chat template
def formatting_func(examples):
    """Format examples into conversation format for instruction fine-tuning"""
    output_texts = []
    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        input_text = examples["input"][i]
        output = examples["output"][i]
        
        # Create instruction-following format
        text = f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{instruction}

### Input:
{input_text}

### Response:
{output}"""
        
        output_texts.append(text)
    
    return {"text": output_texts}

# Apply formatting
dataset = dataset.map(formatting_func, batched=True, remove_columns=dataset.column_names)

print(f"✅ Dataset formatted")
print(f"Sample:\n{dataset[0]['text'][:300]}...")


# Cell 6: Setup LoRA
# ============================================================================

from unsloth import get_peft_model

print("Setting up LoRA...")

model = get_peft_model(
    model,
    r=16,                                    # LoRA rank
    lora_alpha=16,                          # LoRA alpha (scaling factor)
    target_modules=["q_proj", "v_proj"],   # Attention layers to fine-tune
    lora_dropout=0.05,                      # Dropout for regularization
    bias="none",                            # No bias terms
    use_gradient_checkpointing="unsloth",  # Memory efficient gradient checkpointing
    use_rslora=False,                       # Rank-stabilized LoRA
)

print("✅ LoRA configured")
print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")


# Cell 7: Training Configuration
# ============================================================================

from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir="./outputs/unsloth_official",
    
    # Training settings
    num_train_epochs=1,                      # Number of epochs
    per_device_train_batch_size=4,          # Batch size per GPU
    gradient_accumulation_steps=4,          # Effective batch size = 4*4 = 16
    learning_rate=2e-4,                     # Learning rate
    weight_decay=0.01,                      # L2 regularization
    warmup_steps=10,                        # Warmup steps
    
    # Logging and evaluation
    logging_steps=10,                       # Log every N steps
    save_steps=100,                         # Save checkpoint every N steps
    save_total_limit=2,                     # Keep only 2 checkpoints
    
    # Mixed precision training
    bf16=True if torch.cuda.is_available() else False,  # Use bfloat16 on Ampere GPUs
    
    # Performance
    optim="paged_adamw_8bit",               # Memory-efficient optimizer
    max_grad_norm=1.0,                      # Gradient clipping
)

print("✅ Training arguments configured")


# Cell 8: Train the Model
# ============================================================================

from transformers import Trainer, DataCollatorForSeq2Seq

print("Starting training...")

trainer = Trainer(
    model=model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForSeq2Seq(
        tokenizer,
        pad_to_multiple_of=8,
    ),
)

# Train!
trainer.train()

print("✅ Training complete!")


# Cell 9: Save the Model
# ============================================================================

print("Saving model...")

# Save as LoRA adapter (small file ~100MB)
model.save_pretrained("./outputs/unsloth_official/lora_model")
tokenizer.save_pretrained("./outputs/unsloth_official/lora_model")

print("✅ Model saved to ./outputs/unsloth_official/lora_model")


# Cell 10: Inference - Setup
# ============================================================================

print("Preparing for inference...")

# Switch to inference mode (2x faster with Unsloth)
FastLanguageModel.for_inference(model)

print("✅ Model ready for inference")


# Cell 11: Inference - Test the Model
# ============================================================================

# Example prompts to test
test_prompts = [
    """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
What is machine learning?

### Input:


### Response:""",
    
    """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Explain quantum computing

### Input:


### Response:""",
]

print("Testing fine-tuned model...\n")

for i, prompt in enumerate(test_prompts, 1):
    print(f"Test {i}:")
    print(f"Prompt: {prompt.split('###')[1].split(':')[1].strip()}\n")
    
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to("cuda") for k, v in inputs.items()}
    
    # Generate
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            top_p=0.95,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode and display
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    response_part = response.split("### Response:")[-1].strip()
    print(f"Response: {response_part}\n")
    print("-" * 80 + "\n")

print("✅ Inference testing complete!")


# Cell 12: Advanced - Load and Continue Training
# ============================================================================

print("Loading saved model for continued training/inference...")

# Load the saved LoRA model
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/TinyLlama-1.1B-Chat",
    max_seq_length=2048,
    dtype=torch.float16,
    load_in_4bit=True,
)

# Re-apply LoRA
from unsloth import get_peft_model
model = get_peft_model(model, r=16, lora_alpha=16, target_modules=["q_proj", "v_proj"])

# Load weights
from peft import PeftModel
model = PeftModel.from_pretrained(model, "./outputs/unsloth_official/lora_model")

print("✅ Model loaded successfully")


# Cell 13: Export for Deployment
# ============================================================================

# Option 1: Merge LoRA with base model
print("Merging LoRA adapter with base model...")

merged_model, merged_tokenizer = model.merge_and_unload()
merged_model.save_pretrained("./outputs/unsloth_official/merged_model")
merged_tokenizer.save_pretrained("./outputs/unsloth_official/merged_model")

print("✅ Merged model saved to ./outputs/unsloth_official/merged_model")

# Now you can use this merged model with any inference framework:
# - Ollama
# - llama.cpp
# - vLLM
# - HuggingFace Transformers


# Cell 14: Resources and Next Steps
# ============================================================================

print("""
✅ FINE-TUNING COMPLETE!

📚 Key Resources:
- Official Guide: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide
- Model Choices: https://docs.unsloth.ai/get-started/what-model-should-i-use
- Hyperparameters: https://docs.unsloth.ai/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide
- Phone Deployment: https://docs.unsloth.ai/new/deploy-llms-phone-unsloth

🎯 Next Steps:
1. Try different models (larger ones on enterprise GPUs)
2. Customize your dataset for your use case
3. Tune hyperparameters for better results
4. Deploy using Ollama, vLLM, or ExecuTorch

❓ Need Help?
- Discord: https://discord.gg/unsloth
- GitHub: https://github.com/unslothai/unsloth
- Docs: https://docs.unsloth.ai/
""")
