"""Base LoRA fine-tuning implementation."""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
)
from typing import Optional
import logging

from unittest.mock import MagicMock

# --- PATCH: Fix Triton/Torch compatibility on Windows ---
try:
    import triton.compiler.compiler
    if not hasattr(triton.compiler.compiler, "AttrsDescriptor"):
        triton.compiler.compiler.AttrsDescriptor = MagicMock()
except ImportError:
    pass

try:
    import triton.backends.compiler
    if not hasattr(triton.backends.compiler, "AttrsDescriptor"):
        triton.backends.compiler.AttrsDescriptor = MagicMock()
except ImportError:
    pass
# --------------------------------------------------------

logger = logging.getLogger(__name__)


class LoRATrainer:
    """LoRA fine-tuning trainer."""
    
    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.05,
        target_modules: Optional[list] = None,
        trust_remote_code: bool = False,
    ):
        """Initialize LoRA trainer.
        
        Args:
            model_name: Hugging Face model identifier
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout rate
            target_modules: List of module names to apply LoRA to
            trust_remote_code: Whether to trust remote code
        """
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules or ["q_proj", "v_proj", "k_proj", "o_proj"]
        self.trust_remote_code = trust_remote_code
        
        self.model = None
        self.tokenizer = None
        self.trainer = None
    
    def load_model(self) -> None:
        """Load base model and tokenizer."""
        logger.info(f"Loading model: {self.model_name}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
        )
        
        # Set pad token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        
        logger.info("Model loaded successfully")
    
    def setup_lora(self) -> None:
        """Configure and apply LoRA to the model."""
        logger.info("Setting up LoRA configuration")
        
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )
        
        # Apply LoRA
        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()
        
        logger.info("LoRA setup complete")
    
    def tokenize_dataset(self, dataset, max_length: int = 512):
        """Tokenize dataset.
        
        Args:
            dataset: Dataset to tokenize
            max_length: Maximum sequence length
            
        Returns:
            Tokenized dataset
        """
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )
        
        logger.info("Tokenizing dataset")
        tokenized = dataset.map(
            tokenize_function,
            batched=True,
            remove_columns=dataset.column_names,
            num_proc=1,  # Disable multiprocessing to avoid Windows "paging file too small" errors
        )
        
        return tokenized
    
    def train(
        self,
        train_dataset,
        output_dir: str = "./outputs/lora",
        num_train_epochs: int = 3,
        per_device_train_batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        max_seq_length: int = 512,
        logging_steps: int = 10,
        save_steps: int = 100,
        **kwargs
    ) -> None:
        """Train the model.
        
        Args:
            train_dataset: Training dataset
            output_dir: Output directory for checkpoints
            num_train_epochs: Number of training epochs
            per_device_train_batch_size: Batch size per device
            gradient_accumulation_steps: Gradient accumulation steps
            learning_rate: Learning rate
            max_seq_length: Maximum sequence length
            logging_steps: Logging frequency
            save_steps: Checkpoint save frequency
            **kwargs: Additional training arguments
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Tokenize dataset
        tokenized_dataset = self.tokenize_dataset(train_dataset, max_seq_length)
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_total_limit=3,
            fp16=torch.cuda.is_available(),
            optim="paged_adamw_8bit" if torch.cuda.is_available() else "adamw_torch",
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            report_to="none",
            **kwargs
        )
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        # Train
        logger.info("Starting training")
        self.trainer.train()
        logger.info("Training complete")
    
    def save_model(self, save_path: str) -> None:
        """Save the trained model.
        
        Args:
            save_path: Path to save the model
        """
        if self.model is None:
            raise ValueError("No model to save")
        
        logger.info(f"Saving model to {save_path}")
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info("Model saved successfully")
    
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **kwargs
    ) -> str:
        """Generate text from prompt.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            **kwargs: Additional generation arguments
            
        Returns:
            Generated text
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("Model not loaded")

        # Generation should run in eval/inference mode. If the model is left in
        # train() after fine-tuning (common), dropout + gradient checkpointing
        # can severely degrade output quality.
        was_training = self.model.training
        previous_use_cache = getattr(getattr(self.model, "config", None), "use_cache", None)

        def _set_use_cache(value: bool) -> None:
            if getattr(self.model, "config", None) is not None and hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = value

        checkpointing_disabled = False
        try:
            self.model.eval()

            # If gradient checkpointing is enabled (e.g. QLoRA), disable it for generation.
            if hasattr(self.model, "is_gradient_checkpointing") and getattr(self.model, "is_gradient_checkpointing"):
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    self.model.gradient_checkpointing_disable()
                    checkpointing_disabled = True

            _set_use_cache(True)

            inputs = self.tokenizer(prompt, return_tensors="pt")

            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    **kwargs,
                )

            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return generated_text
        finally:
            if previous_use_cache is not None:
                _set_use_cache(previous_use_cache)

            if checkpointing_disabled and hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()

            if was_training:
                self.model.train()
