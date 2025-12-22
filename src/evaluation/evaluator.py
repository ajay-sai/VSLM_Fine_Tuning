"""Evaluation and benchmarking utilities."""

import time
import torch
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkMetrics:
    """Benchmark metrics container."""
    
    # Performance metrics
    accuracy: Optional[float] = None
    perplexity: Optional[float] = None
    loss: Optional[float] = None
    
    # Efficiency metrics
    training_time: Optional[float] = None
    inference_time: Optional[float] = None
    throughput: Optional[float] = None  # tokens/sec
    
    # Resource metrics
    peak_memory_mb: Optional[float] = None
    avg_memory_mb: Optional[float] = None
    trainable_params: Optional[int] = None
    total_params: Optional[int] = None
    
    # Additional metrics
    convergence_epoch: Optional[int] = None
    additional_metrics: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        result = {
            "accuracy": self.accuracy,
            "perplexity": self.perplexity,
            "loss": self.loss,
            "training_time": self.training_time,
            "inference_time": self.inference_time,
            "throughput": self.throughput,
            "peak_memory_mb": self.peak_memory_mb,
            "avg_memory_mb": self.avg_memory_mb,
            "trainable_params": self.trainable_params,
            "total_params": self.total_params,
            "convergence_epoch": self.convergence_epoch,
        }
        result.update(self.additional_metrics)
        return result


class ModelEvaluator:
    """Evaluate fine-tuned models."""
    
    def __init__(self, model, tokenizer):
        """Initialize evaluator.
        
        Args:
            model: Model to evaluate
            tokenizer: Tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self.metrics = BenchmarkMetrics()
    
    def evaluate_perplexity(
        self,
        eval_dataset,
        max_length: int = 512,
        batch_size: int = 4
    ) -> float:
        """Calculate perplexity on evaluation dataset.
        
        Args:
            eval_dataset: Evaluation dataset
            max_length: Maximum sequence length
            batch_size: Batch size for evaluation
            
        Returns:
            Perplexity score
        """
        logger.info("Evaluating perplexity")
        
        self.model.eval()
        total_loss = 0
        total_tokens = 0

        try:
            device = next(self.model.parameters()).device
        except StopIteration:
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        with torch.inference_mode():
            for i in range(0, len(eval_dataset), batch_size):
                batch = eval_dataset[i:i+batch_size]
                
                if isinstance(batch, dict):
                    texts = batch.get("text", [])
                else:
                    texts = [item.get("text", "") for item in batch]
                
                encodings = self.tokenizer(
                    texts,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_length,
                    padding=True,
                )

                encodings = {k: v.to(device) for k, v in encodings.items()}
                
                # Create labels and mask padding tokens (-100 is ignored by loss function)
                labels = encodings["input_ids"].clone()
                labels[encodings["attention_mask"] == 0] = -100
                
                outputs = self.model(**encodings, labels=labels)
                
                # Only count non-padding tokens
                non_pad_tokens = encodings["attention_mask"].sum().item()
                total_loss += outputs.loss.item() * non_pad_tokens
                total_tokens += non_pad_tokens
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        
        self.metrics.perplexity = perplexity
        logger.info(f"Perplexity: {perplexity:.2f}")
        
        return perplexity
    
    def evaluate_generation(
        self,
        prompts: List[str],
        max_new_tokens: int = 100,
        temperature: float = 0.7,
    ) -> List[str]:
        """Evaluate generation quality.
        
        Args:
            prompts: List of prompts
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            
        Returns:
            List of generated texts
        """
        logger.info(f"Generating responses for {len(prompts)} prompts")

        was_training = self.model.training
        previous_use_cache = getattr(getattr(self.model, "config", None), "use_cache", None)
        checkpointing_disabled = False

        def _set_use_cache(value: bool) -> None:
            if getattr(self.model, "config", None) is not None and hasattr(self.model.config, "use_cache"):
                self.model.config.use_cache = value

        try:
            self.model.eval()

            # If checkpointing is enabled (typical for QLoRA), disable it for inference.
            if hasattr(self.model, "is_gradient_checkpointing") and getattr(self.model, "is_gradient_checkpointing"):
                if hasattr(self.model, "gradient_checkpointing_disable"):
                    self.model.gradient_checkpointing_disable()
                    checkpointing_disabled = True

            _set_use_cache(True)

            try:
                device = next(self.model.parameters()).device
            except StopIteration:
                device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

            generations = []
            start_time = time.time()

            with torch.inference_mode():
                for prompt in prompts:
                    inputs = self.tokenizer(prompt, return_tensors="pt")
                    inputs = {k: v.to(device) for k, v in inputs.items()}

                    outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=True,
                        pad_token_id=self.tokenizer.pad_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                    )

                    generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
                    generations.append(generated_text)

            inference_time = time.time() - start_time
            self.metrics.inference_time = inference_time

            # Calculate throughput
            total_tokens = sum(len(self.tokenizer.encode(g)) for g in generations)
            self.metrics.throughput = total_tokens / inference_time

            logger.info(f"Inference time: {inference_time:.2f}s")
            logger.info(f"Throughput: {self.metrics.throughput:.2f} tokens/sec")

            return generations
        finally:
            if previous_use_cache is not None:
                _set_use_cache(previous_use_cache)

            if checkpointing_disabled and hasattr(self.model, "gradient_checkpointing_enable"):
                self.model.gradient_checkpointing_enable()

            if was_training:
                self.model.train()
    
    def measure_memory(self) -> Dict[str, float]:
        """Measure GPU memory usage.
        
        Returns:
            Dictionary with memory statistics
        """
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, cannot measure GPU memory")
            return {}
        
        memory_stats = {
            "allocated_mb": torch.cuda.memory_allocated() / 1e6,
            "reserved_mb": torch.cuda.memory_reserved() / 1e6,
            "max_allocated_mb": torch.cuda.max_memory_allocated() / 1e6,
        }
        
        self.metrics.peak_memory_mb = memory_stats["max_allocated_mb"]
        self.metrics.avg_memory_mb = memory_stats["allocated_mb"]
        
        logger.info(f"Memory usage: {memory_stats}")
        
        return memory_stats
    
    def count_parameters(self) -> Dict[str, int]:
        """Count model parameters.
        
        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        param_stats = {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "trainable_percent": (trainable_params / total_params * 100) if total_params > 0 else 0,
        }
        
        self.metrics.total_params = total_params
        self.metrics.trainable_params = trainable_params
        
        logger.info(f"Parameters: {param_stats}")
        
        return param_stats
    
    def get_metrics(self) -> BenchmarkMetrics:
        """Get all collected metrics.
        
        Returns:
            BenchmarkMetrics object
        """
        return self.metrics
