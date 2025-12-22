"""Benchmark runner for comparing fine-tuning methods."""

import json
import time
from typing import Dict, List, Optional, Any
import logging
from pathlib import Path

import torch

from .evaluator import ModelEvaluator, BenchmarkMetrics

logger = logging.getLogger(__name__)


class BenchmarkRunner:
    """Run benchmarks across multiple fine-tuning methods."""
    
    def __init__(self, output_dir: str = "./benchmark_results"):
        """Initialize benchmark runner.
        
        Args:
            output_dir: Directory to save benchmark results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.results = {}
    
    def run_benchmark(
        self,
        method_name: str,
        trainer,
        train_dataset,
        eval_dataset,
        training_config: Dict[str, Any],
        eval_prompts: Optional[List[str]] = None,
    ) -> BenchmarkMetrics:
        """Run benchmark for a single method.
        
        Args:
            method_name: Name of the fine-tuning method
            trainer: Trainer instance
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset
            training_config: Training configuration
            eval_prompts: Optional prompts for generation evaluation
            
        Returns:
            BenchmarkMetrics object
        """
        logger.info(f"Running benchmark for: {method_name}")
        
        metrics = BenchmarkMetrics()
        
        # Training phase
        logger.info("Starting training phase")
        start_time = time.time()

        if torch.cuda.is_available():
            # Make peak memory comparable across methods.
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass
        
        try:
            trainer.load_model()
            trainer.setup_lora()
            
            # Train
            trainer.train(
                train_dataset=train_dataset,
                output_dir=str(self.output_dir / method_name),
                **training_config
            )
            
            training_time = time.time() - start_time
            metrics.training_time = training_time
            
            logger.info(f"Training completed in {training_time:.2f}s")
            
        except Exception as e:
            logger.error(f"Training failed for {method_name}: {e}", exc_info=True)
            return metrics
        
        # Evaluation phase
        logger.info("Starting evaluation phase")
        
        try:
            evaluator = ModelEvaluator(trainer.model, trainer.tokenizer)
            
            # Count parameters
            param_stats = evaluator.count_parameters()
            metrics.trainable_params = param_stats["trainable_params"]
            metrics.total_params = param_stats["total_params"]
            
            # Measure memory
            memory_stats = evaluator.measure_memory()
            if memory_stats:
                metrics.peak_memory_mb = memory_stats.get("max_allocated_mb")
                metrics.avg_memory_mb = memory_stats.get("allocated_mb")
            
            # Evaluate perplexity
            if eval_dataset:
                perplexity = evaluator.evaluate_perplexity(eval_dataset)
                metrics.perplexity = perplexity
            
            # Evaluate generation
            if eval_prompts:
                generations = evaluator.evaluate_generation(eval_prompts)
                metrics.additional_metrics["sample_generations"] = generations[:3]  # Save first 3
            
            # Get inference metrics
            if evaluator.metrics.inference_time:
                metrics.inference_time = evaluator.metrics.inference_time
                metrics.throughput = evaluator.metrics.throughput
            
        except Exception as e:
            logger.error(f"Evaluation failed for {method_name}: {e}", exc_info=True)
        
        # Save results
        self.results[method_name] = metrics
        self._save_results(method_name, metrics)
        
        logger.info(f"Benchmark completed for {method_name}")
        return metrics
    
    def _save_results(self, method_name: str, metrics: BenchmarkMetrics) -> None:
        """Save benchmark results to file.
        
        Args:
            method_name: Name of the method
            metrics: Benchmark metrics
        """
        results_file = self.output_dir / f"{method_name}_results.json"
        
        with open(results_file, 'w') as f:
            json.dump(metrics.to_dict(), f, indent=2)
        
        logger.info(f"Results saved to {results_file}")
    
    def compare_methods(self) -> Dict[str, Any]:
        """Compare results across all benchmarked methods.
        
        Returns:
            Comparison dictionary
        """
        if not self.results:
            logger.warning("No benchmark results to compare")
            return {}
        
        comparison = {
            "methods": list(self.results.keys()),
            "metrics": {}
        }
        
        # Collect each metric across methods
        metric_names = [
            "training_time", "inference_time", "throughput",
            "perplexity", "peak_memory_mb", "trainable_params"
        ]
        
        for metric_name in metric_names:
            comparison["metrics"][metric_name] = {}
            
            for method_name, metrics in self.results.items():
                value = getattr(metrics, metric_name, None)
                if value is not None:
                    comparison["metrics"][metric_name][method_name] = value
        
        # Save comparison
        comparison_file = self.output_dir / "comparison.json"
        with open(comparison_file, 'w') as f:
            json.dump(comparison, f, indent=2)
        
        logger.info(f"Comparison saved to {comparison_file}")
        
        return comparison
    
    def generate_report(self) -> str:
        """Generate a human-readable benchmark report.
        
        Returns:
            Formatted report string
        """
        if not self.results:
            return "No benchmark results available"
        
        report = ["# Fine-Tuning Methods Benchmark Report\n"]
        
        for method_name, metrics in self.results.items():
            report.append(f"\n## {method_name}\n")
            
            if metrics.training_time:
                report.append(f"- Training Time: {metrics.training_time:.2f}s")
            
            if metrics.trainable_params and metrics.total_params:
                percent = (metrics.trainable_params / metrics.total_params * 100)
                report.append(f"- Trainable Parameters: {metrics.trainable_params:,} ({percent:.2f}%)")
            
            if metrics.perplexity:
                report.append(f"- Perplexity: {metrics.perplexity:.2f}")
            
            if metrics.peak_memory_mb:
                report.append(f"- Peak Memory: {metrics.peak_memory_mb:.2f} MB")
            
            if metrics.throughput:
                report.append(f"- Throughput: {metrics.throughput:.2f} tokens/sec")
        
        report_text = "\n".join(report)
        
        # Save report
        report_file = self.output_dir / "report.md"
        with open(report_file, 'w') as f:
            f.write(report_text)
        
        logger.info(f"Report saved to {report_file}")
        
        return report_text
