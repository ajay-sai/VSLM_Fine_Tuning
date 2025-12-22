"""Tests for evaluation utilities."""

import pytest
from src.evaluation.evaluator import BenchmarkMetrics


def test_benchmark_metrics_initialization():
    """Test BenchmarkMetrics initialization."""
    metrics = BenchmarkMetrics()
    assert metrics.accuracy is None
    assert metrics.perplexity is None
    assert metrics.training_time is None
    assert isinstance(metrics.additional_metrics, dict)


def test_benchmark_metrics_to_dict():
    """Test BenchmarkMetrics to_dict conversion."""
    metrics = BenchmarkMetrics(
        accuracy=0.95,
        perplexity=10.5,
        training_time=120.0,
        trainable_params=1000000,
    )
    
    metrics_dict = metrics.to_dict()
    
    assert metrics_dict["accuracy"] == 0.95
    assert metrics_dict["perplexity"] == 10.5
    assert metrics_dict["training_time"] == 120.0
    assert metrics_dict["trainable_params"] == 1000000


def test_benchmark_metrics_with_additional():
    """Test BenchmarkMetrics with additional metrics."""
    metrics = BenchmarkMetrics()
    metrics.additional_metrics["custom_metric"] = 42
    metrics.additional_metrics["another_metric"] = "test"
    
    metrics_dict = metrics.to_dict()
    
    assert "custom_metric" in metrics_dict
    assert metrics_dict["custom_metric"] == 42
    assert metrics_dict["another_metric"] == "test"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
