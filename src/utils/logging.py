"""Logging and monitoring utilities.

Note: This module provides logging utilities but does not configure the root logger.
Applications using this library should configure logging in their main entry points.

Example application setup:
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
"""

import os
import sys
import logging
import time
from typing import Optional, Dict, Any
from dataclasses import dataclass, field
import json


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """Setup logging configuration for applications.
    
    Note: This function configures the root logger and should only be called
    from application entry points, not from library code.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file to write logs to
        format_string: Optional custom format string
        
    Returns:
        Configured logger
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    handlers = [logging.StreamHandler(sys.stdout)]
    
    if log_file:
        dir_path = os.path.dirname(log_file)
        if dir_path:  # Only create directory if path includes a directory component
            os.makedirs(dir_path, exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format=format_string,
        handlers=handlers,
        force=True  # Override any existing configuration
    )
    
    return logging.getLogger(__name__)


@dataclass
class MetricsLogger:
    """Log and track training metrics."""
    
    metrics: Dict[str, list] = field(default_factory=dict)
    start_time: float = field(default_factory=time.time)
    
    def log(self, metric_name: str, value: Any, step: Optional[int] = None) -> None:
        """Log a metric value.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            step: Optional training step
        """
        if metric_name not in self.metrics:
            self.metrics[metric_name] = []
        
        entry = {"value": value, "timestamp": time.time() - self.start_time}
        if step is not None:
            entry["step"] = step
            
        self.metrics[metric_name].append(entry)
    
    def get_metric(self, metric_name: str) -> list:
        """Get all logged values for a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            List of metric entries
        """
        return self.metrics.get(metric_name, [])
    
    def get_latest(self, metric_name: str) -> Optional[Any]:
        """Get the latest value for a metric.
        
        Args:
            metric_name: Name of the metric
            
        Returns:
            Latest metric value or None
        """
        values = self.get_metric(metric_name)
        return values[-1]["value"] if values else None
    
    def save(self, filepath: str) -> None:
        """Save metrics to JSON file.
        
        Args:
            filepath: Path to save metrics
        """
        dir_path = os.path.dirname(filepath)
        if dir_path:  # Only create directory if path includes a directory component
            os.makedirs(dir_path, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """Load metrics from JSON file.
        
        Args:
            filepath: Path to load metrics from
        """
        with open(filepath, 'r') as f:
            self.metrics = json.load(f)
    
    def summary(self) -> Dict[str, Any]:
        """Get summary statistics for all metrics.
        
        Returns:
            Dictionary of metric summaries
        """
        summary = {}
        for metric_name, values in self.metrics.items():
            numeric_values = [v["value"] for v in values if isinstance(v["value"], (int, float))]
            if numeric_values:
                summary[metric_name] = {
                    "count": len(numeric_values),
                    "min": min(numeric_values),
                    "max": max(numeric_values),
                    "mean": sum(numeric_values) / len(numeric_values),
                    "latest": numeric_values[-1]
                }
        return summary
