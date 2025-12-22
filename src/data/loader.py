"""Dataset loading and preprocessing utilities."""

import os
from typing import Optional, Union
from datasets import load_dataset, Dataset, DatasetDict
import logging

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and preprocess datasets for fine-tuning."""
    
    SUPPORTED_DATASETS = {
        "alpaca": "tatsu-lab/alpaca",
        "dolly": "databricks/databricks-dolly-15k",
        "openassistant": "OpenAssistant/oasst1",
        "wmt14": "wmt14",
    }
    
    def __init__(self, cache_dir: Optional[str] = None):
        """Initialize dataset loader.
        
        Args:
            cache_dir: Optional cache directory for datasets
        """
        self.cache_dir = cache_dir or os.getenv("HF_HOME", "~/.cache/huggingface")
    
    def load(
        self,
        dataset_name: str,
        split: str = "train",
        num_samples: Optional[int] = None,
        **kwargs
    ) -> Union[Dataset, DatasetDict]:
        """Load a dataset.
        
        Args:
            dataset_name: Name of the dataset (can be HF dataset ID or key from SUPPORTED_DATASETS)
            split: Dataset split to load
            num_samples: Optional limit on number of samples
            **kwargs: Additional arguments for load_dataset
            
        Returns:
            Loaded dataset
        """
        # Check if it's a known dataset key
        if dataset_name in self.SUPPORTED_DATASETS:
            dataset_id = self.SUPPORTED_DATASETS[dataset_name]
        else:
            dataset_id = dataset_name
            
        logger.info(f"Loading dataset: {dataset_id}, split: {split}")
        
        try:
            dataset = load_dataset(
                dataset_id,
                split=split,
                cache_dir=self.cache_dir,
                **kwargs
            )
            
            if num_samples is not None:
                if num_samples <= 0:
                    raise ValueError("num_samples must be a positive integer")
                if hasattr(dataset, "select"):
                    logger.info(f"Selecting {num_samples} samples")
                    dataset = dataset.select(range(min(num_samples, len(dataset))))
                else:
                    logger.warning(
                        f"Dataset does not have 'select' method. "
                        f"Unable to limit to {num_samples} samples. "
                        f"Using full dataset."
                    )
                
            return dataset
            
        except Exception as e:
            logger.error(f"Error loading dataset {dataset_id}: {e}")
            raise
    
    def prepare_instruction_dataset(
        self,
        dataset: Dataset,
        instruction_field: str = "instruction",
        input_field: Optional[str] = "input",
        output_field: str = "output",
        prompt_template: Optional[str] = None
    ) -> Dataset:
        """Prepare instruction-following dataset.
        
        Args:
            dataset: Input dataset
            instruction_field: Name of instruction field
            input_field: Name of input context field (optional)
            output_field: Name of output/response field
            prompt_template: Optional custom prompt template
            
        Returns:
            Processed dataset with 'text' field
        """
        if prompt_template is None:
            prompt_template = "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}"
        
        def format_instruction(example):
            instruction = example.get(instruction_field, "")
            input_text = example.get(input_field, "") if input_field else ""
            output = example.get(output_field, "")
            
            # Format based on whether input exists
            if input_text:
                text = prompt_template.format(
                    instruction=instruction,
                    input=input_text,
                    output=output
                )
            else:
                # Simpler template without input
                text = f"### Instruction:\n{instruction}\n\n### Response:\n{output}"
            
            return {"text": text}
        
        logger.info("Formatting instruction dataset")
        return dataset.map(format_instruction, remove_columns=dataset.column_names)


def create_prompt_template(style: str = "alpaca") -> str:
    """Create a prompt template based on style.
    
    Args:
        style: Template style (alpaca, vicuna, chatml, etc.)
        
    Returns:
        Prompt template string
    """
    templates = {
        "alpaca": "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n{output}",
        "vicuna": "USER: {instruction}\n{input}\nASSISTANT: {output}",
        "chatml": "<|im_start|>user\n{instruction}\n{input}<|im_end|>\n<|im_start|>assistant\n{output}<|im_end|>",
    }
    
    return templates.get(style, templates["alpaca"])
