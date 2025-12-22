"""Tests for Unsloth trainer."""

import pytest
import tempfile
import os
from unittest.mock import Mock, patch, MagicMock
import sys

# Mock unsloth and trl modules for testing when not installed
sys.modules['unsloth'] = MagicMock()
sys.modules['trl'] = MagicMock()


class TestUnslothTrainer:
    """Test suite for UnslothTrainer."""
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_initialization(self, mock_fast_model):
        """Test UnslothTrainer initialization."""
        from src.methods.unsloth import UnslothTrainer
        
        trainer = UnslothTrainer(
            model_name="unsloth/tinyllama-bnb-4bit",
            lora_r=8,
            lora_alpha=16,
            max_seq_length=1024,
        )
        
        assert trainer.model_name == "unsloth/tinyllama-bnb-4bit"
        assert trainer.lora_r == 8
        assert trainer.lora_alpha == 16
        assert trainer.max_seq_length == 1024
        assert trainer.model is None
        assert trainer.tokenizer is None
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_initialization_defaults(self, mock_fast_model):
        """Test UnslothTrainer with default parameters."""
        from src.methods.unsloth import UnslothTrainer
        
        trainer = UnslothTrainer()
        
        assert trainer.model_name == "unsloth/tinyllama-bnb-4bit"
        assert trainer.lora_r == 16
        assert trainer.lora_alpha == 16
        assert trainer.lora_dropout == 0
        assert trainer.max_seq_length == 2048
        assert trainer.load_in_4bit is True
        assert trainer.use_gradient_checkpointing == "unsloth"
    
    def test_unsloth_not_installed(self):
        """Test error when Unsloth is not installed."""
        with patch.dict('sys.modules', {'unsloth': None}):
            with pytest.raises(ImportError, match="Unsloth is not installed"):
                from src.methods.unsloth import UnslothTrainer
                # Force re-import to trigger the check
                import importlib
                unsloth_module = importlib.import_module("src.methods.unsloth")
                importlib.reload(unsloth_module)
                UnslothTrainer()
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_load_model(self, mock_fast_model):
        """Test model loading."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer(model_name="test-model")
        trainer.load_model()
        
        assert trainer.model is not None
        assert trainer.tokenizer is not None
        mock_fast_model.from_pretrained.assert_called_once()
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_setup_lora(self, mock_fast_model):
        """Test LoRA setup."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_peft_model = Mock()
        mock_peft_model.parameters.return_value = [
            Mock(numel=lambda: 100, requires_grad=True),
            Mock(numel=lambda: 100, requires_grad=False),
        ]
        
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        mock_fast_model.get_peft_model.return_value = mock_peft_model
        
        trainer = UnslothTrainer()
        trainer.load_model()
        trainer.setup_lora()
        
        mock_fast_model.get_peft_model.assert_called_once()
        assert trainer.model is not None
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_setup_lora_without_model(self, mock_fast_model):
        """Test LoRA setup fails without model."""
        from src.methods.unsloth import UnslothTrainer
        
        trainer = UnslothTrainer()
        
        with pytest.raises(ValueError, match="Model not loaded"):
            trainer.setup_lora()
    
    @patch('src.methods.unsloth.SFTTrainer')
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_train(self, mock_fast_model, mock_sft_trainer):
        """Test training."""
        from src.methods.unsloth import UnslothTrainer
        from datasets import Dataset
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_trainer_instance = Mock()
        
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        mock_sft_trainer.return_value = mock_trainer_instance
        
        # Create trainer
        trainer = UnslothTrainer()
        trainer.load_model()
        
        # Create dummy dataset
        dataset = Dataset.from_dict({"text": ["test1", "test2"]})
        
        # Train
        trainer.train(dataset, num_train_epochs=1)
        
        # Verify trainer was created and train was called
        mock_sft_trainer.assert_called_once()
        mock_trainer_instance.train.assert_called_once()
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_train_without_model(self, mock_fast_model):
        """Test training fails without model."""
        from src.methods.unsloth import UnslothTrainer
        from datasets import Dataset
        
        trainer = UnslothTrainer()
        dataset = Dataset.from_dict({"text": ["test"]})
        
        with pytest.raises(ValueError, match="Model not loaded"):
            trainer.train(dataset)
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_save_model_lora(self, mock_fast_model):
        """Test saving LoRA adapters."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "model")
            trainer.save_model(save_path, save_method="lora")
            
            mock_model.save_pretrained.assert_called_once_with(save_path)
            mock_tokenizer.save_pretrained.assert_called_once_with(save_path)
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_save_model_merged_16bit(self, mock_fast_model):
        """Test saving merged model in 16-bit."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "model")
            trainer.save_model(save_path, save_method="merged_16bit")
            
            mock_model.save_pretrained_merged.assert_called_once_with(
                save_path, mock_tokenizer, save_method="merged_16bit"
            )
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_save_model_invalid_method(self, mock_fast_model):
        """Test saving with invalid method."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Invalid save_method"):
                trainer.save_model(tmpdir, save_method="invalid")
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_export_for_mobile_gguf(self, mock_fast_model):
        """Test exporting model to GGUF format."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "mobile")
            trainer.export_for_mobile(
                save_path=save_path,
                export_format="gguf",
                quantization="q4_k_m"
            )
            
            mock_model.save_pretrained_gguf.assert_called_once_with(
                save_path, mock_tokenizer, quantization_method="q4_k_m"
            )
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_export_for_mobile_invalid_format(self, mock_fast_model):
        """Test exporting with invalid format."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Currently only 'gguf' is supported"):
                trainer.export_for_mobile(tmpdir, export_format="invalid")
    
    @patch('src.methods.unsloth.FastLanguageModel')
    @patch('src.methods.unsloth.torch')
    def test_generate(self, mock_torch, mock_fast_model):
        """Test text generation."""
        from src.methods.unsloth import UnslothTrainer
        
        # Setup mocks
        mock_model = Mock()
        mock_tokenizer = Mock()
        mock_tokenizer.return_value = {"input_ids": Mock(to=Mock(return_value=Mock()))}
        mock_tokenizer.decode.return_value = "Generated text"
        mock_tokenizer.pad_token_id = 0
        mock_tokenizer.eos_token_id = 1
        
        mock_model.generate.return_value = [Mock()]
        mock_model.parameters.return_value = [Mock(device="cpu")]
        
        mock_fast_model.from_pretrained.return_value = (mock_model, mock_tokenizer)
        mock_torch.cuda.is_available.return_value = False
        mock_torch.device.return_value = "cpu"
        
        trainer = UnslothTrainer()
        trainer.load_model()
        
        result = trainer.generate("Test prompt")
        
        assert result == "Generated text"
        mock_fast_model.for_inference.assert_called_once_with(mock_model)
        mock_model.generate.assert_called_once()
    
    @patch('src.methods.unsloth.FastLanguageModel')
    def test_generate_without_model(self, mock_fast_model):
        """Test generation fails without model."""
        from src.methods.unsloth import UnslothTrainer
        
        trainer = UnslothTrainer()
        
        with pytest.raises(ValueError, match="Model not loaded"):
            trainer.generate("Test prompt")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
