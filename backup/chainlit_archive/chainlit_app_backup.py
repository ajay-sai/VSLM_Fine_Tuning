"""Chainlit Interactive Frontend for VSML Fine-Tuning.

This application provides an interactive UI for:
- Selecting and editing training configurations
- Visualizing the fine-tuning process
- Monitoring real-time metrics and logs
- Viewing training results
"""

import chainlit as cl
import yaml
import os
import logging
import sys

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    # Optional dependency: truststore may not be installed
    # Continuing with default SSL configuration
    pass

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.methods.lora import LoRATrainer
from src.data.loader import DatasetLoader
from src.utils.config import load_config
from src.utils.logging import setup_logging

# Setup logging
logger = logging.getLogger(__name__)
setup_logging(log_level="INFO")

# Available configurations
AVAILABLE_CONFIGS = {
    "LoRA": "configs/lora_config.yaml",
    "QLoRA": "configs/qlora_config.yaml",
    # "DPO": "configs/dpo_config.yaml",  # DPO trainer not yet implemented in UI
    "CPU (Small Model)": "configs/cpu_config.yaml",
}

# Educational tooltips for configuration options
TOOLTIPS = {
    "name": "The Hugging Face model identifier to fine-tune. Smaller models like TinyLlama or SmolLM2 work well for learning.",
    "r": "LoRA rank - controls the dimension of low-rank matrices. Higher values = more parameters but better adaptation. Typical: 4-16.",
    "lora_alpha": "LoRA scaling factor. Usually set to 2x the rank. Controls the magnitude of LoRA updates.",
    "lora_dropout": "Dropout rate for LoRA layers. Helps prevent overfitting. Typical: 0.05-0.1.",
    "target_modules": "Model layers to apply LoRA to. Common choices: q_proj, v_proj, k_proj, o_proj (attention layers).",
    "max_samples": "Limit training data size. Use small values (50-100) for quick experiments.",
    "num_train_epochs": "Number of complete passes through the training data. More epochs = longer training.",
    "learning_rate": "Step size for optimizer. Too high = unstable, too low = slow convergence. Typical: 1e-4 to 5e-4.",
    "per_device_train_batch_size": "Number of samples processed together per GPU. Higher = faster but more memory.",
    "gradient_accumulation_steps": "Simulate larger batches by accumulating gradients. Effective batch = batch_size × this value.",
}


@cl.on_chat_start
async def start():
    """Initialize the chat session."""
    await cl.Message(
        content="""# 🎓 Welcome to VSML Fine-Tuning Interactive UI!

This interface helps you learn and experiment with LLM fine-tuning methods like LoRA and QLoRA.

**What you can do:**
1. 📝 Select and customize training configurations
2. 🚀 Start training with real-time progress tracking
3. 📊 Monitor loss, perplexity, and other metrics
4. 🔍 View training logs and results
5. 🧪 Test your fine-tuned model

**Getting Started:**
- Type "start" to begin configuration
- Type "help" for available commands
- Type "info" to learn about fine-tuning methods

Let's get started! 🚀
"""
    ).send()
    
    # Store session state
    cl.user_session.set("stage", "initial")
    cl.user_session.set("config", None)
    cl.user_session.set("trainer", None)


@cl.on_message
async def main(message: cl.Message):
    """Handle user messages."""
    content = message.content.lower().strip()
    stage = cl.user_session.get("stage", "initial")
    
    # Command routing
    if content == "help":
        await show_help()
    elif content == "info":
        await show_info()
    elif content == "start" or content == "config" or content == "configure":
        await configure_training()
    elif content == "train" and stage == "configured":
        await start_training()
    elif content == "status" and stage == "training":
        await show_training_status()
    elif content.startswith("select:"):
        await handle_config_selection(content)
    elif content.startswith("edit:"):
        await handle_config_edit(content)
    elif content == "show config":
        await show_current_config()
    else:
        await cl.Message(
            content=f"I didn't understand that command. Type 'help' for available commands."
        ).send()


async def show_help():
    """Display help information."""
    help_text = """# 📖 Available Commands

**Configuration:**
- `start` or `configure` - Begin configuration setup
- `select: <config_name>` - Select a preset config (LoRA, QLoRA, DPO, CPU)
- `show config` - Display current configuration
- `edit: <parameter> = <value>` - Edit a config parameter

**Training:**
- `train` - Start training with current config
- `status` - Check training progress

**Information:**
- `help` - Show this help message
- `info` - Learn about fine-tuning methods

**Examples:**
```
start
select: LoRA
edit: lora_r = 16
edit: max_samples = 100
train
```
"""
    await cl.Message(content=help_text).send()


async def show_info():
    """Show information about fine-tuning methods."""
    info_text = """# 🎓 Understanding Fine-Tuning Methods

## LoRA (Low-Rank Adaptation)
- **What**: Adds small trainable matrices to model layers
- **Advantages**: Memory efficient, trains only 0.1-1% of parameters
- **Use Case**: When you have limited GPU memory but want good results
- **Learn More**: [LoRA Paper](https://arxiv.org/abs/2106.09685)

## QLoRA (Quantized LoRA)
- **What**: LoRA + 4-bit quantization of base model
- **Advantages**: Even more memory efficient, can fine-tune 7B+ models on consumer GPUs
- **Use Case**: When you want to fine-tune larger models with limited hardware
- **Learn More**: [QLoRA Paper](https://arxiv.org/abs/2305.14314)

## DPO (Direct Preference Optimization)
- **What**: Trains models using preference data (A vs B comparisons)
- **Advantages**: Simpler than RLHF, effective for alignment
- **Use Case**: When you have preference data for model alignment
- **Learn More**: [DPO Paper](https://arxiv.org/abs/2305.18290)

## Key Concepts

### Rank (r)
The dimension of LoRA matrices. Higher rank = more expressiveness but more memory.
- Low (4-8): Fast experiments, limited adaptation
- Medium (16-32): Balanced performance
- High (64+): Maximum adaptation, more resources

### Learning Rate
How quickly the model updates. Critical for convergence.
- Too low: Slow training, may not converge
- Too high: Unstable, may diverge
- Sweet spot: Usually 1e-4 to 5e-4 for LoRA

### Batch Size
Number of samples processed together.
- Larger: Faster training, more stable gradients, more memory
- Smaller: Less memory, noisier gradients
- Use gradient accumulation to simulate larger batches

Ready to start? Type `start` to configure your first training run!
"""
    await cl.Message(content=info_text).send()


async def configure_training():
    """Start the configuration process."""
    config_options = "\n".join([f"- {name}" for name in AVAILABLE_CONFIGS.keys()])
    
    msg = f"""# 📝 Configuration Setup

**Step 1: Select a Configuration Preset**

Available presets:
{config_options}

Type `select: <config_name>` to choose one. For example:
```
select: LoRA
```

Or type `select: CPU` for a quick CPU-friendly experiment with a tiny model!
"""
    await cl.Message(content=msg).send()
    cl.user_session.set("stage", "selecting_config")


async def handle_config_selection(content: str):
    """Handle configuration selection."""
    # Parse selection
    parts = content.split(":", 1)
    if len(parts) != 2:
        await cl.Message(content="Invalid format. Use: `select: <config_name>`").send()
        return
    
    config_name = parts[1].strip()
    
    # Find matching config
    config_path = None
    for name, path in AVAILABLE_CONFIGS.items():
        if config_name.lower() in name.lower():
            config_path = path
            config_name = name
            break
    
    if not config_path:
        await cl.Message(
            content=f"Configuration '{config_name}' not found. Available: {', '.join(AVAILABLE_CONFIGS.keys())}"
        ).send()
        return
    
    # Load configuration
    try:
        # Validate config path to prevent directory traversal
        config_path_resolved = os.path.abspath(os.path.join(os.path.dirname(__file__), config_path))
        expected_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "configs"))
        
        if not config_path_resolved.startswith(expected_dir):
            raise ValueError(f"Invalid config path: {config_path}")
        
        full_path = config_path_resolved
        config = load_config(full_path)
        cl.user_session.set("config", config)
        cl.user_session.set("config_name", config_name)
        cl.user_session.set("config_path", config_path)
        cl.user_session.set("stage", "configured")
        
        # Format and display config
        config_yaml = yaml.dump(config, default_flow_style=False)
        
        await cl.Message(
            content=f"""# ✅ Configuration Loaded: {config_name}

```yaml
{config_yaml}
```

**Next Steps:**
- Review the configuration above
- Type `edit: <parameter> = <value>` to modify any setting
- Type `train` when ready to start training
- Type `help` for more options

**Quick edits you might want:**
```
edit: max_samples = 50
edit: num_train_epochs = 1
edit: lora_r = 16
```

💡 **Tip:** Start with small `max_samples` (50-100) for quick experiments!
"""
        ).send()
        
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        await cl.Message(content=f"Error loading configuration: {str(e)}").send()


async def handle_config_edit(content: str):
    """Handle configuration edits."""
    config = cl.user_session.get("config")
    if not config:
        await cl.Message(content="No configuration loaded. Type `start` first.").send()
        return
    
    # Parse edit command: edit: parameter = value
    try:
        parts = content.split(":", 1)[1].strip()
        param_parts = parts.split("=", 1)
        if len(param_parts) != 2:
            raise ValueError("Invalid format")
        
        param_path = param_parts[0].strip()
        value_str = param_parts[1].strip()
        
        # Convert value to appropriate type safely
        # Only allow basic types for security
        try:
            # Try to evaluate as Python literal (int, float, str, list, dict, bool, None)
            import ast
            value = ast.literal_eval(value_str)
            # Validate that it's a safe type
            if not isinstance(value, (int, float, str, list, dict, bool, type(None))):
                raise ValueError(f"Unsupported type: {type(value)}")
        except (ValueError, SyntaxError):
            # Keep as string if evaluation fails or type is unsupported
            value = value_str
        
        # Navigate nested config and update
        path_parts = param_path.split(".")
        current = config
        for part in path_parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        
        current[path_parts[-1]] = value
        
        cl.user_session.set("config", config)
        
        # Show tooltip if available
        tooltip = TOOLTIPS.get(path_parts[-1], "")
        tooltip_msg = f"\n\n💡 **About {path_parts[-1]}:** {tooltip}" if tooltip else ""
        
        await cl.Message(
            content=f"""✅ Updated: `{param_path} = {value}`{tooltip_msg}

Type `show config` to see the full configuration.
Type `train` when ready to start training.
"""
        ).send()
        
    except Exception as e:
        logger.error(f"Error editing config: {e}")
        await cl.Message(
            content=f"""Error parsing edit command. Use format:
```
edit: parameter = value
```

Examples:
```
edit: lora.r = 16
edit: dataset.max_samples = 100
edit: training.num_train_epochs = 2
```
"""
        ).send()


async def show_current_config():
    """Display the current configuration."""
    config = cl.user_session.get("config")
    if not config:
        await cl.Message(content="No configuration loaded. Type `start` first.").send()
        return
    
    config_name = cl.user_session.get("config_name", "Custom")
    config_yaml = yaml.dump(config, default_flow_style=False)
    
    await cl.Message(
        content=f"""# Current Configuration: {config_name}

```yaml
{config_yaml}
```

Type `edit: <parameter> = <value>` to modify.
Type `train` to start training.
"""
    ).send()


async def start_training():
    """Start the training process."""
    config = cl.user_session.get("config")
    if not config:
        await cl.Message(content="No configuration loaded. Type `start` first.").send()
        return
    
    await cl.Message(
        content="""# 🚀 Starting Training

**Training Stages:**
1. 📁 Loading Dataset
2. 🤖 Loading Model
3. ⚙️ Setting up LoRA/QLoRA
4. 🏋️ Training
5. 💾 Saving Model

Please wait while we prepare everything...
"""
    ).send()
    
    cl.user_session.set("stage", "training")
    
    try:
        # Stage 1: Load Dataset
        await cl.Message(content="## 📁 Stage 1: Loading Dataset").send()
        
        loader = DatasetLoader()
        dataset_config = config.get("dataset", {})
        dataset = loader.load(
            dataset_config.get("name", "tatsu-lab/alpaca"),
            split=dataset_config.get("split", "train"),
            num_samples=dataset_config.get("max_samples")
        )
        dataset = loader.prepare_instruction_dataset(dataset)
        
        await cl.Message(
            content=f"✅ Dataset loaded: {len(dataset)} samples"
        ).send()
        
        # Stage 2: Initialize Trainer
        await cl.Message(content="## 🤖 Stage 2: Loading Model").send()
        
        model_config = config.get("model", {})
        lora_config = config.get("lora", {})
        
        # Determine trainer type from config or config name
        # Check for explicit method field first, then fall back to config name
        method_type = config.get("method", "").lower()
        if not method_type:
            config_name = cl.user_session.get("config_name", "")
            if "qlora" in config_name.lower():
                method_type = "qlora"
            else:
                method_type = "lora"
        
        if method_type == "qlora":
            from src.methods.qlora import QLoRATrainer
            trainer = QLoRATrainer(
                model_name=model_config.get("name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
                lora_r=lora_config.get("r", 8),
                lora_alpha=lora_config.get("lora_alpha", 16),
                lora_dropout=lora_config.get("lora_dropout", 0.05),
                target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
                trust_remote_code=model_config.get("trust_remote_code", False),
            )
        else:
            trainer = LoRATrainer(
                model_name=model_config.get("name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
                lora_r=lora_config.get("r", 8),
                lora_alpha=lora_config.get("lora_alpha", 16),
                lora_dropout=lora_config.get("lora_dropout", 0.05),
                target_modules=lora_config.get("target_modules", ["q_proj", "v_proj"]),
                trust_remote_code=model_config.get("trust_remote_code", False),
            )
        
        await cl.Message(content="✅ Model loaded successfully").send()
        
        # Stage 3: Setup LoRA
        await cl.Message(content="## ⚙️ Stage 3: Setting up LoRA").send()
        
        trainer.load_model()
        trainer.setup_lora()
        
        await cl.Message(content="✅ LoRA configuration applied").send()
        
        # Stage 4: Training
        await cl.Message(
            content="""## 🏋️ Stage 4: Training

Training in progress... This may take a few minutes depending on your hardware and configuration.

💡 **Note:** Training logs are being written to the output directory. You can monitor progress there.

⚠️ **Known Limitation:** Training currently blocks the UI. In a future update, this will be moved to 
a background task with live progress updates. For now, please be patient while training completes.
"""
        ).send()
        
        training_config = config.get("training", {})
        
        # TODO: Move training to background task with progress callbacks for better UX
        # Train (this is blocking - in production, you'd want to run this in a separate thread/process)
        trainer.train(
            train_dataset=dataset,
            output_dir=training_config.get("output_dir", "./outputs/chainlit_run"),
            num_train_epochs=training_config.get("num_train_epochs", 3),
            per_device_train_batch_size=training_config.get("per_device_train_batch_size", 4),
            gradient_accumulation_steps=training_config.get("gradient_accumulation_steps", 4),
            learning_rate=training_config.get("learning_rate", 2e-4),
            max_seq_length=training_config.get("max_seq_length", 512),
            logging_steps=training_config.get("logging_steps", 10),
            save_steps=training_config.get("save_steps", 100),
        )
        
        await cl.Message(content="✅ Training completed!").send()
        
        # Stage 5: Save Model
        await cl.Message(content="## 💾 Stage 5: Saving Model").send()
        
        output_dir = training_config.get("output_dir", "./outputs/chainlit_run")
        final_output = os.path.join(output_dir, "final_model")
        trainer.save_model(final_output)
        
        await cl.Message(
            content=f"""✅ Model saved to: `{final_output}`

# 🎉 Training Complete!

Your model has been successfully fine-tuned and saved.

**What's next?**
- Test your model with a prompt (coming soon)
- View training metrics in the output directory
- Try different configurations to compare results

Type `start` to begin another training run with different settings!
"""
        ).send()
        
        cl.user_session.set("stage", "completed")
        cl.user_session.set("trainer", trainer)
        
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        await cl.Message(
            content=f"""❌ Training failed with error:

```
{str(e)}
```

Please check your configuration and try again. Common issues:
- Insufficient memory for the selected model
- Invalid dataset name
- Missing dependencies

Type `help` for assistance or `start` to try again with different settings.
"""
        ).send()
        cl.user_session.set("stage", "error")


async def show_training_status():
    """Show current training status."""
    # This is a placeholder - in a real implementation, you'd track training progress
    stage = cl.user_session.get("stage", "initial")
    
    if stage == "training":
        await cl.Message(
            content="""# 📊 Training Status

Training is in progress. Check the console output or logs directory for detailed progress.

💡 **Tip:** Training metrics are logged to the output directory specified in your config.
"""
        ).send()
    elif stage == "completed":
        await cl.Message(
            content="""# ✅ Training Completed

Your model has been successfully trained and saved.

Type `start` to begin a new training run.
"""
        ).send()
    else:
        await cl.Message(
            content="No training in progress. Type `train` to start training with your configured settings."
        ).send()


if __name__ == "__main__":
    # Note: This file should be run with: chainlit run chainlit_app.py
    pass
