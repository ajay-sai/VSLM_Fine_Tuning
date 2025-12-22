"""Chainlit Interactive Frontend for VSML Fine-Tuning - Modern UI Edition.

This application provides a guided, dropdown-based interactive UI for:
- Selecting training workflows (LoRA, QLoRA, Unsloth)
- Visual configuration with dropdown menus and forms
- Real-time training progress monitoring
- Mobile export for Unsloth models (Android/iOS)
- Benchmarking and results visualization
"""

import chainlit as cl
from chainlit.input_widget import Select, Slider, Switch
import yaml
import os
import logging
import sys
from typing import Dict, Any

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

# Available training workflows
WORKFLOWS = {
    "Standard LoRA Training": {
        "config": "configs/lora_config.yaml",
        "description": "Parameter-efficient fine-tuning using LoRA adapters. Good for learning and experimenting.",
        "trainer_type": "lora",
        "mobile_export": False
    },
    "Efficient QLoRA Training": {
        "config": "configs/qlora_config.yaml",
        "description": "4-bit quantized LoRA - 80% less memory usage. Great for larger models on limited hardware.",
        "trainer_type": "qlora",
        "mobile_export": False
    },
    "Unsloth Mobile-Ready Training": {
        "config": "configs/unsloth_config.yaml",
        "description": "2-5x faster training with Unsloth optimization. Includes mobile export (GGUF) for Android/iOS deployment.",
        "trainer_type": "unsloth",
        "mobile_export": True
    },
    "CPU (Quick Experiment)": {
        "config": "configs/cpu_config.yaml",
        "description": "Fast CPU-friendly training with SmolLM2-135M (~1 minute). Perfect for learning the workflow.",
        "trainer_type": "lora",
        "mobile_export": False
    }
}

# Popular model options for each workflow
MODEL_OPTIONS = {
    "lora": [
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "microsoft/phi-2",
        "HuggingFaceTB/SmolLM2-360M-Instruct",
        "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    ],
    "qlora": [
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "microsoft/phi-2",
        "mistralai/Mistral-7B-v0.1",
        "meta-llama/Llama-2-7b-hf"
    ],
    "unsloth": [
        "unsloth/tinyllama-bnb-4bit",
        "unsloth/llama-3-8b-bnb-4bit",
        "unsloth/mistral-7b-bnb-4bit",
        "unsloth/Phi-3-mini-4k-instruct"
    ],
    "cpu": [
        "HuggingFaceTB/SmolLM2-135M",
        "HuggingFaceTB/SmolLM2-360M-Instruct"
    ]
}

# Dataset options with friendly names
DATASET_OPTIONS = {
    "Alpaca (Instruction Following)": "alpaca",
    "Dolly (Diverse Instructions)": "dolly",
    "OpenAssistant (Conversations)": "openassistant"
}

# Educational tooltips
TOOLTIPS = {
    "workflow": "Choose your training approach based on your hardware and goals.",
    "model": "Select a pre-trained model to fine-tune. Smaller models train faster but may have lower quality.",
    "dataset": "Choose a dataset for fine-tuning. Alpaca is recommended for beginners.",
    "lora_rank": "LoRA rank controls adaptation capacity. Higher = better quality but slower. Range: 4-64.",
    "learning_rate": "Learning rate controls how fast the model adapts. Range: 1e-5 to 5e-4.",
    "epochs": "Number of training passes through the data. More epochs = better learning but risk of overfitting.",
    "max_samples": "Limit dataset size for faster experiments. Use 50-100 for quick tests.",
    "batch_size": "Samples processed together. Higher = faster but needs more memory.",
    "mobile_export": "Export your Unsloth model to GGUF format for mobile deployment (Android/iOS).",
    "quantization": "GGUF quantization level. q4_k_m is recommended for mobile (good quality, small size)."
}


@cl.on_chat_start
async def start():
    """Initialize the application with guided workflow selection."""
    
    # Display welcome message with visual sections
    welcome_msg = """# 🎓 VSML Fine-Tuning - Modern Interactive UI

Welcome! This guided interface helps you fine-tune small language models using modern techniques.

## 🚀 Getting Started

**Choose your workflow below to configure and start training:**
"""
    
    await cl.Message(content=welcome_msg).send()
    
    # Create workflow selection actions
    actions = []
    for workflow_name, workflow_info in WORKFLOWS.items():
        # Create a safe action name (slug) for the callback
        safe_name = workflow_name.replace(" ", "_").replace("(", "").replace(")", "").lower()
        actions.append(
            cl.Action(
                name=f"workflow_{safe_name}",
                value=workflow_name,
                payload={"value": workflow_name},
                label=workflow_name,
                description=workflow_info["description"]
            )
        )
    
    # Send workflow selection message with action buttons
    await cl.Message(
        content="""### 📋 Select Your Training Workflow:

**Click one of the options below:**
""",
        actions=actions
    ).send()
    
    # Initialize session state
    cl.user_session.set("stage", "workflow_selection")
    cl.user_session.set("config", None)
    cl.user_session.set("trainer", None)
    cl.user_session.set("workflow_info", None)


@cl.action_callback("workflow_*")
async def on_workflow_selected(action: cl.Action):
    """Handle workflow selection and show configuration form."""
    workflow_name = action.value
    workflow_info = WORKFLOWS.get(workflow_name)
    
    if not workflow_info:
        await cl.Message(content="❌ Invalid workflow selected.").send()
        return
    
    # Store workflow info
    cl.user_session.set("workflow_info", workflow_info)
    cl.user_session.set("workflow_name", workflow_name)
    
    # Load base configuration
    try:
        # Validate config path to prevent directory traversal
        configs_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "configs"))
        config_rel = workflow_info["config"]
        config_path = os.path.abspath(os.path.join(os.path.dirname(__file__), config_rel))
        
        # Ensure the resolved path stays within the expected configs directory
        if not config_path.startswith(configs_root):
            raise ValueError("Invalid configuration path; must be within the configs directory.")
        
        base_config = load_config(config_path)
        cl.user_session.set("config", base_config)
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        await cl.Message(content=f"❌ Error loading configuration: {str(e)}").send()
        return
    
    # Show configuration form
    await show_configuration_form(workflow_name, workflow_info, base_config)


async def show_configuration_form(workflow_name: str, workflow_info: Dict[str, Any], base_config: Dict[str, Any]):
    """Display interactive configuration form with dropdowns and inputs."""
    
    # Determine trainer type for model selection
    trainer_type = workflow_info.get("trainer_type", "lora")
    model_options = MODEL_OPTIONS.get(trainer_type, MODEL_OPTIONS["lora"])
    
    # Get current values from config
    current_model = base_config.get("model", {}).get("name", model_options[0])
    current_max_samples = base_config.get("dataset", {}).get("max_samples", 100)
    current_epochs = base_config.get("training", {}).get("num_train_epochs", 3)
    current_batch_size = base_config.get("training", {}).get("per_device_train_batch_size", 4)
    current_learning_rate = base_config.get("training", {}).get("learning_rate", 2e-4)
    
    # Get LoRA/Unsloth config
    lora_config = base_config.get("lora", base_config.get("unsloth", {}))
    current_lora_rank = lora_config.get("r", 8)
    
    # Build configuration settings
    settings_widgets = [
        Select(
            id="model_name",
            label="🤖 Base Model",
            values=model_options,
            initial_value=current_model if current_model in model_options else model_options[0],
            tooltip=TOOLTIPS["model"]
        ),
        Select(
            id="dataset_name",
            label="📚 Training Dataset",
            values=list(DATASET_OPTIONS.keys()),
            initial_index=0,
            tooltip=TOOLTIPS["dataset"]
        ),
        Slider(
            id="max_samples",
            label="📊 Max Training Samples",
            initial=current_max_samples,
            min=10,
            max=1000,
            step=10,
            tooltip=TOOLTIPS["max_samples"]
        ),
        Slider(
            id="lora_rank",
            label="🔧 LoRA Rank",
            initial=current_lora_rank,
            min=4,
            max=64,
            step=4,
            tooltip=TOOLTIPS["lora_rank"]
        ),
        Slider(
            id="num_epochs",
            label="🔄 Training Epochs",
            initial=current_epochs,
            min=1,
            max=10,
            step=1,
            tooltip=TOOLTIPS["epochs"]
        ),
        Slider(
            id="batch_size",
            label="📦 Batch Size",
            initial=current_batch_size,
            min=1,
            max=16,
            step=1,
            tooltip=TOOLTIPS["batch_size"]
        ),
        Slider(
            id="learning_rate",
            label="📈 Learning Rate (×1e-4)",
            initial=int(current_learning_rate * 10000),
            min=1,
            max=50,
            step=1,
            tooltip=TOOLTIPS["learning_rate"]
        )
    ]
    
    # Add mobile export options for Unsloth
    if workflow_info.get("mobile_export", False):
        settings_widgets.extend([
            Switch(
                id="enable_mobile_export",
                label="📱 Enable Mobile Export (GGUF)",
                initial=False,
                tooltip=TOOLTIPS["mobile_export"]
            ),
            Select(
                id="quantization_method",
                label="⚙️ Quantization Method",
                values=["q4_k_m (Recommended)", "q5_k_m (Higher Quality)", "q8_0 (Best Quality)", "f16 (No Quantization)"],
                initial_index=0,
                tooltip=TOOLTIPS["quantization"]
            )
        ])
    
    # Create and send settings
    settings = await cl.ChatSettings(settings_widgets).send()
    
    # Build initial configuration summary using the initial values
    initial_model = current_model if current_model in model_options else model_options[0]
    initial_dataset = list(DATASET_OPTIONS.keys())[0]
    
    # Display configuration summary
    summary = f"""## ✅ Workflow Selected: {workflow_name}

**Description:** {workflow_info["description"]}

### 📝 Configuration Summary:
- **Model**: {initial_model}
- **Dataset**: {initial_dataset}
- **Max Samples**: {current_max_samples}
- **LoRA Rank**: {current_lora_rank}
- **Epochs**: {current_epochs}
- **Batch Size**: {current_batch_size}
- **Learning Rate**: {current_learning_rate:.5f}
"""
    
    if workflow_info.get("mobile_export", False):
        summary += f"""
### 📱 Mobile Export:
- **Enabled**: False (toggle to enable)
- **Quantization**: q4_k_m (Recommended)
"""
    
    summary += """
---

**Next Steps:**
- Review your configuration above
- Click "▶️ Start Training" to begin
- Or use the chat to adjust settings or get help
"""
    
    # Create start training action
    actions = [
        cl.Action(
            name="start_training",
            value="start",
            label="▶️ Start Training",
            description="Begin training with current configuration"
        ),
        cl.Action(
            name="restart_config",
            value="restart",
            label="🔄 Choose Different Workflow",
            description="Go back to workflow selection"
        )
    ]
    
    await cl.Message(content=summary, actions=actions).send()
    
    # Update session
    cl.user_session.set("stage", "configured")
    cl.user_session.set("settings", settings)


@cl.on_settings_update
async def on_settings_update(settings: Dict[str, Any]):
    """Handle settings updates in real-time."""
    cl.user_session.set("settings", settings)
    
    await cl.Message(
        content=f"""⚙️ **Settings Updated**

Configuration has been updated. Review your changes and click "▶️ Start Training" when ready.
"""
    ).send()


@cl.action_callback("start_training")
async def on_start_training(action: cl.Action):
    """Start the training process with current configuration."""
    
    settings = cl.user_session.get("settings")
    workflow_info = cl.user_session.get("workflow_info")
    config = cl.user_session.get("config")
    
    if not settings or not workflow_info or not config:
        await cl.Message(content="❌ Configuration not found. Please start over.").send()
        return
    
    # Update config with settings
    config = update_config_from_settings(config, settings, workflow_info)
    cl.user_session.set("config", config)
    cl.user_session.set("stage", "training")
    
    # Show training initiation message
    await cl.Message(
        content="""# 🚀 Starting Training

**Training Stages:**
1. 📁 Loading Dataset
2. 🤖 Loading Model  
3. ⚙️ Setting up LoRA Configuration
4. 🏋️ Training Model
5. 💾 Saving Fine-tuned Model

Please wait while we prepare everything...
"""
    ).send()
    
    try:
        # Stage 1: Load Dataset
        await cl.Message(content="## 📁 Stage 1/5: Loading Dataset").send()
        
        loader = DatasetLoader()
        dataset_config = config.get("dataset", {})
        
        # Map friendly name to dataset ID
        dataset_name = settings.get("dataset_name", "Alpaca (Instruction Following)")
        dataset_id = DATASET_OPTIONS.get(dataset_name, "alpaca")
        
        dataset = loader.load(
            dataset_id,
            split=dataset_config.get("split", "train"),
            num_samples=settings.get("max_samples", 100)
        )
        dataset = loader.prepare_instruction_dataset(dataset)
        
        await cl.Message(
            content=f"✅ Dataset loaded: {len(dataset)} samples from {dataset_name}"
        ).send()
        
        # Stage 2: Initialize Trainer
        await cl.Message(content="## 🤖 Stage 2/5: Loading Model").send()
        
        trainer = await initialize_trainer(config, workflow_info, settings)
        
        await cl.Message(content="✅ Model loaded successfully").send()
        
        # Stage 3: Setup LoRA
        await cl.Message(content="## ⚙️ Stage 3/5: Configuring LoRA Adapters").send()
        
        trainer.load_model()
        trainer.setup_lora()
        
        await cl.Message(content="✅ LoRA configuration applied").send()
        
        # Stage 4: Training
        await cl.Message(
            content="""## 🏋️ Stage 4/5: Training Model

Training in progress... This may take several minutes depending on your configuration and hardware.

💡 **Note:** Training currently blocks the UI. Future updates will add real-time progress tracking.

⏳ **Estimated Time:**
- CPU: 2-10 minutes (depending on samples)
- GPU: 30 seconds - 3 minutes

Please be patient while training completes...
"""
        ).send()
        
        training_config = config.get("training", {})
        
        # Train
        trainer.train(
            train_dataset=dataset,
            output_dir=training_config.get("output_dir", "./outputs/chainlit_run"),
            num_train_epochs=settings.get("num_epochs", 3),
            per_device_train_batch_size=settings.get("batch_size", 4),
            gradient_accumulation_steps=training_config.get("gradient_accumulation_steps", 4),
            learning_rate=settings.get("learning_rate", 20) / 10000.0,
            max_seq_length=training_config.get("max_seq_length", 512),
            logging_steps=training_config.get("logging_steps", 10),
            save_steps=training_config.get("save_steps", 100),
        )
        
        await cl.Message(content="✅ Training completed successfully!").send()
        
        # Stage 5: Save Model
        await cl.Message(content="## 💾 Stage 5/5: Saving Model").send()
        
        output_dir = training_config.get("output_dir", "./outputs/chainlit_run")
        final_output = os.path.join(output_dir, "final_model")
        trainer.save_model(final_output)
        
        await cl.Message(
            content=f"✅ Model saved to: `{final_output}`"
        ).send()
        
        # Handle mobile export for Unsloth
        if workflow_info.get("mobile_export", False) and settings.get("enable_mobile_export", False):
            await handle_mobile_export(trainer, settings, output_dir)
        
        # Show completion summary
        await show_training_completion(final_output, workflow_info)
        
        cl.user_session.set("stage", "completed")
        cl.user_session.set("trainer", trainer)
        cl.user_session.set("output_dir", final_output)
        
    except Exception as e:
        logger.error(f"Training error: {e}", exc_info=True)
        await cl.Message(
            content=f"""❌ **Training Failed**

**Error:** {str(e)}

**Common Issues:**
- Insufficient GPU/CPU memory for the selected model
- Invalid dataset name
- Missing dependencies (check requirements.txt)

**What to do:**
- Try selecting "CPU (Quick Experiment)" workflow
- Reduce max_samples to 50 or lower
- Reduce batch_size to 1 or 2

Type "restart" to try again with different settings.
"""
        ).send()
        cl.user_session.set("stage", "error")


async def initialize_trainer(config: Dict[str, Any], workflow_info: Dict[str, Any], settings: Dict[str, Any]):
    """Initialize the appropriate trainer based on workflow."""
    
    model_config = config.get("model", {})
    trainer_type = workflow_info.get("trainer_type", "lora")
    
    model_name = settings.get("model_name", model_config.get("name", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"))
    lora_rank = settings.get("lora_rank", 8)
    
    # Get LoRA config
    lora_config = config.get("lora", config.get("unsloth", {}))
    lora_alpha = lora_config.get("lora_alpha", 16)
    lora_dropout = lora_config.get("lora_dropout", 0.05)
    target_modules = lora_config.get("target_modules", ["q_proj", "v_proj"])
    
    if trainer_type == "qlora":
        from src.methods.qlora import QLoRATrainer
        return QLoRATrainer(
            model_name=model_name,
            lora_r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            trust_remote_code=model_config.get("trust_remote_code", False),
        )
    elif trainer_type == "unsloth":
        from src.methods.unsloth import UnslothTrainer
        unsloth_config = config.get("unsloth", {})
        return UnslothTrainer(
            model_name=model_name,
            max_seq_length=unsloth_config.get("max_seq_length", 2048),
            lora_r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            load_in_4bit=unsloth_config.get("load_in_4bit", True),
            use_gradient_checkpointing=unsloth_config.get("use_gradient_checkpointing", "unsloth"),
            trust_remote_code=model_config.get("trust_remote_code", False),
        )
    else:  # Default to LoRA
        return LoRATrainer(
            model_name=model_name,
            lora_r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            trust_remote_code=model_config.get("trust_remote_code", False),
        )


async def handle_mobile_export(trainer, settings: Dict[str, Any], output_dir: str):
    """Handle mobile export for Unsloth models."""
    
    await cl.Message(
        content="""## 📱 Exporting for Mobile Deployment

Converting model to GGUF format for Android/iOS...
"""
    ).send()
    
    try:
        # Parse quantization method
        quant_method = settings.get("quantization_method", "q4_k_m (Recommended)")
        quant_type = quant_method.split()[0]  # Extract "q4_k_m", "q5_k_m", etc.
        
        mobile_output = os.path.join(output_dir, "mobile")
        os.makedirs(mobile_output, exist_ok=True)
        
        # Export to GGUF using the correct method name
        if hasattr(trainer, 'export_for_mobile'):
            trainer.export_for_mobile(
                save_path=mobile_output,
                export_format="gguf",
                quantization=quant_type
            )
            
            await cl.Message(
                content=f"""✅ **Mobile Export Complete!**

**Output:** `{mobile_output}`
**Quantization:** {quant_type}

### 📱 Next Steps for Mobile Deployment:

**For Android:**
1. Use the exported GGUF file with llama.cpp or Ollama
2. Follow: [Android Deployment Guide](https://docs.unsloth.ai/new/deploy-llms-phone)

**For iOS:**
1. Use the GGUF file with llama.cpp iOS bindings
2. Follow: [iOS Deployment Guide](https://docs.unsloth.ai/new/deploy-llms-phone)

**Testing Locally:**
```bash
# Install Ollama
ollama create my-model -f {mobile_output}/Modelfile

# Run inference
ollama run my-model "Hello, how are you?"
```

📚 **Documentation:** See [Mobile Deployment Guide](docs/MOBILE_DEPLOYMENT.md)
"""
            ).send()
        else:
            await cl.Message(
                content="⚠️ Mobile export not available for this trainer type."
            ).send()
            
    except Exception as e:
        logger.error(f"Mobile export error: {e}", exc_info=True)
        await cl.Message(
            content=f"""⚠️ **Mobile Export Failed**

Error: {str(e)}

The model was trained successfully but export to GGUF failed. You can still use the PyTorch model.
"""
        ).send()


async def show_training_completion(output_dir: str, workflow_info: Dict[str, Any]):
    """Show training completion summary and next steps."""
    
    completion_msg = f"""# 🎉 Training Complete!

Your model has been successfully fine-tuned and saved.

## 📂 Output Location
`{output_dir}`

## 🎯 What's Next?

**1. Test Your Model**
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained("...")
model = PeftModel.from_pretrained(base_model, "{output_dir}")
tokenizer = AutoTokenizer.from_pretrained("...")

# Generate
inputs = tokenizer("Your prompt here", return_tensors="pt")
outputs = model.generate(**inputs, max_length=100)
print(tokenizer.decode(outputs[0]))
```

**2. Compare with Benchmarks**
Run benchmarking to compare different training methods:
```bash
python examples/run_benchmark.py --methods lora qlora unsloth
```

**3. Deploy Your Model**
- Use in production applications
- Deploy to cloud services (HuggingFace, AWS, etc.)
"""
    
    if workflow_info.get("mobile_export", False):
        completion_msg += """- Deploy to mobile devices (see mobile export section above)
"""
    
    completion_msg += """
**4. Train Again**
Click the button below to start a new training run with different settings.

---

💡 **Tip:** Check the output directory for training logs and checkpoints.
"""
    
    # Add action to restart
    actions = [
        cl.Action(
            name="restart_config",
            value="restart",
            label="🔄 Start New Training",
            description="Configure and train another model"
        )
    ]
    
    await cl.Message(content=completion_msg, actions=actions).send()


@cl.action_callback("restart_config")
async def on_restart(action: cl.Action):
    """Restart the configuration process."""
    cl.user_session.set("stage", "initial")
    cl.user_session.set("config", None)
    cl.user_session.set("trainer", None)
    cl.user_session.set("workflow_info", None)
    
    await start()


@cl.on_message
async def handle_message(message: cl.Message):
    """Handle chat messages for help and advanced features."""
    
    content = message.content.lower().strip()
    stage = cl.user_session.get("stage", "initial")
    
    # Help commands
    if content in ["help", "?", "h"]:
        await show_help()
    elif content == "info":
        await show_info()
    elif content == "restart":
        await on_restart(None)
    elif content == "status":
        await show_status()
    elif stage == "initial" or stage == "workflow_selection":
        await cl.Message(
            content="""Please select a workflow using the buttons above, or type:
- `help` - Show available commands
- `info` - Learn about fine-tuning methods
"""
        ).send()
    else:
        await cl.Message(
            content=f"""I didn't understand that command. Try:
- `help` - Show available commands
- `info` - Learn about training methods
- `restart` - Start over with a new workflow
- `status` - Check training status
"""
        ).send()


async def show_help():
    """Display help information."""
    help_text = """# 📖 Help & Commands

## 🎯 Quick Commands

**Configuration:**
- Click workflow buttons to select and configure training
- Use the settings panel to adjust parameters
- Click "▶️ Start Training" when ready

**Information:**
- `help` - Show this help message
- `info` - Learn about fine-tuning methods
- `status` - Check current training status
- `restart` - Start over with new configuration

## 🔧 Using the Interface

**1. Select Workflow**
Choose from LoRA, QLoRA, Unsloth, or CPU training by clicking the workflow buttons.

**2. Configure Settings**
Use the interactive settings panel to adjust:
- Model selection
- Dataset choice
- Training parameters (epochs, batch size, learning rate)
- LoRA rank
- Mobile export options (Unsloth only)

**3. Start Training**
Click "▶️ Start Training" and monitor progress through the 5 stages.

**4. Review Results**
After training, review outputs and optionally export for mobile.

## 💡 Tips

- Start with "CPU (Quick Experiment)" to learn the workflow
- Use small max_samples (50-100) for quick tests
- Increase LoRA rank for better quality (but slower training)
- Enable mobile export for Unsloth models to deploy on phones

## 🆘 Getting Help

- Check the [Documentation](docs/)
- Review [FAQ](docs/faq.md)
- Report issues on [GitHub](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
"""
    
    await cl.Message(content=help_text).send()


async def show_info():
    """Show information about fine-tuning methods."""
    info_text = """# 🎓 Understanding Fine-Tuning Methods

## 📚 Training Approaches

### LoRA (Low-Rank Adaptation)
**What it is:** Adds small trainable matrices to model layers while keeping the base model frozen.

**Advantages:**
- Memory efficient (trains only 0.1-1% of parameters)
- Fast experimentation
- Easy to switch between adaptations

**Best for:** Learning, experimenting, and adapting models to specific tasks

**Performance:** Good quality with low resource usage

---

### QLoRA (Quantized LoRA)
**What it is:** LoRA combined with 4-bit quantization of the base model.

**Advantages:**
- 80% less memory than standard LoRA
- Can fine-tune 7B+ models on consumer GPUs
- Maintains quality despite quantization

**Best for:** Limited hardware, larger models

**Performance:** Slightly slower than LoRA but enables larger models

---

### Unsloth (Optimized Training)
**What it is:** Highly optimized implementation with custom kernels.

**Advantages:**
- 2-5x faster training than standard LoRA
- 80% less memory usage
- Mobile export (GGUF) for Android/iOS
- Supports all LoRA features

**Best for:** Production use, mobile deployment, fast iteration

**Performance:** Best speed and memory efficiency

---

## 🔑 Key Concepts

### LoRA Rank
The dimension of low-rank adaptation matrices. Higher rank = more expressiveness.
- **Low (4-8):** Fast, good for simple tasks
- **Medium (16-32):** Balanced, recommended for most use cases
- **High (64+):** Maximum adaptation, resource intensive

### Learning Rate
Controls how quickly the model adapts.
- **Too low:** Slow training, may not converge
- **Too high:** Unstable, may diverge
- **Sweet spot:** 1e-4 to 5e-4 for LoRA

### Epochs
Number of complete passes through training data.
- **1-3 epochs:** Quick adaptation, less overfitting
- **5-10 epochs:** Better learning, risk of overfitting
- **Monitor:** Watch for validation loss increase

### Batch Size
Samples processed together in each step.
- **Small (1-4):** Less memory, noisier gradients
- **Large (8-16):** Faster training, more stable, more memory
- **Use gradient accumulation** to simulate larger batches

---

## 📱 Mobile Deployment (Unsloth Only)

Export your fine-tuned model to GGUF format for deployment on:
- Android devices (via llama.cpp)
- iOS devices (via llama.cpp)
- Edge devices
- Ollama for local testing

**Quantization Options:**
- `q4_k_m`: Recommended balance (small size, good quality)
- `q5_k_m`: Higher quality, larger size
- `q8_0`: Best quality, 2x size
- `f16`: No quantization, largest size

---

Ready to start? Type `restart` to select a workflow!
"""
    
    await cl.Message(content=info_text).send()


async def show_status():
    """Show current training status."""
    stage = cl.user_session.get("stage", "initial")
    workflow_name = cl.user_session.get("workflow_name", "None")
    
    status_map = {
        "initial": "🟡 Waiting for workflow selection",
        "workflow_selection": "🟡 Waiting for workflow selection",
        "configured": "🟢 Configuration complete - ready to train",
        "training": "🔵 Training in progress...",
        "completed": "✅ Training completed successfully",
        "error": "❌ Training failed - see error message above"
    }
    
    status_msg = f"""# 📊 Current Status

**Stage:** {status_map.get(stage, "Unknown")}
**Workflow:** {workflow_name}

"""
    
    if stage == "configured":
        status_msg += "Click '▶️ Start Training' button to begin training."
    elif stage == "training":
        status_msg += "Training is in progress. Please wait for completion."
    elif stage == "completed":
        output_dir = cl.user_session.get("output_dir", "Unknown")
        status_msg += f"Model saved to: `{output_dir}`\n\nType `restart` to train another model."
    elif stage in ["initial", "workflow_selection"]:
        status_msg += "Select a workflow using the buttons above to get started."
    
    await cl.Message(content=status_msg).send()


def update_config_from_settings(config: Dict[str, Any], settings: Dict[str, Any], workflow_info: Dict[str, Any]) -> Dict[str, Any]:
    """Update configuration dictionary with settings from the UI."""
    
    # Update model
    if "model" not in config:
        config["model"] = {}
    config["model"]["name"] = settings.get("model_name", config["model"].get("name", ""))
    
    # Update dataset
    if "dataset" not in config:
        config["dataset"] = {}
    
    # Map friendly name to dataset ID
    dataset_name = settings.get("dataset_name", "Alpaca (Instruction Following)")
    dataset_id = DATASET_OPTIONS.get(dataset_name, "alpaca")
    config["dataset"]["name"] = dataset_id
    config["dataset"]["max_samples"] = settings.get("max_samples", 100)
    
    # Update training
    if "training" not in config:
        config["training"] = {}
    config["training"]["num_train_epochs"] = settings.get("num_epochs", 3)
    config["training"]["per_device_train_batch_size"] = settings.get("batch_size", 4)
    config["training"]["learning_rate"] = settings.get("learning_rate", 20) / 10000.0
    
    # Update LoRA/Unsloth config
    trainer_type = workflow_info.get("trainer_type", "lora")
    config_key = "unsloth" if trainer_type == "unsloth" else "lora"
    
    if config_key not in config:
        config[config_key] = {}
    config[config_key]["r"] = settings.get("lora_rank", 8)
    
    # Update mobile export settings for Unsloth
    if workflow_info.get("mobile_export", False):
        if "mobile_export" not in config:
            config["mobile_export"] = {}
        config["mobile_export"]["enabled"] = settings.get("enable_mobile_export", False)
        
        quant_method = settings.get("quantization_method", "q4_k_m (Recommended)")
        quant_type = quant_method.split()[0]
        config["mobile_export"]["quantization"] = quant_type
    
    return config


if __name__ == "__main__":
    # Note: This file should be run with: chainlit run chainlit_app.py
    pass
