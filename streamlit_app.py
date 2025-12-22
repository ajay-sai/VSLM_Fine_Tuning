"""Streamlit Interactive Frontend for VSML Fine-Tuning.

This application provides a comprehensive, multi-page UI for:
- Selecting training workflows (LoRA, QLoRA, Unsloth)
- Visual configuration with interactive widgets
- Real-time training progress monitoring
- Mobile export for Unsloth models (Android/iOS)
- Benchmarking and results visualization
- Dataset preview and statistics
"""

import streamlit as st
import yaml
import os
import logging
import sys
from typing import Dict, Any
import pandas as pd
import json
from pathlib import Path
from unittest.mock import MagicMock

# --- PATCH: Fix Triton/Torch compatibility on Windows ---
# Torch 2.6.0+ expects AttrsDescriptor in triton.compiler.compiler, but triton-windows 3.5.1 doesn't have it.
# We mock it to allow imports to proceed.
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

# Use the OS certificate store (helps on Windows/corporate networks).
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    # Optional dependency: if truststore is unavailable, fall back to default SSL behavior.
    logging.getLogger(__name__).debug(
        "truststore package not available; skipping SSL certificate store injection."
    )

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Lazy imports - load these modules only when needed to avoid startup issues
# Import only the config and logging utilities at startup
try:
    from src.utils.config import load_config
    from src.utils.logging import setup_logging
    
    # Setup logging
    logger = logging.getLogger(__name__)
    setup_logging(log_level="INFO")
except ImportError as e:
    # Fallback logging if utils can't be imported
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    logger.warning(f"Could not import some utilities: {e}")

# Page configuration
st.set_page_config(
    page_title="VSML Fine-Tuning",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Available training workflows
WORKFLOWS = {
    "Standard LoRA Training": {
        "config": "configs/lora_config.yaml",
        "description": "Parameter-efficient fine-tuning using LoRA adapters. Good for learning and experimenting.",
        "trainer_type": "lora",
        "mobile_export": False,
        "icon": "🎯"
    },
    "Efficient QLoRA Training": {
        "config": "configs/qlora_config.yaml",
        "description": "4-bit quantized LoRA - 80% less memory usage. Great for larger models on limited hardware.",
        "trainer_type": "qlora",
        "mobile_export": False,
        "icon": "💾"
    },
    "Unsloth Mobile-Ready Training": {
        "config": "configs/unsloth_config.yaml",
        "description": "2-5x faster training with Unsloth optimization. Includes mobile export (GGUF) for Android/iOS deployment.",
        "trainer_type": "unsloth",
        "mobile_export": True,
        "icon": "🚀"
    },
    "CPU (Quick Experiment)": {
        "config": "configs/cpu_config.yaml",
        "description": "Fast CPU-friendly training with SmolLM2-135M (~1 minute). Perfect for learning the workflow.",
        "trainer_type": "lora",
        "mobile_export": False,
        "icon": "⚡"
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

# Dataset preview display constants
PREVIEW_MAX_INSTRUCTION_LENGTH = 100
PREVIEW_MAX_INPUT_LENGTH = 50
PREVIEW_MAX_OUTPUT_LENGTH = 100

# Quantization options for mobile export
QUANTIZATION_OPTIONS = {
    "q4_k_m (Recommended)": "q4_k_m",
    "q5_k_m (Higher Quality)": "q5_k_m",
    "q8_0 (Best Quality)": "q8_0",
    "f16 (No Quantization)": "f16"
}


def initialize_session_state():
    """Initialize session state variables."""
    if 'stage' not in st.session_state:
        st.session_state.stage = 'workflow_selection'
    if 'config' not in st.session_state:
        st.session_state.config = None
    if 'workflow_info' not in st.session_state:
        st.session_state.workflow_info = None
    if 'workflow_name' not in st.session_state:
        st.session_state.workflow_name = None
    if 'trainer' not in st.session_state:
        st.session_state.trainer = None
    if 'training_complete' not in st.session_state:
        st.session_state.training_complete = False
    if 'output_dir' not in st.session_state:
        st.session_state.output_dir = None


def show_sidebar():
    """Display sidebar with navigation and help."""
    with st.sidebar:
        st.title("🎓 VSML Fine-Tuning")
        st.markdown("### Navigation")
        
        # Navigation based on stage
        stage = st.session_state.stage
        
        if stage == 'workflow_selection':
            st.info("👉 Select a workflow to begin")
        elif stage == 'configuration':
            st.success("✅ Workflow selected")
            st.info("👉 Configure settings and start training")
        elif stage == 'training':
            st.warning("⚙️ Training in progress...")
        elif stage == 'completed':
            st.success("🎉 Training complete!")
        
        st.markdown("---")
        
        # Quick actions
        st.markdown("### Quick Actions")
        if st.button("🔄 Start Over", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
        
        if st.button("📖 Help & Info", use_container_width=True):
            st.session_state.show_help = not st.session_state.get('show_help', False)
        
        st.markdown("---")
        
        # Documentation links
        st.markdown("### 📚 Documentation")
        if st.button("📖 Browse Documentation", use_container_width=True):
            st.session_state.stage = 'documentation'
            st.rerun()
            
        st.markdown("""
        - [Getting Started](docs/getting_started.md)
        - [Method Comparison](docs/method_comparison.md)
        - [Configuration Guide](docs/configuration.md)
        - [Mobile Deployment](docs/MOBILE_DEPLOYMENT.md)
        - [FAQ](docs/faq.md)
        """)
        
        st.markdown("---")
        st.markdown("### 💡 Tips")
        st.markdown("""
        - Start with **CPU Quick Experiment** to learn
        - Use **50-100 samples** for quick tests
        - **Unsloth** is fastest for production
        - Enable **mobile export** for deployment
        """)


def show_workflow_selection():
    """Display workflow selection page."""
    st.title("🎓 VSML Fine-Tuning - Interactive UI")
    
    st.markdown("""
    Welcome! This guided interface helps you fine-tune small language models using modern techniques.
    
    ## 🚀 Getting Started
    
    Choose your training workflow below to configure and start training:
    """)
    
    # Create columns for workflow cards
    cols = st.columns(2)
    
    for idx, (workflow_name, workflow_info) in enumerate(WORKFLOWS.items()):
        with cols[idx % 2]:
            with st.container():
                st.markdown(f"### {workflow_info['icon']} {workflow_name}")
                st.markdown(workflow_info['description'])
                
                if st.button(f"Select {workflow_name}", key=f"select_{workflow_name}", use_container_width=True):
                    select_workflow(workflow_name, workflow_info)


def select_workflow(workflow_name: str, workflow_info: Dict[str, Any]):
    """Handle workflow selection."""
    try:
        # Validate config path to prevent directory traversal
        base_dir = Path(__file__).parent
        configs_root = (base_dir / "configs").resolve()
        config_rel = workflow_info["config"]
        config_path = (base_dir / config_rel).resolve(strict=True)
        
        # Ensure the resolved path stays within the expected configs directory
        if not config_path.is_relative_to(configs_root):
            st.error("Invalid configuration path; must be within the configs directory.")
            return
        
        base_config = load_config(str(config_path))
        
        # Update session state
        st.session_state.workflow_name = workflow_name
        st.session_state.workflow_info = workflow_info
        st.session_state.config = base_config
        st.session_state.stage = 'configuration'
        
        st.rerun()
        
    except Exception as e:
        logger.error(f"Error loading config: {e}")
        st.error(f"❌ Error loading configuration: {str(e)}")


def show_configuration():
    """Display configuration page."""
    workflow_name = st.session_state.workflow_name
    workflow_info = st.session_state.workflow_info
    base_config = st.session_state.config
    
    st.title(f"{workflow_info['icon']} {workflow_name}")
    st.markdown(f"**{workflow_info['description']}**")
    
    st.markdown("---")
    
    # Create tabs for different configuration sections
    tab1, tab2, tab3, tab4 = st.tabs(["⚙️ Basic Config", "🔧 Advanced", "📊 Dataset Preview", "📝 Summary"])
    
    with tab1:
        show_basic_configuration(workflow_info, base_config)
    
    with tab2:
        show_advanced_configuration(workflow_info, base_config)
    
    with tab3:
        show_dataset_preview()
    
    with tab4:
        show_configuration_summary(workflow_info)
    
    st.markdown("---")
    
    # Action buttons
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("🔙 Back to Workflows", use_container_width=True):
            st.session_state.stage = 'workflow_selection'
            st.rerun()
    
    with col2:
        if st.button("▶️ Start Training", type="primary", use_container_width=True):
            start_training()


def show_basic_configuration(workflow_info: Dict[str, Any], base_config: Dict[str, Any]):
    """Display basic configuration options."""
    st.markdown("### 🤖 Model & Dataset Configuration")
    
    trainer_type = workflow_info.get("trainer_type", "lora")
    model_options = MODEL_OPTIONS.get(trainer_type, MODEL_OPTIONS["lora"])
    
    # Get current values
    current_model = base_config.get("model", {}).get("name", model_options[0])
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_model = st.selectbox(
            "🤖 Base Model",
            options=model_options,
            index=model_options.index(current_model) if current_model in model_options else 0,
            help="Select a pre-trained model to fine-tune. Smaller models train faster but may have lower quality."
        )
        st.session_state.model_name = selected_model
    
    with col2:
        selected_dataset = st.selectbox(
            "📚 Training Dataset",
            options=list(DATASET_OPTIONS.keys()),
            index=0,
            help="Choose a dataset for fine-tuning. Alpaca is recommended for beginners."
        )
        st.session_state.dataset_name = selected_dataset
    
    st.markdown("### 📊 Training Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_samples = st.slider(
            "📊 Max Training Samples",
            min_value=10,
            max_value=1000,
            value=base_config.get("dataset", {}).get("max_samples", 100),
            step=10,
            help="Limit dataset size for faster experiments. Use 50-100 for quick tests."
        )
        st.session_state.max_samples = max_samples
        
        num_epochs = st.slider(
            "🔄 Training Epochs",
            min_value=1,
            max_value=10,
            value=base_config.get("training", {}).get("num_train_epochs", 3),
            step=1,
            help="Number of training passes through the data. More epochs = better learning but risk of overfitting."
        )
        st.session_state.num_epochs = num_epochs
    
    with col2:
        lora_config = base_config.get("lora", base_config.get("unsloth", {}))
        lora_rank = st.slider(
            "🔧 LoRA Rank",
            min_value=4,
            max_value=64,
            value=lora_config.get("r", 8),
            step=4,
            help="LoRA rank controls adaptation capacity. Higher = better quality but slower. Range: 4-64."
        )
        st.session_state.lora_rank = lora_rank
        
        batch_size = st.slider(
            "📦 Batch Size",
            min_value=1,
            max_value=16,
            value=base_config.get("training", {}).get("per_device_train_batch_size", 4),
            step=1,
            help="Samples processed together. Higher = faster but needs more memory."
        )
        st.session_state.batch_size = batch_size
    
    # Note: Learning rate is configured in Advanced tab for technical users


def show_advanced_configuration(workflow_info: Dict[str, Any], base_config: Dict[str, Any]):
    """Display advanced configuration options."""
    st.markdown("### 🔬 Advanced Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        current_lr = base_config.get("training", {}).get("learning_rate", 2e-4)
        learning_rate = st.number_input(
            "📈 Learning Rate",
            min_value=1e-5,
            max_value=5e-4,
            value=current_lr,
            format="%.5f",
            help="Learning rate controls how fast the model adapts. Range: 1e-5 to 5e-4."
        )
        st.session_state.learning_rate = learning_rate
        
        gradient_accumulation = st.number_input(
            "🔄 Gradient Accumulation Steps",
            min_value=1,
            max_value=16,
            value=base_config.get("training", {}).get("gradient_accumulation_steps", 4),
            step=1,
            help="Accumulate gradients for larger effective batch size without increasing memory."
        )
        st.session_state.gradient_accumulation = gradient_accumulation
    
    with col2:
        max_seq_length = st.number_input(
            "📏 Max Sequence Length",
            min_value=128,
            max_value=2048,
            value=base_config.get("unsloth", {}).get(
                "max_seq_length",
                base_config.get("training", {}).get("max_seq_length", 512),
            ),
            step=128,
            help="Maximum token length for training sequences."
        )
        st.session_state.max_seq_length = max_seq_length
        
        output_dir = st.text_input(
            "📁 Output Directory",
            value=base_config.get("training", {}).get("output_dir", "./outputs/streamlit_run"),
            help="Directory to save the fine-tuned model."
        )
        st.session_state.output_dir = output_dir
    
    # Mobile export settings for Unsloth
    if workflow_info.get("mobile_export", False):
        st.markdown("### 📱 Mobile Export Settings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            enable_mobile_export = st.checkbox(
                "📱 Enable Mobile Export (GGUF)",
                value=False,
                help="Export your Unsloth model to GGUF format for mobile deployment (Android/iOS)."
            )
            st.session_state.enable_mobile_export = enable_mobile_export
        
        with col2:
            if enable_mobile_export:
                quantization_method = st.selectbox(
                    "⚙️ Quantization Method",
                    options=list(QUANTIZATION_OPTIONS.keys()),
                    index=0,
                    help="GGUF quantization level. q4_k_m is recommended for mobile (good quality, small size)."
                )
                st.session_state.quantization_method = QUANTIZATION_OPTIONS[quantization_method]


@st.cache_data(ttl=600)  # Cache for 10 minutes
def load_dataset_preview_cached(dataset_id: str, split: str = "train", num_samples: int = 5):
    """Load dataset preview with caching to avoid redundant API calls."""
    from src.data.loader import DatasetLoader
    loader = DatasetLoader()
    return loader.load(dataset_id, split=split, num_samples=num_samples)


def show_dataset_preview():
    """Display dataset preview and statistics."""
    st.markdown("### 📊 Dataset Preview")
    
    dataset_name = st.session_state.get('dataset_name', "Alpaca (Instruction Following)")
    dataset_id = DATASET_OPTIONS.get(dataset_name, "alpaca")
    
    try:
        with st.spinner(f"Loading preview of {dataset_name}..."):
            dataset = load_dataset_preview_cached(dataset_id, split="train", num_samples=5)
            
            st.success(f"✅ Dataset: {dataset_name}")
            
            # Show dataset info
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Preview Samples", len(dataset))
            with col2:
                max_samples = st.session_state.get('max_samples', 100)
                st.metric("Training Samples", max_samples)
            with col3:
                st.metric("Dataset Source", dataset_id)
            
            # Show sample data
            st.markdown("#### Sample Data")
            
            if len(dataset) > 0:
                # Convert to displayable format
                samples = []
                for i, item in enumerate(dataset):
                    instruction = item.get("instruction", "")
                    input_text = item.get("input", "")
                    output_text = item.get("output", "")
                    
                    sample = {
                        "Index": i,
                        "Instruction": instruction[:PREVIEW_MAX_INSTRUCTION_LENGTH] + "..." if len(instruction) > PREVIEW_MAX_INSTRUCTION_LENGTH else instruction,
                        "Input": input_text[:PREVIEW_MAX_INPUT_LENGTH] + "..." if len(input_text) > PREVIEW_MAX_INPUT_LENGTH else input_text,
                        "Output": output_text[:PREVIEW_MAX_OUTPUT_LENGTH] + "..." if len(output_text) > PREVIEW_MAX_OUTPUT_LENGTH else output_text
                    }
                    samples.append(sample)
                
                df = pd.DataFrame(samples)
                st.dataframe(df, use_container_width=True)
                
                # Show expandable full sample
                with st.expander("View Full First Sample"):
                    st.json(dict(dataset[0]))
            else:
                st.warning("No samples available in preview.")
    
    except (ConnectionError, TimeoutError, OSError) as e:
        # Likely network, filesystem, or environment-related issue.
        st.error(
            "Network or I/O error while loading dataset preview. "
            "Please check your internet connection, dataset path, and any required authentication "
            "(e.g., Hugging Face token for gated datasets)."
        )
        logger.error(f"Dataset preview network/I/O error: {e}", exc_info=True)
    except ValueError as e:
        # Likely configuration or dataset selection issue.
        st.error(
            "Failed to load dataset preview due to a configuration or dataset issue. "
            "Please verify the selected dataset name, split, and configuration."
        )
        logger.error(f"Dataset preview configuration error: {e}", exc_info=True)
    except Exception as e:
        # Fallback for any other unexpected errors.
        st.error(
            "Unexpected error while loading dataset preview. "
            "Please check the application logs for more details."
        )
        logger.error(f"Dataset preview unexpected error: {e}", exc_info=True)


def validate_configuration() -> tuple[list, list]:
    """Validate training configuration before starting.
    
    Returns:
        tuple: (errors, warnings) - errors block training, warnings don't
    """
    errors = []
    warnings = []
    
    # Validate batch size
    batch_size = st.session_state.get('batch_size', 0)
    if batch_size < 1:
        errors.append("❌ Batch size must be at least 1")
    elif batch_size > 32:
        warnings.append("⚠️  Batch size >32 may cause out-of-memory errors")
    
    # Validate learning rate
    lr = st.session_state.get('learning_rate', 0)
    if not (1e-6 <= lr <= 1e-2):
        errors.append(f"❌ Learning rate {lr:.2e} outside safe range [1e-6, 1e-2]")
    elif lr > 1e-3:
        warnings.append(f"⚠️  Learning rate {lr:.2e} is high, may cause unstable training")
    
    # Validate epochs
    epochs = st.session_state.get('num_epochs', 0)
    if epochs < 1:
        errors.append("❌ Number of epochs must be at least 1")
    elif epochs > 20:
        warnings.append("⚠️  Training for >20 epochs may lead to overfitting")
    
    # Validate output directory
    output_dir = st.session_state.get('output_dir', './outputs/streamlit_run')
    parent_dir = os.path.dirname(output_dir) or '.'
    if not os.path.exists(parent_dir):
        try:
            os.makedirs(parent_dir, exist_ok=True)
        except OSError:
            errors.append(f"❌ Cannot create output directory: {output_dir}")
    elif not os.access(parent_dir, os.W_OK):
        errors.append(f"❌ No write permission for output directory: {output_dir}")
    
    # Validate LoRA rank
    lora_rank = st.session_state.get('lora_rank', 0)
    if lora_rank < 1:
        errors.append("❌ LoRA rank must be at least 1")
    elif lora_rank > 128:
        warnings.append("⚠️  Very high LoRA rank may slow training significantly")
    
    # Validate max samples
    max_samples = st.session_state.get('max_samples', 0)
    if max_samples < 10:
        errors.append("❌ Max samples must be at least 10 for meaningful training")
    
    return errors, warnings


def show_configuration_summary(workflow_info: Dict[str, Any]):
    """Display configuration summary."""
    st.markdown("### 📝 Configuration Summary")
    
    # Gather all configuration
    config_summary = {
        "Workflow": st.session_state.get('workflow_name', 'Unknown'),
        "Model": st.session_state.get('model_name', 'Unknown'),
        "Dataset": st.session_state.get('dataset_name', 'Unknown'),
        "Max Samples": st.session_state.get('max_samples', 100),
        "LoRA Rank": st.session_state.get('lora_rank', 8),
        "Epochs": st.session_state.get('num_epochs', 3),
        "Batch Size": st.session_state.get('batch_size', 4),
        "Learning Rate": f"{st.session_state.get('learning_rate', 2e-4):.5f}",
        "Gradient Accumulation": st.session_state.get('gradient_accumulation', 4),
        "Max Sequence Length": st.session_state.get('max_seq_length', 512),
        "Output Directory": st.session_state.get('output_dir', './outputs/streamlit_run'),
    }
    
    # Add mobile export info if applicable
    if workflow_info.get("mobile_export", False):
        config_summary["Mobile Export Enabled"] = st.session_state.get('enable_mobile_export', False)
        if st.session_state.get('enable_mobile_export', False):
            config_summary["Quantization Method"] = st.session_state.get('quantization_method', 'q4_k_m')
    
    # Display as a formatted table
    df = pd.DataFrame(list(config_summary.items()), columns=["Parameter", "Value"])
    st.dataframe(df, use_container_width=True, hide_index=True)
    
    # Export config option
    st.markdown("#### 💾 Export Configuration")
    col1, col2 = st.columns(2)
    
    with col1:
        config_yaml = yaml.dump(config_summary, default_flow_style=False)
        st.download_button(
            label="📥 Download Config (YAML)",
            data=config_yaml,
            file_name="training_config.yaml",
            mime="text/yaml",
            use_container_width=True
        )
    
    with col2:
        config_json = json.dumps(config_summary, indent=2)
        st.download_button(
            label="📥 Download Config (JSON)",
            data=config_json,
            file_name="training_config.json",
            mime="application/json",
            use_container_width=True
        )


def start_training():
    """Start the training process with validation."""
    # Validate configuration first
    validation_errors, validation_warnings = validate_configuration()
    
    if validation_errors:
        st.error("⚠️  Configuration validation failed - please fix these errors:")
        for error in validation_errors:
            st.error(error)
        return
    
    # Show warnings but allow proceeding
    if validation_warnings:
        st.warning("⚠️  Configuration warnings (you can still proceed):")
        for warning in validation_warnings:
            st.warning(warning)
        st.info("💡 You can proceed with training, but consider addressing the warnings above.")
    
    # If validation passes, proceed to training
    st.session_state.stage = 'training'
    st.rerun()


def show_training():
    """Display training progress page."""
    st.title("🚀 Training in Progress")
    
    workflow_info = st.session_state.workflow_info
    
    # Create progress containers
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Stage indicators
    stages = ["📁 Loading Dataset", "🤖 Loading Model", "⚙️ Setup LoRA", "🏋️ Training", "💾 Saving Model"]
    
    for i, stage in enumerate(stages):
        status_text.markdown(f"### {stage}")
        progress_bar.progress((i + 1) / len(stages))
        
        try:
            if i == 0:
                # Stage 1: Load Dataset
                with st.spinner("Loading dataset..."):
                    # Lazy import
                    from src.data.loader import DatasetLoader
                    loader = DatasetLoader()
                    dataset_name = st.session_state.get('dataset_name', "Alpaca (Instruction Following)")
                    dataset_id = DATASET_OPTIONS.get(dataset_name, "alpaca")
                    max_samples = st.session_state.get('max_samples', 100)
                    
                    dataset = loader.load(dataset_id, split="train", num_samples=max_samples)
                    dataset = loader.prepare_instruction_dataset(dataset)
                    
                    st.session_state.dataset = dataset
                    st.success(f"✅ Dataset loaded: {len(dataset)} samples from {dataset_name}")
            
            elif i == 1:
                # Stage 2: Initialize Trainer
                with st.spinner("Loading model..."):
                    trainer = initialize_trainer()
                    st.session_state.trainer = trainer
                    st.success("✅ Model loaded successfully")
            
            elif i == 2:
                # Stage 3: Setup LoRA
                with st.spinner("Configuring LoRA adapters..."):
                    trainer = st.session_state.trainer
                    trainer.load_model()
                    trainer.setup_lora()
                    st.success("✅ LoRA configuration applied")
            
            elif i == 3:
                # Stage 4: Training
                # Note: Training is currently blocking; an async/non-blocking approach
                # could improve UI responsiveness and enable real-time metrics/cancellation.
                # See CODE_REVIEW_COMPREHENSIVE.md for implementation architecture.
                st.markdown("""
                ### 🏋️ Training Model
                
                Training in progress... This may take several minutes depending on your configuration and hardware.
                
                💡 **Note:** Training progress will be displayed below.
                
                ⏳ **Estimated Time:**
                - CPU: 2-10 minutes (depending on samples)
                - GPU: 30 seconds - 3 minutes
                """)
                
                with st.spinner("Training model... Please wait."):
                    trainer = st.session_state.trainer
                    dataset = st.session_state.dataset
                    
                    # Get training parameters
                    output_dir = st.session_state.get('output_dir', './outputs/streamlit_run')
                    num_epochs = st.session_state.get('num_epochs', 3)
                    batch_size = st.session_state.get('batch_size', 4)
                    learning_rate = st.session_state.get('learning_rate', 2e-4)
                    gradient_accumulation = st.session_state.get('gradient_accumulation', 4)
                    max_seq_length = st.session_state.get('max_seq_length', 512)
                    
                    # Train
                    trainer.train(
                        train_dataset=dataset,
                        output_dir=output_dir,
                        num_train_epochs=num_epochs,
                        per_device_train_batch_size=batch_size,
                        gradient_accumulation_steps=gradient_accumulation,
                        learning_rate=learning_rate,
                        max_seq_length=max_seq_length,
                        logging_steps=10,
                        save_steps=100,
                    )
                    
                    st.success("✅ Training completed successfully!")
            
            elif i == 4:
                # Stage 5: Save Model
                with st.spinner("Saving model..."):
                    trainer = st.session_state.trainer
                    output_dir = st.session_state.get('output_dir', './outputs/streamlit_run')
                    final_output = os.path.join(output_dir, "final_model")
                    
                    os.makedirs(final_output, exist_ok=True)
                    trainer.save_model(final_output)
                    
                    st.session_state.final_output = final_output
                    st.success(f"✅ Model saved to: `{final_output}`")
                
                # Handle mobile export if enabled
                if workflow_info.get("mobile_export", False) and st.session_state.get('enable_mobile_export', False):
                    handle_mobile_export()
        
        except Exception as e:
            logger.error(f"Error in stage {i}: {e}", exc_info=True)
            st.error(f"❌ Error in {stage}: {str(e)}")
            
            st.markdown("""
            ### 🔧 Troubleshooting
            
            **Common Issues:**
            - Insufficient GPU/CPU memory for the selected model
            - Invalid dataset name
            - Missing dependencies (check requirements.txt)
            
            **What to do:**
            - Try selecting "CPU (Quick Experiment)" workflow
            - Reduce max_samples to 50 or lower
            - Reduce batch_size to 1 or 2
            """)
            
            if st.button("🔄 Start Over"):
                st.session_state.stage = 'workflow_selection'
                st.rerun()
            
            return
    
    # Training complete
    st.session_state.training_complete = True
    st.session_state.stage = 'completed'
    st.rerun()


def initialize_trainer():
    """Initialize the appropriate trainer based on workflow."""
    workflow_info = st.session_state.workflow_info
    config = st.session_state.config
    
    model_name = st.session_state.get('model_name')
    lora_rank = st.session_state.get('lora_rank', 8)
    
    # Get LoRA config
    lora_config = config.get("lora", config.get("unsloth", {}))
    lora_alpha = lora_config.get("lora_alpha", 16)
    lora_dropout = lora_config.get("lora_dropout", 0.05)
    target_modules = lora_config.get("target_modules", ["q_proj", "v_proj"])
    
    trainer_type = workflow_info.get("trainer_type", "lora")
    model_config = config.get("model", {})
    
    # Lazy imports - load trainer modules only when needed
    if trainer_type == "qlora":
        try:
            from src.methods.qlora import QLoRATrainer
        except ImportError as e:
            st.error(f"Failed to import QLoRA trainer: {e}")
            st.info("Make sure PyTorch and other dependencies are installed: `pip install -r requirements.txt`")
            raise
        return QLoRATrainer(
            model_name=model_name,
            lora_r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            trust_remote_code=model_config.get("trust_remote_code", False),
        )
    elif trainer_type == "unsloth":
        try:
            from src.methods.unsloth import UnslothTrainer
        except ImportError as e:
            st.error(f"Failed to import Unsloth trainer: {e}")
            st.info("Make sure Unsloth and dependencies are installed: `pip install -r requirements.txt`")
            raise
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
        try:
            from src.methods.lora import LoRATrainer
        except ImportError as e:
            st.error(f"Failed to import LoRA trainer: {e}")
            st.info("Make sure PyTorch and dependencies are installed: `pip install -r requirements.txt`")
            raise
        return LoRATrainer(
            model_name=model_name,
            lora_r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=target_modules,
            trust_remote_code=model_config.get("trust_remote_code", False),
        )


def handle_mobile_export():
    """Handle mobile export for Unsloth models."""
    st.markdown("### 📱 Exporting for Mobile Deployment")
    
    try:
        with st.spinner("Converting model to GGUF format for Android/iOS..."):
            trainer = st.session_state.trainer
            output_dir = st.session_state.get('output_dir', './outputs/streamlit_run')
            quant_type = st.session_state.get('quantization_method', 'q4_k_m')
            
            mobile_output = os.path.join(output_dir, "mobile")
            os.makedirs(mobile_output, exist_ok=True)
            
            # Export to GGUF using the correct method name
            if hasattr(trainer, 'export_for_mobile'):
                trainer.export_for_mobile(
                    save_path=mobile_output,
                    export_format="gguf",
                    quantization=quant_type
                )
                
                st.session_state.mobile_output = mobile_output
                st.success(f"✅ Mobile export complete! Output: `{mobile_output}`")
            else:
                st.warning("⚠️ Mobile export not available for this trainer type.")
    
    except Exception as e:
        logger.error(f"Mobile export error: {e}", exc_info=True)
        st.error(f"⚠️ Mobile export failed: {str(e)}")
        st.info(
            "Mobile export to GGUF failed. If training completed successfully, you can still use the "
            "saved PyTorch model. Common causes of GGUF export failures include:\n"
            "- Insufficient disk space in the output directory\n"
            "- Missing or incompatible llama.cpp / GGUF dependencies\n"
            "- Invalid or unsupported quantization settings (e.g., `quantization_method`)"
        )


def show_results():
    """Display results and download options."""
    st.title("🎉 Training Complete!")
    
    workflow_info = st.session_state.workflow_info
    final_output = st.session_state.get('final_output', 'Unknown')
    
    st.success("Your model has been successfully fine-tuned and saved.")
    
    st.markdown("---")
    
    # Display output information
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📂 Output Location")
        st.code(final_output)
        
        st.markdown("### 📊 Training Configuration")
        config_summary = {
            "Workflow": st.session_state.get('workflow_name', 'Unknown'),
            "Model": st.session_state.get('model_name', 'Unknown'),
            "Dataset": st.session_state.get('dataset_name', 'Unknown'),
            "Samples": st.session_state.get('max_samples', 100),
            "Epochs": st.session_state.get('num_epochs', 3),
            "LoRA Rank": st.session_state.get('lora_rank', 8),
        }
        st.json(config_summary)
    
    with col2:
        st.markdown("### 🎯 Next Steps")
        
        st.markdown("""
        **1. Test Your Model**
        ```python
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        
        # Load base model
        base_model = AutoModelForCausalLM.from_pretrained("...")
        model = PeftModel.from_pretrained(base_model, "{}")
        tokenizer = AutoTokenizer.from_pretrained("...")
        
        # Generate
        inputs = tokenizer("Your prompt here", return_tensors="pt")
        outputs = model.generate(**inputs, max_length=100)
        print(tokenizer.decode(outputs[0]))
        ```
        
        **2. Run Benchmarks**
        ```bash
        python examples/run_benchmark.py --methods lora qlora unsloth
        ```
        
        **3. Deploy Your Model**
        - Use in production applications
        - Deploy to cloud services (HuggingFace, AWS, etc.)
        """.format(final_output))
    
    # Mobile export section
    if workflow_info.get("mobile_export", False) and st.session_state.get('mobile_output'):
        st.markdown("---")
        st.markdown("### 📱 Mobile Deployment")
        
        mobile_output = st.session_state.get('mobile_output')
        quant_type = st.session_state.get('quantization_method', 'q4_k_m')
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown(f"""
            **Mobile Package Created!**
            - **Output**: `{mobile_output}`
            - **Quantization**: {quant_type}
            - **Format**: GGUF (llama.cpp compatible)
            """)
        
        with col2:
            st.markdown("""
            **Deployment Options:**
            
            **For Android:**
            1. Use with llama.cpp or Ollama
            2. Follow: [Android Guide](https://docs.unsloth.ai/new/deploy-llms-phone)
            
            **For iOS:**
            1. Use llama.cpp iOS bindings
            2. Follow: [iOS Guide](https://docs.unsloth.ai/new/deploy-llms-phone)
            """)
        
        st.markdown("""
        **Testing Locally with Ollama:**
        ```bash
        # Install Ollama
        ollama create my-model -f {}/Modelfile
        
        # Run inference
        ollama run my-model "Hello, how are you?"
        ```
        """.format(mobile_output))
    
    st.markdown("---")
    
    # Action buttons
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("🔄 Train Another Model", use_container_width=True, type="primary"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
    
    with col2:
        if st.button("📖 View Documentation", use_container_width=True):
            st.markdown("""
            ### 📚 Additional Resources
            - [Getting Started Guide](docs/getting_started.md)
            - [Method Comparison](docs/method_comparison.md)
            - [Mobile Deployment Guide](docs/MOBILE_DEPLOYMENT.md)
            - [FAQ & Troubleshooting](docs/faq.md)
            """)


def show_documentation():
    """Display documentation viewer."""
    st.title("📚 Documentation")
    
    docs_dir = Path("docs")
    if not docs_dir.exists():
        st.error("Documentation directory not found.")
        if st.button("🔙 Back to Home"):
            st.session_state.stage = 'workflow_selection'
            st.rerun()
        return
        
    # List markdown files
    docs = sorted(list(docs_dir.glob("*.md")))
    doc_names = [d.name for d in docs]
    
    # Add README.md from root
    if Path("README.md").exists():
        doc_names.insert(0, "README.md")
        docs.insert(0, Path("README.md"))
    
    # Layout
    col1, col2 = st.columns([1, 3])
    
    with col1:
        st.markdown("### 📑 Select Page")
        selected_doc_name = st.radio("Select Document", doc_names, label_visibility="collapsed")
        
        st.markdown("---")
        if st.button("🔙 Back to Home", use_container_width=True):
            st.session_state.stage = 'workflow_selection'
            st.rerun()
            
    selected_doc = docs[doc_names.index(selected_doc_name)]
    
    with col2:
        try:
            with open(selected_doc, "r", encoding="utf-8") as f:
                content = f.read()
            
            # Fix relative links in markdown to work in viewer
            # This is a simple heuristic; for robust link handling, more parsing is needed
            # But for viewing docs, just rendering is usually enough.
            st.markdown(content)
        except Exception as e:
            st.error(f"Error reading file: {e}")


def show_help_panel():
    """Display help information panel."""
    if st.session_state.get('show_help', False):
        with st.expander("📖 Help & Information", expanded=True):
            st.markdown("""
            # 📖 Help & Information
            
            ## 🎯 Quick Guide
            
            ### 1. Select Workflow
            Choose from LoRA, QLoRA, Unsloth, or CPU training based on your needs:
            - **LoRA**: Standard training, good balance
            - **QLoRA**: 4-bit quantized, 80% less memory
            - **Unsloth**: 2-5x faster, mobile export
            - **CPU**: Quick experiment for learning
            
            ### 2. Configure Settings
            Adjust parameters using interactive widgets:
            - **Model**: Select pre-trained base model
            - **Dataset**: Choose training dataset
            - **Training Params**: Epochs, batch size, learning rate
            - **LoRA Rank**: Adaptation capacity (4-64)
            
            ### 3. Preview Dataset
            View sample data and statistics before training
            
            ### 4. Start Training
            Monitor progress through 5 stages:
            1. Loading Dataset
            2. Loading Model
            3. Setup LoRA
            4. Training
            5. Saving Model
            
            ### 5. Download Results
            Export trained model and optional mobile GGUF package
            
            ## 🔑 Key Concepts
            
            **LoRA Rank**: Controls adaptation capacity
            - Low (4-8): Fast, simple tasks
            - Medium (16-32): Balanced, recommended
            - High (64+): Maximum adaptation
            
            **Learning Rate**: Speed of adaptation
            - Too low: Slow training
            - Too high: Unstable
            - Sweet spot: 1e-4 to 5e-4
            
            **Epochs**: Complete passes through data
            - 1-3: Quick adaptation
            - 5-10: Better learning, overfitting risk
            
            **Batch Size**: Samples processed together
            - Small (1-4): Less memory
            - Large (8-16): Faster, more stable
            
            ## 💡 Tips
            
            - Start with **CPU Quick Experiment** to learn
            - Use **50-100 samples** for quick tests
            - **Unsloth** is fastest for production
            - Enable **mobile export** for deployment
            - Monitor training loss to detect overfitting
            
            ## 🆘 Troubleshooting
            
            **Out of Memory?**
            - Reduce batch size to 1-2
            - Reduce max_samples to 50
            - Use CPU or QLoRA workflow
            
            **Training Too Slow?**
            - Try Unsloth workflow (2-5x faster)
            - Reduce max_samples
            - Use GPU if available
            
            **Poor Quality?**
            - Increase LoRA rank
            - Train for more epochs
            - Use more training samples
            
            For more help, check the [documentation](docs/) or [open an issue](https://github.com/ajay-sai/VSML_Fine_Tuning/issues).
            """)


def main():
    """Main application entry point."""
    # Initialize session state
    initialize_session_state()
    
    # Show sidebar
    show_sidebar()
    
    # Show help panel if requested
    show_help_panel()
    
    # Route to appropriate page based on stage
    stage = st.session_state.stage
    
    if stage == 'workflow_selection':
        show_workflow_selection()
    elif stage == 'configuration':
        show_configuration()
    elif stage == 'training':
        show_training()
    elif stage == 'completed':
        show_results()
    elif stage == 'documentation':
        show_documentation()
    else:
        st.error(f"Unknown stage: {stage}")


if __name__ == "__main__":
    main()
