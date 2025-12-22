# Streamlit UI Complete Guide

## Introduction

The VSML Fine-Tuning Streamlit UI is a comprehensive web-based interface for fine-tuning small language models. This guide covers all features, advanced usage, and best practices.

## Architecture

### Multi-Page Design

The UI follows a clear progression through stages:

1. **Workflow Selection** - Choose your training approach
2. **Configuration** - Set parameters with visual controls
3. **Training** - Monitor live progress
4. **Results** - Download artifacts and view next steps

### Session State Management

The application uses Streamlit's session state to maintain:
- Current stage/page
- Configuration settings
- Training progress
- Trained model references

## Detailed Features

### 1. Workflow Selection Page

Four pre-configured workflows optimized for different use cases:

#### Standard LoRA Training 🎯
- **Best for**: Learning, experimentation, balanced performance
- **Memory**: ~8GB GPU RAM
- **Speed**: Moderate
- **Features**: Standard LoRA adapters
- **Models**: TinyLlama, Phi-2, SmolLM2

#### Efficient QLoRA Training 💾
- **Best for**: Limited hardware, larger models
- **Memory**: ~4GB GPU RAM (80% reduction)
- **Speed**: Moderate to slow
- **Features**: 4-bit quantization
- **Models**: TinyLlama, Phi-2, Mistral-7B, Llama-2-7B

#### Unsloth Mobile-Ready Training 🚀
- **Best for**: Production, mobile deployment
- **Memory**: ~2-4GB GPU RAM
- **Speed**: Very fast (2-5x speedup)
- **Features**: Optimized kernels, GGUF export
- **Models**: Unsloth-optimized versions

#### CPU Quick Experiment ⚡
- **Best for**: Learning workflow, no GPU access
- **Memory**: ~2GB RAM
- **Speed**: Fast for small models (~1 min)
- **Features**: CPU-friendly
- **Models**: SmolLM2-135M, SmolLM2-360M

### 2. Configuration Page

#### Tabbed Interface

**⚙️ Basic Config Tab**

Essential settings for quick configuration:

- **Base Model Selection**
  - Dropdown with workflow-appropriate models
  - Tooltips explain each model's characteristics
  - Automatic validation of model availability

- **Training Dataset**
  - Three popular instruction datasets:
    - Alpaca: General instruction following
    - Dolly: Diverse instruction types
    - OpenAssistant: Conversational data
  - Friendly names with descriptions

- **Training Parameters**
  - Max Training Samples: Slider (10-1000)
  - LoRA Rank: Slider (4-64, step 4)
  - Training Epochs: Slider (1-10)
  - Batch Size: Slider (1-16)

**🔧 Advanced Tab**

Fine-grained control for power users:

- **Learning Rate**: Numeric input (1e-5 to 5e-4)
  - Default: 2e-4 (recommended for LoRA)
  - Adjustable for specific tasks

- **Gradient Accumulation Steps**: Number input (1-16)
  - Simulates larger batch sizes
  - Useful for memory-constrained scenarios

- **Max Sequence Length**: Number input (128-2048)
  - Token length for training sequences
  - Higher = more context but slower

- **Output Directory**: Text input
  - Customize where models are saved
  - Default: `./outputs/streamlit_run`

**Mobile Export (Unsloth only)**:
- Enable/disable toggle
- Quantization method selector:
  - q4_k_m: Recommended balance
  - q5_k_m: Higher quality
  - q8_0: Best quality
  - f16: No quantization

**📊 Dataset Preview Tab**

Interactive dataset exploration:

- **Statistics Display**:
  - Preview samples count
  - Training samples count
  - Dataset source identifier

- **Sample Data Table**:
  - Truncated view of instruction, input, output
  - Scrollable, sortable pandas DataFrame
  - First 5 samples loaded for quick preview

- **Full Sample Viewer**:
  - Expandable JSON view
  - Complete first sample with all fields
  - Useful for understanding data structure

**📝 Summary Tab**

Configuration review and export:

- **Configuration Summary Table**:
  - All settings in a clean DataFrame
  - Easy to review before training
  - Includes workflow, model, dataset, all parameters

- **Export Options**:
  - Download as YAML
  - Download as JSON
  - Useful for sharing or version control

### 3. Training Page

Real-time progress monitoring with 5 distinct stages:

#### Stage Progression

1. **📁 Loading Dataset**
   - Loads dataset from HuggingFace
   - Applies instruction formatting
   - Shows sample count on completion

2. **🤖 Loading Model**
   - Initializes appropriate trainer (LoRA/QLoRA/Unsloth)
   - Loads base model and tokenizer
   - Confirms successful loading

3. **⚙️ Setup LoRA**
   - Applies LoRA configuration
   - Sets up trainable parameters
   - Confirms adapter application

4. **🏋️ Training**
   - Displays progress information
   - Shows estimated time
   - Executes training loop
   - Note: Currently blocks UI (async planned) — TODO: Implement non-blocking/async training loop in `streamlit_app.py` (around line 621) and track progress in GitHub issues for future enhancement.

5. **💾 Saving Model**
   - Saves fine-tuned model to disk
   - Shows output path
   - Handles mobile export if enabled

#### Progress Indicators

- Progress bar showing stage completion (0-100%)
- Status text describing current operation
- Success/error messages for each stage
- Spinners during long-running operations

#### Error Handling

Comprehensive error management:

- Displays error messages with context
- Suggests common solutions:
  - Memory issues → reduce batch size/samples
  - Dataset errors → try different dataset
  - Model errors → verify model name
- "Start Over" button to retry

### 4. Results Page

Post-training information and actions:

#### Output Information

- **File Location**: Full path to saved model
- **Configuration Summary**: JSON display of settings
- **Training Metrics**: Key parameters used

#### Next Steps Section

**Code Examples**:
- Model loading snippet
- Inference example
- Ready-to-use Python code

**Benchmarking**:
- Command to compare methods
- Performance evaluation suggestions

**Deployment Options**:
- Production deployment
- Cloud services integration
- Mobile deployment (if applicable)

#### Mobile Deployment Section (Unsloth)

When mobile export is enabled:

- **Package Information**:
  - Output directory path
  - Quantization method used
  - Format details (GGUF)

- **Deployment Guides**:
  - Android deployment steps
  - iOS deployment steps
  - Links to detailed documentation

- **Local Testing**:
  - Ollama integration commands
  - Quick testing instructions

#### Action Buttons

- **Train Another Model**: Reset and start over
- **View Documentation**: Access help resources

## Sidebar Features

### Status Indicator

Shows current stage with visual cues:
- 👉 Workflow selection needed
- ✅ Workflow selected
- ⚙️ Training in progress
- 🎉 Training complete

### Quick Actions

- **🔄 Start Over**: Reset all session state
- **📖 Help & Info**: Toggle help panel

### Documentation Links

Quick access to:
- Getting Started
- Method Comparison
- Configuration Guide
- Mobile Deployment
- FAQ

### Tips Section

Context-sensitive tips for success:
- Start with CPU for learning
- Use 50-100 samples for tests
- Unsloth is fastest for production
- Enable mobile export for deployment

## Help Panel

Expandable comprehensive help available from any page:

### Sections

1. **Quick Guide**: Step-by-step instructions
2. **Key Concepts**: LoRA rank, learning rate, epochs, batch size
3. **Tips**: Best practices
4. **Troubleshooting**: Common issues and solutions

### Educational Content

- Explains parameters in plain language
- Provides ranges and recommendations
- Links to detailed documentation

## Advanced Usage

### Configuration Export/Import

**Export**:
1. Configure your settings
2. Go to Summary tab
3. Click "Download Config (YAML)" or "Download Config (JSON)"
4. Save the file for later use

**Import** (Manual):
1. Open your saved config
2. Manually set parameters in the UI to match
3. Or modify YAML configs in `configs/` directory

### Batch Training

For multiple training runs:

1. Export each configuration
2. Use CLI tools with exported configs:
   ```bash
   python examples/train_lora.py --config my_config.yaml
   ```
3. Or restart UI for each run

### Custom Models

To use models not in dropdowns:

1. Modify `MODEL_OPTIONS` in `streamlit_app.py`
2. Add your model identifier
3. Restart the UI
4. Select from updated dropdown

### Custom Datasets

To add datasets:

1. Update `DATASET_OPTIONS` in `streamlit_app.py`
2. Ensure dataset follows instruction format
3. Restart the UI

## Performance Optimization

### Memory Management

**Low Memory (<8GB GPU)**:
- Use QLoRA workflow
- Set batch_size to 1-2
- Enable gradient accumulation (4-8)
- Reduce max_seq_length to 256-512
- Limit max_samples to 100-500

**Moderate Memory (8-16GB GPU)**:
- Use LoRA or Unsloth
- Batch_size 4-8
- Standard max_seq_length (512)
- Full dataset if small (<10k samples)

**High Memory (>16GB GPU)**:
- Use Unsloth for speed
- Batch_size 8-16
- Longer sequences (1024-2048)
- Large datasets supported

### Speed Optimization

**Fastest Training**:
1. Use Unsloth workflow (2-5x speedup)
2. Reduce max_samples for testing
3. Lower LoRA rank (8 instead of 16)
4. Shorter max_seq_length

**Quality vs Speed**:
- Quick test: 50 samples, 1 epoch, rank 8
- Balanced: 1000 samples, 3 epochs, rank 16
- Best quality: Full dataset, 5 epochs, rank 32

## Best Practices

### For Learning

1. Start with CPU workflow
2. Use minimal samples (50)
3. Single epoch
4. Observe each stage
5. Check dataset preview
6. Review help panel

### For Development

1. Quick tests with small samples
2. Iterate on hyperparameters
3. Export configurations
4. Use consistent seeds
5. Monitor training logs

### For Production

1. Use Unsloth for efficiency
2. Full or large dataset
3. Multiple epochs (3-5)
4. Optimal LoRA rank (16-32)
5. Enable mobile export if needed
6. Document configuration
7. Version control configs

## Troubleshooting

### Common Issues

**UI Won't Load**:
```bash
# Check Streamlit installation
python -c "import streamlit; print(streamlit.__version__)"

# Reinstall if needed
pip install -r requirements.txt
```

**Port Already in Use**:
```bash
# Use different port
./launch_ui.sh --port 8502
# Or
streamlit run streamlit_app.py --server.port 8502
```

**Import Errors**:
```bash
# Install dependencies
pip install -r requirements.txt

# Check Python version (3.8+ required)
python --version
```

**Training Hangs**:
- Reduce batch_size
- Check GPU availability
- Monitor system resources
- Try CPU workflow for testing

**Out of Memory**:
- Reduce max_samples
- Lower batch_size to 1
- Use QLoRA (4-bit)
- Reduce max_seq_length
- Close other applications

**Dataset Loading Fails**:
- Check internet connection
- Verify HuggingFace access
- Try different dataset
- Check dataset name spelling

**Model Loading Fails**:
- Verify model name
- Check HuggingFace access
- Try smaller model
- Check available memory

## Comparison with CLI

### When to Use UI

- Learning the workflow
- Quick experiments
- Visual configuration preferred
- Dataset preview needed
- Interactive feedback desired

### When to Use CLI

- Batch training
- Automated workflows
- Custom scripts
- Integration with pipelines
- Remote/headless training

### Hybrid Approach

1. Use UI to configure and test
2. Export configuration
3. Use CLI for production runs
4. Use UI for results analysis

## Future Enhancements

Planned features:

- Asynchronous training (non-blocking UI)
- Real-time metrics streaming
- Training loss plots
- Model comparison interface
- Custom dataset upload
- Checkpoint management
- Fine-grained progress tracking
- Experiment tracking integration
- Multi-GPU support indicator

## Additional Resources

- [Quick Start Guide](STREAMLIT_QUICKSTART.md)
- [Method Comparison](method_comparison.md)
- [Configuration Guide](configuration.md)
- [Mobile Deployment](MOBILE_DEPLOYMENT.md)
- [FAQ](faq.md)
- [GitHub Repository](https://github.com/ajay-sai/VSML_Fine_Tuning)

## Support

For issues or questions:

1. Check this guide and FAQ
2. Review example configurations
3. Check GitHub Issues
4. Open a new issue with:
   - Streamlit version
   - Python version
   - Error messages
   - Configuration used
   - System specs

---

**Happy Fine-Tuning with Streamlit! 🎓**
