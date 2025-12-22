# Chainlit Interactive UI for VSML Fine-Tuning

A modern, dropdown-based interactive web interface for learning and experimenting with LLM fine-tuning methods.

## Features

- 🎯 **Guided Workflows**: Choose from curated training workflows (LoRA, QLoRA, Unsloth, CPU)
- 📝 **Interactive Configuration**: Dropdown menus, sliders, and switches for all settings
- 🎓 **Educational Content**: Built-in tooltips and explanations for all parameters
- 🚀 **Real-time Training**: Monitor progress through 5 clear training stages
- 📱 **Mobile Export**: Export Unsloth models to GGUF for Android/iOS deployment
- 🔍 **Multiple Methods**: Support for LoRA, QLoRA, and Unsloth fine-tuning

## Quick Start

### 1. Install Dependencies

Make sure you have all requirements installed:

```bash
pip install -r requirements.txt
```

This will install Chainlit along with all the fine-tuning dependencies.

### 2. Run the Application

Start the Chainlit server:

```bash
chainlit run chainlit_app.py
```

Or use the convenience scripts:

```bash
# Unix/Linux/Mac
./launch_ui.sh

# Windows
launch_ui.bat
```

This will open a web browser with the interactive UI at `http://localhost:8000`.

### 3. Use the Interface

Once the app is running:

1. **Select a Workflow** - Click one of the workflow buttons:
   - Standard LoRA Training
   - Efficient QLoRA Training
   - Unsloth Mobile-Ready Training
   - CPU (Quick Experiment)

2. **Configure Settings** - Use the interactive settings panel:
   - Model selection (dropdown)
   - Dataset selection (dropdown)
   - Training parameters (sliders)
   - Mobile export options (switches, Unsloth only)

3. **Start Training** - Click "▶️ Start Training" and monitor the 5 stages:
   - 📁 Loading Dataset
   - 🤖 Loading Model
   - ⚙️ Setting up LoRA
   - 🏋️ Training
   - 💾 Saving Model

4. **Review Results** - View training completion summary and next steps

## Workflow Options

### Standard LoRA Training
**Best for:** Learning, quick experiments, general fine-tuning

Parameter-efficient fine-tuning using LoRA adapters. Trains only 0.1-1% of model parameters while maintaining quality.

**Recommended Settings:**
- Max Samples: 100-500
- LoRA Rank: 8-16
- Epochs: 3-5
- Batch Size: 4-8

### Efficient QLoRA Training
**Best for:** Limited GPU memory, larger models

4-bit quantized LoRA with 80% less memory usage. Enables fine-tuning of 7B+ models on consumer GPUs.

**Recommended Settings:**
- Max Samples: 100-1000
- LoRA Rank: 8-16
- Epochs: 3-5
- Batch Size: 2-4 (due to memory efficiency)

### Unsloth Mobile-Ready Training
**Best for:** Production use, mobile deployment, fast iteration

2-5x faster training with optimized kernels and 80% less memory. Includes mobile export to GGUF for Android/iOS.

**Recommended Settings:**
- Max Samples: 100-1000
- LoRA Rank: 16-32
- Epochs: 1-3 (faster convergence)
- Batch Size: 2-4
- Mobile Export: Enabled with q4_k_m quantization

**Mobile Export Options:**
- `q4_k_m`: Recommended (small size, good quality)
- `q5_k_m`: Higher quality, larger size
- `q8_0`: Best quality, 2x size
- `f16`: No quantization, largest size

### CPU (Quick Experiment)
**Best for:** Learning without GPU, quick workflow tests

Fast CPU-friendly training with SmolLM2-135M (~1 minute). Perfect for understanding the training flow.

**Recommended Settings:**
- Max Samples: 50-100
- LoRA Rank: 4-8
- Epochs: 1-2
- Batch Size: 1-2

## Configuration Examples

### Quick CPU Learning
```
1. Click "CPU (Quick Experiment)"
2. Set max_samples to 50
3. Set num_epochs to 1
4. Click "▶️ Start Training"
```
Training completes in ~1 minute on CPU.

### Standard LoRA Training
```
1. Click "Standard LoRA Training"
2. Select model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
3. Select dataset: Alpaca (Instruction Following)
4. Set max_samples to 100
5. Set lora_rank to 16
6. Set num_epochs to 3
7. Click "▶️ Start Training"
```

### Unsloth with Mobile Export
```
1. Click "Unsloth Mobile-Ready Training"
2. Select model: unsloth/tinyllama-bnb-4bit
3. Set max_samples to 100
4. Set lora_rank to 16
5. Enable "📱 Enable Mobile Export (GGUF)"
6. Select quantization: q4_k_m (Recommended)
7. Click "▶️ Start Training"
```

After training, you'll get a GGUF file ready for mobile deployment.

## Interactive Features

### Settings Panel
The settings panel (gear icon) provides real-time configuration:
- **Dropdowns**: Model and dataset selection
- **Sliders**: Numeric parameters (samples, rank, epochs, batch size, learning rate)
- **Switches**: Boolean options (mobile export)
- **Tooltips**: Hover over any setting for detailed explanations

### Action Buttons
- **Workflow Buttons**: Select your training approach
- **▶️ Start Training**: Begin training with current configuration
- **🔄 Start New Training**: Restart the workflow after completion

### Chat Commands
While the UI is primarily dropdown-based, you can still use chat commands:
- `help` - Show available commands
- `info` - Learn about fine-tuning methods
- `status` - Check current training status
- `restart` - Start over with a new workflow

## Training Progress

Training is divided into 5 clear stages:

1. **📁 Loading Dataset** - Downloads and prepares training data
2. **🤖 Loading Model** - Loads base model and tokenizer
3. **⚙️ Setting up LoRA** - Configures adapter layers
4. **🏋️ Training** - Fine-tunes the model (this takes the most time)
5. **💾 Saving Model** - Saves the fine-tuned model and adapters

Each stage provides visual feedback and completion confirmation.

## Mobile Deployment (Unsloth Only)

After training with Unsloth and mobile export enabled:

### For Android:
1. Use the exported GGUF file with llama.cpp or Ollama
2. Follow: [Android Deployment Guide](https://docs.unsloth.ai/new/deploy-llms-phone)

### For iOS:
1. Use the GGUF file with llama.cpp iOS bindings
2. Follow: [iOS Deployment Guide](https://docs.unsloth.ai/new/deploy-llms-phone)

### Testing Locally:
```bash
# Install Ollama
ollama create my-model -f ./outputs/unsloth/mobile/Modelfile

# Run inference
ollama run my-model "Hello, how are you?"
```

See [Mobile Deployment Guide](MOBILE_DEPLOYMENT.md) for detailed instructions.

## Tips for Success

### Start Small
- Use "CPU (Quick Experiment)" to learn the workflow
- Set max_samples to 50-100 for quick tests
- Start with LoRA rank of 4-8, then increase

### Optimize for Your Hardware
- **Limited GPU Memory**: Use QLoRA or reduce batch_size
- **Fast Iteration**: Use Unsloth workflow
- **CPU Only**: Use CPU workflow with small models

### Adjust Parameters
- **Higher Quality**: Increase LoRA rank (8→16→32)
- **Faster Training**: Reduce max_samples and epochs
- **Better Convergence**: Adjust learning_rate (try 1e-4 to 3e-4)

### Monitor Training
- Watch for training completion messages
- Check output directory for logs and checkpoints
- Review the training summary after completion

## Troubleshooting

### Out of Memory Errors
- Reduce batch_size to 1 or 2
- Switch to QLoRA or CPU workflow
- Reduce max_samples
- Choose a smaller model

### Slow Training
- Use Unsloth workflow (2-5x faster)
- Reduce max_samples
- Reduce num_epochs
- Increase batch_size (if memory allows)

### Configuration Issues
- Click "🔄 Start New Training" to restart
- Type `help` in chat for available commands
- Check that all config files exist in `configs/` directory

### Import Errors
Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

## Advanced Usage

### Custom Models
Add your own model to the dropdown options by editing `MODEL_OPTIONS` in `chainlit_app.py`.

### Custom Datasets
Add datasets to `DATASET_OPTIONS` - they must be available via:
- Hugging Face datasets hub
- Local directory (see DatasetLoader documentation)

### Custom Workflows
Create new workflow entries in `WORKFLOWS` dict with:
- Config file path
- Description
- Trainer type
- Mobile export capability

## Educational Resources

### Learning About Methods
Type `info` in chat to read detailed explanations of:
- LoRA (Low-Rank Adaptation)
- QLoRA (Quantized LoRA)
- Unsloth (Optimized Training)
- Key concepts (rank, learning rate, epochs, batch size)

### Understanding Parameters
Hover over any setting for tooltips explaining:
- What the parameter does
- Typical value ranges
- Impact on training

### Documentation Links
- [VSML Fine-Tuning GitHub](https://github.com/ajay-sai/VSML_Fine_Tuning)
- [Mobile Deployment Guide](MOBILE_DEPLOYMENT.md)
- [Method Comparison](method_comparison.md)
- [Configuration Guide](configuration.md)

## Accessibility

The UI follows WCAG 2.1 AA guidelines:
- Clear visual hierarchy with sections and headings
- Descriptive button labels and tooltips
- Keyboard navigation support (via Chainlit)
- Dark/light mode support (via Chainlit themes)
- Responsive design for different screen sizes

## Contributing

Found a bug or have a suggestion? Please:
1. Check existing issues on GitHub
2. Open a new issue with details
3. Or submit a pull request

See [CONTRIBUTING.md](../CONTRIBUTING.md) for guidelines.

## What's Next?

After successfully training a model:
1. **Test Your Model** - Load and generate with your fine-tuned model
2. **Benchmark** - Compare different methods and configurations
3. **Deploy** - Use in production or on mobile devices
4. **Iterate** - Try different settings to improve quality

Click "🔄 Start New Training" to begin another training run!

## Educational Features

### Parameter Tooltips

When you edit a parameter, the UI provides educational tooltips explaining:
- What the parameter does
- Typical values and ranges
- Trade-offs to consider

### Method Information

Type `info` to learn about:
- LoRA (Low-Rank Adaptation)
- QLoRA (Quantized LoRA)
- DPO (Direct Preference Optimization)
- Key concepts like rank, learning rate, and batch size

### Training Stages

The UI visualizes each stage of training:
1. 📁 Loading Dataset
2. 🤖 Loading Model
3. ⚙️ Setting up LoRA/QLoRA
4. 🏋️ Training
5. 💾 Saving Model

## Customization

### Adding New Configurations

To add new preset configurations:

1. Create a new YAML file in the `configs/` directory
2. Add it to the `AVAILABLE_CONFIGS` dictionary in `chainlit_app.py`:

```python
AVAILABLE_CONFIGS = {
    "Your Config Name": "configs/your_config.yaml",
    # ... other configs
}
```

### Adding Tooltips

To add educational tooltips for new parameters:

1. Update the `TOOLTIPS` dictionary in `chainlit_app.py`:

```python
TOOLTIPS = {
    "your_parameter": "Explanation of what this parameter does and typical values.",
    # ... other tooltips
}
```

## Troubleshooting

### Port Already in Use

If port 8000 is already in use, specify a different port:

```bash
chainlit run chainlit_app.py --port 8080
```

### Training Errors

Common issues and solutions:

1. **Out of Memory**: Reduce `max_samples`, `per_device_train_batch_size`, or use CPU config
2. **Model Not Found**: Check your internet connection and model name
3. **Dataset Loading Fails**: Verify dataset name and your Hugging Face access

### Dependencies

If you encounter import errors:

```bash
# Reinstall all dependencies
pip install -r requirements.txt

# Or install Chainlit separately
pip install chainlit
```

## Development

### Running in Development Mode

For development with auto-reload:

```bash
chainlit run chainlit_app.py --watch
```

### Testing

The Chainlit app integrates with the existing test suite. Run tests with:

```bash
pytest tests/
```

### Customizing the UI

You can customize the Chainlit UI appearance by editing `.chainlit/config.toml`.

Key settings:
- `UI.name` - Application name
- `UI.theme` - Color scheme
- `UI.github` - GitHub repository link

## Architecture

The Chainlit app is built on top of the existing VSML Fine-Tuning framework:

```
chainlit_app.py (UI Layer)
    ↓
src/methods/ (Training Logic)
    ↓
src/data/ (Dataset Handling)
    ↓
src/utils/ (Configuration & Logging)
```

The app maintains backward compatibility with CLI workflows and doesn't modify core training logic.

## Resources

- [Chainlit Documentation](https://docs.chainlit.io/)
- [VSML Fine-Tuning Repository](https://github.com/ajay-sai/VSML_Fine_Tuning)
- [LoRA Paper](https://arxiv.org/abs/2106.09685)
- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [DPO Paper](https://arxiv.org/abs/2305.18290)

## Contributing

Contributions are welcome! Areas for improvement:

- Enhanced real-time progress tracking
- Model testing interface after training
- Metrics visualization (loss curves, perplexity graphs)
- Comparison tools for different configurations
- Export trained model functionality

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
