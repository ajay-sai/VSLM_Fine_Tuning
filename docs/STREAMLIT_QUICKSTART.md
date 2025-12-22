# Streamlit UI Quick Start Guide

## Overview

The VSML Fine-Tuning Streamlit UI provides an intuitive, multi-page interface for fine-tuning small language models. This guide will help you get started quickly.

## Features

- 🎯 **Visual Workflow Selection**: Choose from 4 curated training workflows
- 📝 **Interactive Configuration**: Sliders, dropdowns, and forms for all parameters
- 📊 **Dataset Preview**: View sample data before training
- 🏋️ **Live Training Progress**: Real-time monitoring with progress bars
- 📱 **Mobile Export**: Built-in GGUF export for Unsloth models
- 💾 **Download Options**: Export configs and trained models
- 📖 **Educational Content**: Tooltips and help panels throughout

## Quick Start

### 1. Launch the UI

```bash
# Unix/Linux/Mac
./launch_ui.sh

# Windows
launch_ui.bat

# Or directly
streamlit run streamlit_app.py
```

The UI will open in your browser at `http://localhost:8501`

### 2. Select a Workflow

On the main page, you'll see 4 workflow options:

- **🎯 Standard LoRA Training**: Good for learning and experimenting
- **💾 Efficient QLoRA Training**: 80% less memory usage
- **🚀 Unsloth Mobile-Ready Training**: 2-5x faster with mobile export
- **⚡ CPU (Quick Experiment)**: Perfect for learning (~1 minute)

**Recommendation**: Start with "CPU (Quick Experiment)" to learn the workflow.

Click on any workflow card to proceed.

### 3. Configure Your Training

After selecting a workflow, you'll see a tabbed configuration interface:

#### ⚙️ Basic Config Tab

- **Base Model**: Select the pre-trained model to fine-tune
- **Training Dataset**: Choose from Alpaca, Dolly, or OpenAssistant
- **Max Training Samples**: Limit dataset size (50-100 for quick tests)
- **LoRA Rank**: Adaptation capacity (8-16 recommended)
- **Training Epochs**: Number of training passes (1-3 for quick tests)
- **Batch Size**: Samples processed together (1-4 for limited memory)

#### 🔧 Advanced Tab

- **Learning Rate**: Speed of adaptation (default: 2e-4)
- **Gradient Accumulation**: Simulate larger batch size
- **Max Sequence Length**: Token length for training
- **Output Directory**: Where to save the model
- **Mobile Export** (Unsloth only): Enable GGUF export

#### 📊 Dataset Preview Tab

- View sample data from your selected dataset
- See statistics: number of samples, dataset source
- Expand to view full sample details

#### 📝 Summary Tab

- Review all your configuration settings
- Download configuration as YAML or JSON

### 4. Start Training

Once you've configured your settings:

1. Review your configuration in the Summary tab
2. Click the **"▶️ Start Training"** button
3. Monitor progress through 5 stages:
   - 📁 Loading Dataset
   - 🤖 Loading Model
   - ⚙️ Setup LoRA
   - 🏋️ Training
   - 💾 Saving Model

Training progress is displayed with status messages and progress bars.

### 5. View Results

After training completes, you'll see:

- **Output Location**: Where your model was saved
- **Configuration Summary**: Review your settings
- **Next Steps**: Code snippets for using your model
- **Mobile Export** (if enabled): Download GGUF package

You can:
- Download your training configuration
- View code examples for model inference
- Start a new training run
- Access documentation

## Tips for Success

### For Beginners

1. **Start small**: Use "CPU (Quick Experiment)" first
2. **Limit samples**: Set max_samples to 50-100 for quick tests
3. **Use defaults**: The default settings are well-tuned
4. **Preview data**: Always check the Dataset Preview tab

### For Production

1. **Use Unsloth**: 2-5x faster training
2. **Increase samples**: Use 1000+ samples for better quality
3. **Tune LoRA rank**: Higher rank (16-32) for complex tasks
4. **Enable mobile export**: Deploy to Android/iOS

### Memory Management

If you run out of memory:
- Reduce **batch size** to 1-2
- Reduce **max samples** to 50
- Use **CPU workflow** or **QLoRA** (4-bit quantization)
- Reduce **max sequence length** to 256

## Common Workflows

### Quick Experiment (Learning)

```
Workflow: CPU (Quick Experiment)
Model: SmolLM2-135M
Dataset: Alpaca
Max Samples: 50
Epochs: 1
Batch Size: 1
Time: ~1 minute
```

### Standard Training (GPU)

```
Workflow: Standard LoRA
Model: TinyLlama-1.1B
Dataset: Alpaca
Max Samples: 1000
Epochs: 3
LoRA Rank: 16
Batch Size: 4
Time: ~15 minutes
```

### Production (Fast & Mobile)

```
Workflow: Unsloth Mobile-Ready
Model: unsloth/tinyllama-bnb-4bit
Dataset: Alpaca
Max Samples: 1000
Epochs: 3
LoRA Rank: 16
Mobile Export: Enabled
Quantization: q4_k_m
Time: ~5 minutes
```

## Troubleshooting

### UI Won't Start

```bash
# Install/update dependencies
pip install -r requirements.txt

# Check Streamlit is installed
python -c "import streamlit; print(streamlit.__version__)"
```

### Training Fails

**Out of Memory**:
- Reduce batch_size to 1
- Reduce max_samples to 50
- Switch to CPU or QLoRA workflow

**Dataset Loading Error**:
- Check internet connection
- Try a different dataset
- Reduce max_samples

**Model Loading Error**:
- Check Hugging Face access
- Verify model name is correct
- Try a smaller model (SmolLM2-135M)

### Slow Training

- Switch to Unsloth workflow (2-5x faster)
- Reduce max_samples for testing
- Use GPU if available
- Reduce max_sequence_length

## Next Steps

After completing your first training:

1. **Test Your Model**: Use the code snippets in the Results page
2. **Run Benchmarks**: Compare different methods
   ```bash
   python examples/run_benchmark.py --methods lora qlora unsloth
   ```
3. **Explore Documentation**: Check docs/ for detailed guides
4. **Deploy**: Use mobile export or cloud deployment

## Getting Help

- 📖 **Help Panel**: Click "📖 Help & Info" in the sidebar
- 📚 **Full Guide**: See [STREAMLIT_UI.md](STREAMLIT_UI.md)
- 🐛 **Issues**: [GitHub Issues](https://github.com/ajay-sai/VSML_Fine_Tuning/issues)
- 📝 **FAQ**: [FAQ.md](faq.md)

## Additional Resources

- [Method Comparison](method_comparison.md) - Detailed comparison of techniques
- [Configuration Guide](configuration.md) - Advanced configuration options
- [Mobile Deployment](MOBILE_DEPLOYMENT.md) - Deploy to Android/iOS
- [Reproducibility Checklist](reproducibility.md) - Ensure reproducible results

---

**Happy Fine-Tuning! 🎓**
