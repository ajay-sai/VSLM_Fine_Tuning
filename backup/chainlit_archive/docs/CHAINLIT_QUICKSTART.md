# Chainlit UI Quick Start Guide

Get started with the VSML Fine-Tuning modern interactive UI in 5 minutes!

## Installation

1. **Install dependencies** (if not already done):
   ```bash
   pip install -r requirements.txt
   ```
   This installs Chainlit along with all fine-tuning libraries.

2. **Verify installation**:
   ```bash
   python -c "import chainlit; print('Chainlit installed successfully!')"
   ```

## Launch the UI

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

The UI will automatically open in your browser at `http://localhost:8000`.

## Your First Training Run

Follow these steps for a quick CPU-friendly training experiment:

### Step 1: Choose a Workflow

When the UI opens, you'll see 4 workflow buttons:
- **Standard LoRA Training** - Classic parameter-efficient fine-tuning
- **Efficient QLoRA Training** - 80% less memory usage
- **Unsloth Mobile-Ready Training** - 2-5x faster with mobile export
- **CPU (Quick Experiment)** - No GPU required, perfect for learning

**Click:** "CPU (Quick Experiment)"

This loads a lightweight configuration with:
- Small model (SmolLM2-135M, ~135M parameters)
- 100 training samples (adjustable)
- CPU-optimized settings
- ~1 minute training time

### Step 2: Configure Settings

After selecting the workflow, an interactive settings panel appears with:

**Model Selection (Dropdown)**
- Pre-populated with CPU-friendly models
- Default: HuggingFaceTB/SmolLM2-135M

**Dataset Selection (Dropdown)**
- Alpaca (Instruction Following) ← Recommended for beginners
- Dolly (Diverse Instructions)
- OpenAssistant (Conversations)

**Training Parameters (Sliders)**
- **Max Training Samples**: 10-1000 (default: 100)
  - Start with 50 for faster experiments
- **LoRA Rank**: 4-64 (default: 8)
  - Higher = better quality but slower
- **Training Epochs**: 1-10 (default: 1)
  - More epochs = longer training
- **Batch Size**: 1-16 (default: 2)
  - Lower for less memory usage
- **Learning Rate**: Adjust via slider (×1e-4)

**💡 Hover over any setting** for detailed explanations!

### Step 3: Adjust Settings (Optional)

For a super-quick test run:
1. Set "Max Training Samples" to **50**
2. Keep "Training Epochs" at **1**
3. Verify "Batch Size" is **2**

Your configuration summary appears below the settings panel.

### Step 4: Start Training

Click the **"▶️ Start Training"** button.

The UI will show progress through 5 stages:
- 📁 **Stage 1/5:** Loading Dataset
- 🤖 **Stage 2/5:** Loading Model
- ⚙️ **Stage 3/5:** Configuring LoRA Adapters
- 🏋️ **Stage 4/5:** Training Model
- 💾 **Stage 5/5:** Saving Model

Each stage shows completion confirmation (✅) before moving to the next.

### Step 5: Review Results

After training completes, you'll see:
- Model save location
- Training summary
- Next steps (testing, benchmarking, deployment)
- **🔄 Start New Training** button to try another configuration

## Available Workflows

### CPU (Quick Experiment) 🚀
**Perfect for:** Learning without GPU, understanding the workflow
- **Model**: SmolLM2-135M
- **Training Time**: 1-2 minutes on modern CPU
- **Best Settings**: 50 samples, 1 epoch, rank 4-8

### Standard LoRA Training 📚
**Perfect for:** General fine-tuning, balanced performance
- **Models**: TinyLlama, Phi-2, SmolLM2 variants
- **Training Time**: 2-5 minutes on GPU
- **Best Settings**: 100-500 samples, 3-5 epochs, rank 8-16

### Efficient QLoRA Training 💾
**Perfect for:** Limited GPU memory, larger models
- **Models**: TinyLlama, Phi-2, Mistral-7B, Llama-2-7B
- **Training Time**: 3-7 minutes on GPU
- **Best Settings**: 100-1000 samples, 3-5 epochs, rank 8-16
- **Memory**: 80% less than standard LoRA

### Unsloth Mobile-Ready Training ⚡
**Perfect for:** Production use, mobile deployment, fast iteration
- **Models**: unsloth/tinyllama-bnb-4bit, unsloth/llama-3-8b-bnb-4bit
- **Training Time**: 30 seconds - 2 minutes on GPU (2-5x faster!)
- **Best Settings**: 100-1000 samples, 1-3 epochs, rank 16-32
- **Bonus**: Export to GGUF for Android/iOS

#### Mobile Export (Unsloth Only)
Enable "📱 Enable Mobile Export (GGUF)" switch and select quantization:
- **q4_k_m (Recommended)**: Small size, good quality
- **q5_k_m**: Higher quality, larger size
- **q8_0**: Best quality, 2x size
- **f16**: No quantization, largest size

After training, you'll get a GGUF file ready for mobile deployment!

## Common Workflows

### Quick CPU Test (1 minute)
1. Click "CPU (Quick Experiment)"
2. Set max_samples to **50**
3. Keep epochs at **1**
4. Click "▶️ Start Training"

### Standard LoRA Fine-tuning
1. Click "Standard LoRA Training"
2. Select model: **TinyLlama/TinyLlama-1.1B-Chat-v1.0**
3. Select dataset: **Alpaca (Instruction Following)**
4. Set max_samples to **100**
5. Set lora_rank to **16**
6. Set epochs to **3**
7. Click "▶️ Start Training"

### Unsloth with Mobile Export
1. Click "Unsloth Mobile-Ready Training"
2. Select model: **unsloth/tinyllama-bnb-4bit**
3. Set max_samples to **100**
4. Set lora_rank to **16**
5. Enable "📱 Enable Mobile Export (GGUF)"
6. Select **q4_k_m (Recommended)**
7. Click "▶️ Start Training"
8. Wait for training + export (~2-3 minutes)
9. Download GGUF from output directory

## Using the Chat (Optional)

While the UI is primarily dropdown-based, you can still use chat commands:

| Command | Description |
|---------|-------------|
| `help` | Show available commands |
| `info` | Learn about LoRA, QLoRA, Unsloth methods |
| `status` | Check current training status |
| `restart` | Start over with new workflow |

## Tips for Success

💡 **Start with CPU Workflow**: Get familiar with the 5-stage process without needing a GPU.

💡 **Use Small Samples First**: Set max_samples to 50 for quick experiments, then increase.

💡 **Read the Tooltips**: Hover over any setting to learn what it does and recommended values.

💡 **Watch the Progress**: Each stage provides clear feedback - no need to check console logs.

💡 **Try Different Ranks**: Experiment with LoRA rank 4→8→16 to see quality vs. speed tradeoffs.

💡 **Use Unsloth for Speed**: If you have a GPU and want fast iterations, Unsloth is 2-5x faster.

💡 **Export for Mobile**: Choose Unsloth workflow to deploy models on Android/iOS devices.

## Troubleshooting

### Port Already in Use
```bash
chainlit run chainlit_app.py --port 8080
```

### Out of Memory (GPU/CPU)
1. Click "🔄 Start New Training"
2. Select "CPU (Quick Experiment)"
3. Set max_samples to **25**
4. Set batch_size to **1**

### Training Takes Too Long
1. Reduce max_samples to **50**
2. Reduce num_epochs to **1**
3. Or switch to Unsloth workflow (2-5x faster)

### Module Not Found
```bash
pip install -r requirements.txt
```

### Settings Not Updating
1. Adjust sliders/dropdowns
2. Configuration summary updates automatically
3. Changes apply when you click "▶️ Start Training"

## Interactive Features

### Settings Panel (⚙️ Gear Icon)
- **Dropdowns**: Click to select models and datasets
- **Sliders**: Drag to adjust numeric values
- **Switches**: Toggle mobile export on/off
- **Tooltips**: Hover for detailed parameter explanations

### Action Buttons
- **Workflow Buttons**: Large buttons at startup for workflow selection
- **▶️ Start Training**: Begin training with current configuration
- **🔄 Start New Training**: Reset and choose a new workflow

### Progress Indicators
- Clear stage labels (1/5, 2/5, 3/5, 4/5, 5/5)
- ✅ Checkmarks for completed stages
- Estimated time information
- Real-time status messages

## What's Next?

After your first successful training:

1. **Test Your Model**: See "What's Next?" section in completion message
2. **Try Different Workflows**: Compare LoRA vs. QLoRA vs. Unsloth
3. **Experiment with Parameters**: Adjust rank, learning rate, epochs
4. **Deploy to Mobile**: Use Unsloth workflow with export enabled
5. **Read Full Docs**: [docs/CHAINLIT_UI.md](CHAINLIT_UI.md) for advanced features

## Getting Help

- **In the UI**: Type `help` for command reference, `info` for method explanations
- **Documentation**: [docs/CHAINLIT_UI.md](CHAINLIT_UI.md) - Complete guide
- **Mobile Deployment**: [docs/MOBILE_DEPLOYMENT.md](MOBILE_DEPLOYMENT.md)
- **General Info**: [README.md](../README.md) - Project overview
- **GitHub Issues**: Report bugs or ask questions

## Example Session

Here's what a complete session looks like:

```
1. Browser opens to http://localhost:8000
2. Welcome message appears with workflow buttons
3. User clicks "CPU (Quick Experiment)"
4. Settings panel appears with dropdowns and sliders
5. User adjusts max_samples to 50
6. Configuration summary updates automatically
7. User clicks "▶️ Start Training"
8. Progress shows: 📁 Loading Dataset → ✅ Done
9. Progress shows: 🤖 Loading Model → ✅ Done
10. Progress shows: ⚙️ Configuring LoRA → ✅ Done
11. Progress shows: 🏋️ Training Model → ✅ Done (1 minute)
12. Progress shows: 💾 Saving Model → ✅ Done
13. Completion summary appears with model location
14. User clicks "🔄 Start New Training" to try Unsloth
```

## Visual Guide

```
┌─────────────────────────────────────────┐
│  Welcome to VSML Fine-Tuning!           │
│                                         │
│  [Standard LoRA] [QLoRA] [Unsloth] [CPU]│ ← Click workflow
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  Configuration Panel                    │
│  ⚙️ Settings                            │
│                                         │
│  Model: [TinyLlama-1.1B ▼]             │ ← Dropdown
│  Dataset: [Alpaca ▼]                   │ ← Dropdown
│  Max Samples: ●────────○ 100           │ ← Slider
│  LoRA Rank: ○──●──────○ 8              │ ← Slider
│  Epochs: ●────────────○ 3              │ ← Slider
│                                         │
│  [▶️ Start Training]                    │ ← Action button
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  Training Progress                      │
│                                         │
│  ✅ 📁 Loading Dataset                  │
│  ✅ 🤖 Loading Model                    │
│  ✅ ⚙️ Configuring LoRA                 │
│  🔄 🏋️ Training Model...                │ ← Current stage
│  ⏳ 💾 Saving Model                     │
└─────────────────────────────────────────┘
              ↓
┌─────────────────────────────────────────┐
│  🎉 Training Complete!                  │
│                                         │
│  Model saved to: ./outputs/...         │
│  [🔄 Start New Training]                │
└─────────────────────────────────────────┘
```

Happy fine-tuning! 🚀

