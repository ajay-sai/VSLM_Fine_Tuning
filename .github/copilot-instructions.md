# GitHub Copilot Instructions for VSML Fine-Tuning

## Project Architecture

**Purpose**: Educational framework for parameter-efficient LLM fine-tuning (LoRA, QLoRA, DPO, Unsloth) targeting small models (1-3B params) with focus on reproducibility and mobile deployment.

**Core Components**:
- `src/methods/`: Trainer classes implementing unified pattern:
  - `LoRATrainer`, `QLoRATrainer`: Standard PEFT implementations
  - `UnslothTrainer`: 2-5x faster training with optimized kernels, mobile export to GGUF
  - `DPOTrainer`: Direct Preference Optimization (experimental)
  - Each follows: `__init__()` → `load_model()` → `setup_lora()` → `train()` → `save_model()`
- `src/data/`: `DatasetLoader` with aliases (`SUPPORTED_DATASETS`) for instruction datasets (Alpaca, Dolly, OpenAssistant)
- `src/evaluation/`: `BenchmarkRunner` orchestrates multi-method comparisons; `ModelEvaluator` measures perplexity/generation quality
- `src/utils/`: 
  - `config.py`: Dataclass configs (`TrainingConfig`, `LoRAConfig`, `QLoRAConfig`, `UnslothConfig`)
  - `logging.py`: Centralized logging setup with `MetricsLogger`
- `chainlit_app.py`: Interactive web UI for guided training with real-time monitoring (571 lines)

**Data Flow**: Config YAML → `load_config()` → Trainer instantiation → `DatasetLoader.load()` → `prepare_instruction_dataset()` → Training → Benchmark metrics → Mobile export (Unsloth only)

## Configuration System

All training uses **YAML configs** in `configs/` with this structure:
```yaml
model:
  name: "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # or "unsloth/tinyllama-bnb-4bit" for Unsloth
lora:
  r: 8  # rank (Unsloth: 16 recommended)
  lora_alpha: 16
  target_modules: [q_proj, v_proj, k_proj, o_proj]
dataset:
  name: "tatsu-lab/alpaca"  # or alias: "alpaca", "dolly", "openassistant"
  max_samples: 1000  # limit for quick experiments
training:
  output_dir: "./outputs/lora"
  num_train_epochs: 3
  optim: "paged_adamw_8bit"  # memory-efficient default
  learning_rate: 2e-4
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 4  # effective batch = 16
```

**Config Patterns**:
- CLI args override YAML values: `python examples/train_lora.py --model-name "phi-2" --lora-r 16`
- `merge_configs()` handles multi-config inheritance (see [src/utils/config.py](src/utils/config.py#L100-L144))
- Always use dataclass accessors for type safety: `config["lora"]["r"]` becomes `LoRAConfig.r`
- Unsloth configs extend `LoRAConfig` with `max_seq_length`, `use_gradient_checkpointing="unsloth"`

**Config Files**:
- `lora_config.yaml`: Standard LoRA (GPU)
- `qlora_config.yaml`: 4-bit quantized LoRA
- `cpu_config.yaml`: SmolLM2-135M for CPU testing (~1 min training)
- `unsloth_config.yaml`: Optimized training + mobile export settings

## Development Workflows

**Setup** (Windows/Linux):
```bash
pip install -e .  # Editable install
export HF_TOKEN="your_token"  # For gated models (Linux/Mac)
# Windows: $env:HF_TOKEN="your_token"
```

**Quick CPU Test** (no GPU required):
```bash
python examples/train_lora.py --config configs/cpu_config.yaml
# Uses SmolLM2-135M (~135M params), completes in ~1 min on CPU
```

**Training Methods**:
```bash
# Standard LoRA (GPU)
python examples/train_lora.py --config configs/lora_config.yaml

# QLoRA (4-bit quantization, 80% less VRAM)
python examples/train_qlora.py --config configs/qlora_config.yaml

# Unsloth (2-5x faster, mobile export)
python examples/train_unsloth.py --config configs/unsloth_config.yaml

# Hyperparameter tuning with Optuna
python examples/tune_lora.py  # Finds best lr/rank automatically
```

**Interactive UI** (recommended for beginners):
```bash
# Windows
launch_ui.bat
# Linux/Mac
./launch_ui.sh
# Or direct: chainlit run chainlit_app.py
```
Opens web UI at http://localhost:8000 with chat-based training, real-time monitoring, and educational tooltips.

**Benchmarking** (compare methods):
```bash
python examples/run_benchmark.py --methods lora qlora unsloth --max-samples 100
# Output: benchmark_results/comparison.json, report.md
```

**Mobile Deployment** (Unsloth only):
```bash
python examples/export_for_mobile.py --model-path ./outputs/unsloth --quantization q4_k_m
# Creates .gguf for Android/iOS (llama.cpp, Ollama)
```

**Testing**:
```bash
pytest tests/              # All tests
pytest tests/test_config.py -v  # Specific test
pytest -k "not integration"  # Skip slow tests
```
Tests use `tempfile.TemporaryDirectory()` for isolation and `unittest.mock` for external dependencies.

## Code Patterns & Conventions

**Trainer Pattern** (see [src/methods/lora.py](src/methods/lora.py)):
1. `__init__()` — store config params
2. `load_model()` — load base model/tokenizer, set `pad_token` if missing
3. `setup_lora()` — create `LoraConfig`, apply with `get_peft_model()`
4. `train()` — setup `TrainingArguments`, create `Trainer`, call `trainer.train()`

**Critical Details**:
- Always set `tokenizer.pad_token = tokenizer.eos_token` if None (line 65-66 in lora.py)
- Default target modules: `["q_proj", "v_proj", "k_proj", "o_proj"]` for attention layers
- Use `device_map="auto"` for automatic multi-GPU handling
- QLoRA requires 4-bit quantization config in `load_model()` via `BitsAndBytesConfig`

**Dataset Preparation**:
- `DatasetLoader.prepare_instruction_dataset()` formats datasets for instruction-following
- Use `num_samples` param to limit dataset size for quick experiments
- Supported datasets are aliased (e.g., "alpaca" → "tatsu-lab/alpaca")

**Logging**:
- Use module-level `logger = logging.getLogger(__name__)`
- Call `setup_logging(log_level="INFO")` in example scripts
- Critical: Log model loading, training start, and error conditions

## Integration & Dependencies

**Key External Deps**:
- `transformers` (AutoModelForCausalLM, Trainer)
- `peft` (LoraConfig, get_peft_model, prepare_model_for_kbit_training)
- `bitsandbytes` (4-bit quantization for QLoRA)
- `datasets` (load_dataset)

**Optimizer**: Default is `paged_adamw_8bit` for memory efficiency

**Mixed Precision**: Use `bf16=True` (bfloat16) for Ampere+ GPUs, fallback to `fp16=False`

## Common Tasks

**Adding a new method**:
1. Create `src/methods/new_method.py` following the trainer pattern
2. Add corresponding config dataclass in `src/utils/config.py`
3. Create YAML config in `configs/new_method_config.yaml`
4. Add example script in `examples/train_new_method.py`

**Adding a dataset**:
1. Add to `DatasetLoader.SUPPORTED_DATASETS` dict
2. Implement custom formatting in `prepare_instruction_dataset()` if needed
3. Test with small `max_samples` first

**Running tests**: All tests use pytest fixtures and `tempfile.TemporaryDirectory()` for isolation (see [tests/test_config.py](tests/test_config.py))

## Project-Specific Context

- **Target models**: Small LLMs (1-3B params) like TinyLlama, Phi-2
- **Memory constraints**: Code optimizes for limited VRAM (QLoRA on 4GB GPUs)
- **Educational focus**: Code prioritizes clarity over performance; includes extensive logging and comments
- **Reproducibility**: All configs are saved with outputs; seed fixed to 42 by default
- **No custom CUDA kernels**: Pure Python/PyTorch for broad compatibility
