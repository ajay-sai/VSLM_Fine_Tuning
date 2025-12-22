# Method Comparison: Fine-Tuning Techniques for Small LLMs

This document provides a comprehensive comparison of parameter-efficient fine-tuning methods implemented in this framework.

## Overview

| Method | Paper | Year | Main Innovation | Use Case |
|--------|-------|------|-----------------|----------|
| LoRA | [Hu et al.](https://arxiv.org/abs/2106.09685) | 2021 | Low-rank adaptation matrices | General-purpose fine-tuning |
| QLoRA | [Dettmers et al.](https://arxiv.org/abs/2305.14314) | 2023 | 4-bit quantization + LoRA | Memory-constrained environments |
| DPO | [Rafailov et al.](https://arxiv.org/abs/2305.18290) | 2023 | Direct preference optimization | Alignment from human preferences |

## Detailed Comparison

### LoRA (Low-Rank Adaptation)

**Concept**: Instead of fine-tuning all model parameters, LoRA injects trainable low-rank matrices into transformer layers.

**Strengths**:
- ✅ Significantly reduces trainable parameters (typically <1% of model)
- ✅ Fast training and inference
- ✅ Multiple adapters can be trained and swapped
- ✅ No additional inference latency
- ✅ Well-established and stable

**Weaknesses**:
- ❌ Still requires full model in memory
- ❌ May underperform full fine-tuning on some tasks
- ❌ Requires careful rank selection

**Best For**:
- General-purpose instruction tuning
- Task adaptation
- Multi-task learning with adapter swapping
- When you have moderate GPU memory (8GB+)

**Key Hyperparameters**:
- `r` (rank): 4-16 typical, higher = more capacity
- `lora_alpha`: Usually 2*r or equal to r
- `target_modules`: Which layers to adapt (q_proj, v_proj, etc.)
- `lora_dropout`: 0.05-0.1 typical

**Recommended Settings**:
```yaml
lora:
  r: 8
  lora_alpha: 16
  lora_dropout: 0.05
  target_modules: [q_proj, v_proj, k_proj, o_proj]
```

### QLoRA (Quantized LoRA)

**Concept**: Combines 4-bit quantization with LoRA to dramatically reduce memory usage.

**Strengths**:
- ✅ Extreme memory efficiency (50-75% reduction)
- ✅ Enables fine-tuning on consumer GPUs
- ✅ Comparable performance to full-precision LoRA
- ✅ Uses NF4 quantization optimized for neural networks

**Weaknesses**:
- ❌ Slower than full-precision LoRA (~20-30%)
- ❌ Requires bitsandbytes library (CUDA only)
- ❌ More complex setup
- ❌ Slightly lower quality than full precision

**Best For**:
- Limited GPU memory (4-8GB)
- Consumer hardware (RTX 3060, etc.)
- Larger models that don't fit in memory
- Cost-sensitive training

**Key Hyperparameters**:
- All LoRA parameters plus:
- `load_in_4bit`: True
- `bnb_4bit_compute_dtype`: float16 or bfloat16
- `bnb_4bit_quant_type`: nf4 (recommended) or fp4
- `bnb_4bit_use_double_quant`: True for extra compression

**Recommended Settings**:
```yaml
quantization:
  load_in_4bit: true
  bnb_4bit_compute_dtype: float16
  bnb_4bit_quant_type: nf4
  bnb_4bit_use_double_quant: true
```

### DPO (Direct Preference Optimization)

**Concept**: Fine-tune models directly on preference data without needing a separate reward model.

**Strengths**:
- ✅ Simpler than RLHF (no reward model needed)
- ✅ More stable training than PPO
- ✅ Directly optimizes for human preferences
- ✅ Better alignment with human values

**Weaknesses**:
- ❌ Requires preference pair datasets
- ❌ Needs reference model (2x memory)
- ❌ More complex data preparation
- ❌ Lower learning rate required

**Best For**:
- Alignment and safety
- Chat model training
- Improving response quality
- Learning from human feedback

**Key Hyperparameters**:
- `beta`: DPO temperature (0.1-0.5 typical)
- Lower learning rate: ~5e-5 vs 2e-4 for SFT
- Larger gradient accumulation

**Recommended Settings**:
```yaml
dpo:
  beta: 0.1
training:
  learning_rate: 0.00005
  gradient_accumulation_steps: 8
```

## Performance Comparison

### Computational Requirements

| Method | Memory (8B model) | Training Speed | GPU Requirement |
|--------|-------------------|----------------|-----------------|
| LoRA | ~16 GB | Baseline (1.0x) | RTX 3090 / A10 |
| QLoRA | ~6 GB | Slower (0.7x) | RTX 3060 / T4 |
| DPO | ~32 GB | Slower (0.6x) | A100 / V100 |

*For TinyLlama-1.1B, divide memory by ~7*

### Quality Comparison

| Method | Perplexity | Instruction Following | Alignment |
|--------|-----------|----------------------|-----------|
| LoRA | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| QLoRA | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| DPO | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

## Decision Guide

### Choose LoRA when:
- You have adequate GPU memory (8GB+ for small models)
- You want the fastest training
- You need multiple adapters for different tasks
- You're doing general instruction tuning

### Choose QLoRA when:
- GPU memory is limited (<8GB)
- You're using consumer hardware
- Training speed is less critical
- You want to fine-tune larger models

### Choose DPO when:
- You have preference/comparison data
- Alignment is critical (safety, helpfulness)
- You're building chat/assistant models
- You can afford the extra memory

## Hardware Compatibility

| Method | CPU Support | GPU Support | Notes |
|--------|-------------|-------------|-------|
| LoRA   | ✅ Excellent | ✅ Excellent | Best choice for CPU-only training. Fast and efficient. |
| QLoRA  | ⚠️ Limited   | ✅ Excellent | Requires `bitsandbytes` with CUDA support. CPU inference is possible but training is difficult/slow without GPU. |
| DPO    | ✅ Good      | ✅ Excellent | Works on CPU but requires more memory due to reference model. |

## Emerging Methods

Methods to explore in future:

- **AdaLoRA**: Adaptive rank allocation
- **IA3**: Infused Adapter by Inhibiting and Amplifying Inner Activations
- **Prefix Tuning**: Learn continuous prompts
- **P-Tuning v2**: Improved prefix tuning
- **BitFit**: Bias-term only fine-tuning

## References

1. Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.
2. Dettmers, T., et al. (2023). QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS 2023.
3. Rafailov, R., et al. (2023). Direct Preference Optimization. NeurIPS 2023.
4. [Hugging Face PEFT Documentation](https://huggingface.co/docs/peft)

## Experimental Results

See `benchmark_results/` directory for detailed experimental results on various datasets and model sizes.
