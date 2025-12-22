# Onboarding Playbook: Master LLM Fine-Tuning

Welcome! This playbook provides a structured learning path to master parameter-efficient fine-tuning methods for LLMs.

## 🎯 Learning Objectives

By completing this playbook, you will:
1. Understand core concepts of parameter-efficient fine-tuning
2. Implement and experiment with LoRA, QLoRA, and DPO
3. Benchmark and compare different methods
4. Apply best practices for reproducible research
5. Deploy fine-tuned models

## 📚 Prerequisites

### Required Knowledge
- ✅ Python programming (intermediate level)
- ✅ Basic machine learning concepts
- ✅ Familiarity with neural networks
- ✅ Basic understanding of transformers (helpful but not required)

### Recommended Preparation
- Read [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Transformers paper)
- Complete [Hugging Face Course](https://huggingface.co/course) (free, excellent intro)
- Basic PyTorch knowledge (see [PyTorch tutorials](https://pytorch.org/tutorials/))

## 🗓️ Learning Path (4 Weeks)

### Week 1: Foundations

#### Day 1-2: Setup & Background
- [ ] **Environment Setup**
  - Install all dependencies
  - Verify CUDA/GPU setup
  - Run `examples/train_lora.py` successfully
  
- [ ] **Conceptual Understanding**
  - Read: [Getting Started Guide](getting_started.md)
  - Read: [What is PEFT?](https://huggingface.co/blog/peft)
  - Watch: [LoRA Explained](https://www.youtube.com/results?search_query=lora+explained)

- [ ] **Hands-On**: Train first model
  ```bash
  python examples/train_lora.py
  ```

#### Day 3-4: Transformers Deep Dive
- [ ] **Reading**
  - [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
  - [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers)
  
- [ ] **Hands-On**: Explore model architecture
  ```python
  from transformers import AutoModel
  model = AutoModel.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
  print(model)  # Understand the architecture
  ```

- [ ] **Exercise**: 
  - Count parameters in each layer
  - Identify attention mechanisms
  - Understand where LoRA is applied

#### Day 5-7: LoRA In-Depth
- [ ] **Reading**
  - Paper: [LoRA: Low-Rank Adaptation](https://arxiv.org/abs/2106.09685)
  - [Method Comparison Guide](method_comparison.md)
  
- [ ] **Hands-On**: Experiment with LoRA
  - Try different ranks (r=4, 8, 16, 32)
  - Vary target modules
  - Compare training time and memory
  
- [ ] **Exercise**: Implement rank comparison
  ```bash
  # Compare r=4 vs r=16
  python examples/train_lora.py --config configs/lora_r4.yaml
  python examples/train_lora.py --config configs/lora_r16.yaml
  ```
  
- [ ] **Reflection**: Document findings in `experiments/week1_notes.md`

### Week 2: Advanced Methods

#### Day 1-3: QLoRA
- [ ] **Reading**
  - Paper: [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
  - [bitsandbytes Documentation](https://github.com/TimDettmers/bitsandbytes)
  
- [ ] **Hands-On**: QLoRA experiments
  ```bash
  python examples/train_qlora.py
  ```
  
- [ ] **Exercise**: Compare LoRA vs QLoRA
  - Memory usage
  - Training speed
  - Final model quality
  - Document in comparison table

#### Day 4-5: DPO
- [ ] **Reading**
  - Paper: [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
  - [RLHF vs DPO Comparison](https://huggingface.co/blog/dpo-trl)
  
- [ ] **Conceptual Exercise**:
  - Understand preference learning
  - Compare to RLHF
  - When to use DPO vs supervised fine-tuning

- [ ] **Note**: DPO implementation requires TRL library
  - Study the DPO code
  - Understand the loss function
  - Plan a DPO experiment (optional: implement with TRL)

#### Day 6-7: Benchmarking
- [ ] **Hands-On**: Run comprehensive benchmarks
  ```bash
  python examples/run_benchmark.py --methods lora qlora
  ```

- [ ] **Analysis**:
  - Compare all metrics
  - Create visualization plots
  - Write findings report

- [ ] **Exercise**: Create custom benchmark
  - Add your own evaluation metrics
  - Test on different datasets
  - Compare with different hyperparameters

### Week 3: Data & Optimization

#### Day 1-2: Dataset Engineering
- [ ] **Learning**:
  - Study `src/data/loader.py`
  - Understand prompt formatting
  - Learn about instruction datasets
  
- [ ] **Reading**:
  - [Instruction Fine-Tuning](https://crfm.stanford.edu/2023/03/13/alpaca.html)
  - [Prompt Engineering Guide](https://www.promptingguide.ai/)

- [ ] **Hands-On**: Create custom dataset
  ```python
  # Create dataset for your specific task
  from datasets import Dataset
  
  data = [
      {"instruction": "...", "output": "..."},
      # Add your examples
  ]
  dataset = Dataset.from_list(data)
  ```

- [ ] **Exercise**: Fine-tune on custom data
  - Prepare 100+ examples for your task
  - Train with LoRA
  - Evaluate qualitatively

#### Day 3-4: Hyperparameter Optimization
- [ ] **Learning**:
  - Understanding learning rates
  - Batch size vs gradient accumulation
  - Warmup strategies
  - Learning rate schedules

- [ ] **Reading**:
  - [Hyperparameter Tuning Guide](https://huggingface.co/docs/transformers/hpo_train)
  - Study config files in `configs/`

- [ ] **Hands-On**: Hyperparameter sweep
  - Try learning rates: [1e-5, 5e-5, 1e-4, 2e-4, 5e-4]
  - Vary LoRA rank: [4, 8, 16, 32]
  - Test different batch sizes
  - Document best configuration

#### Day 5-7: Advanced Optimization
- [ ] **Topics**:
  - Gradient checkpointing
  - Mixed precision training
  - Flash Attention
  - Distributed training basics

- [ ] **Hands-On**: Optimization experiments
  - Enable/disable gradient checkpointing
  - Compare FP16 vs BF16
  - Measure memory and speed trade-offs

- [ ] **Exercise**: Optimize for your hardware
  - Find maximum batch size
  - Minimize training time
  - Balance memory vs speed

### Week 4: Production & Research

#### Day 1-2: Reproducibility
- [ ] **Reading**:
  - [Reproducibility Checklist](reproducibility.md)
  - [ML Reproducibility Best Practices](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf)

- [ ] **Hands-On**: Create reproducible experiment
  - Follow all checklist items
  - Document everything
  - Test reproducibility with fresh environment

- [ ] **Exercise**: Write experiment report
  - Full methodology
  - Results with confidence intervals
  - Ablation studies
  - Lessons learned

#### Day 3-4: Evaluation & Analysis
- [ ] **Learning**:
  - Study `src/evaluation/evaluator.py`
  - Understand different metrics
  - Learn about automatic evaluation

- [ ] **Hands-On**: Comprehensive evaluation
  - Perplexity on multiple datasets
  - Generation quality assessment
  - Task-specific metrics
  - Human evaluation (get feedback from others)

- [ ] **Exercise**: Create evaluation suite
  - Define metrics for your use case
  - Implement custom evaluators
  - Run on multiple checkpoints

#### Day 5-6: Deployment
- [ ] **Topics**:
  - Model merging
  - Quantization for inference
  - Creating APIs
  - Gradio/Streamlit interfaces

- [ ] **Hands-On**: Deploy your model
  ```python
  # Create simple Gradio interface
  import gradio as gr
  
  def generate(prompt):
      # Load your model and generate
      return output
  
  gr.Interface(fn=generate, inputs="text", outputs="text").launch()
  ```

- [ ] **Exercise**: Create production-ready deployment
  - Merge adapter with base model
  - Optimize for inference
  - Create API or web interface
  - Test with real users

#### Day 7: Final Project
- [ ] **Capstone Project**: End-to-end fine-tuning pipeline
  1. Choose a specific task/domain
  2. Collect or prepare dataset
  3. Experiment with multiple methods
  4. Run comprehensive benchmarks
  5. Select best approach
  6. Deploy final model
  7. Write full report

## 📝 Learning Exercises

### Exercise 1: LoRA Rank Ablation (Week 1)
Compare LoRA with r=4, 8, 16, 32:
- Training time
- Memory usage
- Final performance
- Create plots and write analysis

### Exercise 2: Method Comparison (Week 2)
Full comparison of LoRA vs QLoRA:
- Same hyperparameters
- Same dataset
- Multiple metrics
- Statistical significance testing

### Exercise 3: Custom Dataset Fine-Tuning (Week 3)
Create domain-specific fine-tuned model:
- Collect 100+ examples
- Try multiple prompt formats
- Optimize hyperparameters
- Evaluate qualitatively and quantitatively

### Exercise 4: Reproducibility Challenge (Week 4)
Make an experiment fully reproducible:
- Complete documentation
- Version everything
- Test in fresh environment
- Share with others to verify

## 🎓 Certification Checklist

To consider yourself proficient in LLM fine-tuning:

- [ ] Successfully trained models with LoRA, QLoRA
- [ ] Conducted hyperparameter optimization
- [ ] Created custom dataset and fine-tuned on it
- [ ] Ran comprehensive benchmarks comparing methods
- [ ] Achieved reproducible results
- [ ] Deployed a fine-tuned model
- [ ] Written detailed experiment reports
- [ ] Contributed to the repository (code, docs, or examples)

## 📖 Additional Resources

### Papers (Essential Reading)
1. ✅ [LoRA Paper](https://arxiv.org/abs/2106.09685)
2. ✅ [QLoRA Paper](https://arxiv.org/abs/2305.14314)
3. ⭐ [DPO Paper](https://arxiv.org/abs/2305.18290)
4. ⭐ [PEFT Survey](https://arxiv.org/abs/2303.15647)

### Online Courses
- [Hugging Face Course](https://huggingface.co/course) - Free, excellent
- [Fast.ai Practical Deep Learning](https://course.fast.ai/)
- [Stanford CS324: Large Language Models](https://stanford-cs324.github.io/winter2022/)

### Communities
- [Hugging Face Forums](https://discuss.huggingface.co/)
- [r/MachineLearning](https://reddit.com/r/MachineLearning)
- [Papers With Code](https://paperswithcode.com/)

### Tools to Explore
- [Weights & Biases](https://wandb.ai/) - Experiment tracking
- [TensorBoard](https://www.tensorflow.org/tensorboard) - Visualization
- [Axolotl](https://github.com/OpenAccess-AI-Collective/axolotl) - Fine-tuning framework

## 🚀 Next Steps

After completing this playbook:

1. **Specialize**: Deep dive into specific method (e.g., become QLoRA expert)
2. **Research**: Explore new methods (AdaLoRA, IA3, etc.)
3. **Contribute**: Add new methods to this repository
4. **Apply**: Use in your projects or research
5. **Teach**: Share knowledge with others

## 💡 Tips for Success

1. **Hands-on Practice**: Don't just read, implement and experiment
2. **Document Everything**: Keep detailed notes and experiment logs
3. **Start Small**: Use small datasets/models for fast iteration
4. **Ask Questions**: Use GitHub issues, forums, and communities
5. **Share Results**: Write blog posts, create tutorials
6. **Be Patient**: Learning takes time, especially with limited compute

## 📬 Stay Updated

- Follow key researchers on Twitter/X
- Subscribe to ML newsletters (The Batch, TLDR AI)
- Watch conference talks (NeurIPS, ICML, ACL)
- Read recent papers on arXiv

---

Good luck on your learning journey! Remember: the best way to learn is by doing. Start with the basics, experiment extensively, and gradually tackle more advanced topics. 🎉
