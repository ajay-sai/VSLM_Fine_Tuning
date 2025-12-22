# Contributing to VSML Fine-Tuning

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Ways to Contribute

1. **Report Bugs**: Open an issue describing the bug with steps to reproduce
2. **Suggest Features**: Open an issue describing the feature and its use case
3. **Improve Documentation**: Fix typos, clarify explanations, add examples
4. **Add New Methods**: Implement new fine-tuning techniques
5. **Enhance Code**: Improve existing implementations, add tests, optimize performance
6. **Share Results**: Contribute benchmark results or experiment findings

## Getting Started

1. **Fork the Repository**
   ```bash
   git clone https://github.com/ajay-sai/VSML_Fine_Tuning.git
   cd VSML_Fine_Tuning
   ```

2. **Create a Branch**
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b bugfix/issue-description
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   pip install -r requirements-dev.txt  # If exists
   ```

4. **Make Your Changes**
   - Follow the existing code style
   - Add tests for new functionality
   - Update documentation as needed

5. **Test Your Changes**
   ```bash
   python -m pytest tests/
   ```

6. **Commit and Push**
   ```bash
   git add .
   git commit -m "Brief description of changes"
   git push origin your-branch-name
   ```

7. **Open a Pull Request**
   - Describe what your PR does
   - Reference any related issues
   - Include test results if applicable

## Code Style Guidelines

### Python Code

- Follow PEP 8 style guide
- Use type hints where appropriate
- Write docstrings for functions and classes
- Keep functions focused and modular
- Maximum line length: 100 characters

Example:
```python
def train_model(
    model_name: str,
    dataset: Dataset,
    config: Dict[str, Any],
) -> None:
    """Train a model with the given configuration.
    
    Args:
        model_name: Hugging Face model identifier
        dataset: Training dataset
        config: Training configuration dictionary
    """
    # Implementation
```

### Documentation

- Use clear, concise language
- Include code examples where helpful
- Keep markdown formatting consistent
- Link to related documentation

### Configuration Files

- Use YAML for configs
- Include comments explaining parameters
- Follow existing config structure
- Document any new parameters

## Adding New Methods

To add a new fine-tuning method:

1. **Create Implementation**
   ```
   src/methods/your_method.py
   ```

2. **Follow the Pattern**
   - Inherit from base class if applicable
   - Implement `load_model()`, `train()`, `save_model()` methods
   - Add proper logging and error handling

3. **Add Configuration**
   ```
   configs/your_method_config.yaml
   ```

4. **Create Training Script**
   ```
   examples/train_your_method.py
   ```

5. **Update Documentation**
   - Add section to `docs/method_comparison.md`
   - Update README.md
   - Add usage examples

6. **Add Tests**
   ```
   tests/test_your_method.py
   ```

## Adding Documentation

Documentation contributions are highly valued!

- Fix typos or unclear explanations
- Add more examples
- Translate documentation (if multilingual support added)
- Create tutorials or guides
- Document edge cases or gotchas

## Testing

### Writing Tests

- Use pytest framework
- Test both success and failure cases
- Mock external dependencies when possible
- Keep tests fast and focused

Example:
```python
def test_lora_initialization():
    """Test LoRATrainer initialization."""
    trainer = LoRATrainer(model_name="test-model", lora_r=8)
    assert trainer.lora_r == 8
    assert trainer.model is None
```

### Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_lora.py

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Benchmarking

When contributing benchmark results:

1. **Document Environment**
   - GPU type and VRAM
   - CUDA version
   - PyTorch version
   - Other relevant specs

2. **Use Consistent Settings**
   - Follow configurations in `configs/`
   - Document any changes
   - Run multiple times for reliability

3. **Share Complete Results**
   - Training time
   - Memory usage
   - Quality metrics
   - Raw data if possible

4. **Format Results**
   - Use markdown tables
   - Include graphs/visualizations
   - Provide context and analysis

## Code Review Process

All contributions go through code review:

1. **Automated Checks**
   - Tests must pass
   - Code style checks
   - No merge conflicts

2. **Manual Review**
   - Code quality and clarity
   - Documentation completeness
   - Test coverage
   - Performance impact

3. **Feedback**
   - Reviewers may request changes
   - Engage in discussion constructively
   - Update PR based on feedback

## Issue Guidelines

### Reporting Bugs

Include:
- Clear description of the bug
- Steps to reproduce
- Expected vs actual behavior
- Environment details (OS, Python version, GPU)
- Error messages and stack traces
- Minimal code example if possible

### Requesting Features

Include:
- Clear description of the feature
- Use case and motivation
- Proposed implementation (optional)
- Examples of similar features elsewhere (optional)

## Community Guidelines

- Be respectful and inclusive
- Help others learn and grow
- Provide constructive feedback
- Credit others' work appropriately
- Follow the project's code of conduct

## Questions?

- Check the [FAQ](docs/faq.md)
- Search existing issues
- Open a new issue for discussion
- Tag maintainers if urgent

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors are acknowledged in:
- GitHub contributors page
- Release notes for significant contributions
- Documentation credits

Thank you for contributing to VSML Fine-Tuning! 🎉
