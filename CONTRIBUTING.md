# Contributing to OpenAI LLM Fine-Tuning

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/yourusername/openai-llm-fine-tuning.git`
3. Create a virtual environment: `python -m venv venv && source venv/bin/activate`
4. Install dependencies: `pip install -r requirements.txt`
5. Install development dependencies: `pip install -e ".[dev]"`

## Development Workflow

### 1. Create a Branch

```bash
git checkout -b feature/your-feature-name
# or
git checkout -b fix/your-bug-fix
```

### 2. Make Changes

- Write clear, concise code
- Follow PEP 8 style guidelines
- Add docstrings to functions and classes
- Update tests as needed

### 3. Test Your Changes

```bash
# Run tests
pytest tests/

# Check code style
black src/
isort src/
flake8 src/

# Type checking
mypy src/
```

### 4. Commit Your Changes

Use clear, descriptive commit messages:

```bash
git add .
git commit -m "Add feature: descriptive message"
```

Follow these commit message guidelines:
- Use present tense ("Add feature" not "Added feature")
- Use imperative mood ("Move cursor to..." not "Moves cursor to...")
- First line should be concise (50 chars or less)
- Reference issues and pull requests liberally after the first line

### 5. Push and Create Pull Request

```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub.

## Code Style

### Python Style

- Follow PEP 8
- Use Black for code formatting (line length: 100)
- Use isort for import sorting
- Use type hints where appropriate
- Write docstrings in Google style

Example:

```python
def fine_tune_model(
    training_file: str,
    model: str = "gpt-3.5-turbo",
    epochs: int = 3,
) -> Dict[str, Any]:
    """
    Fine-tune an OpenAI model.

    Args:
        training_file: Path to JSONL training file.
        model: Base model to fine-tune.
        epochs: Number of training epochs.

    Returns:
        Dict containing job information.

    Raises:
        FileNotFoundError: If training file doesn't exist.
        ValueError: If model is not supported.

    Example:
        ```python
        job = fine_tune_model("training.jsonl", epochs=5)
        print(job["id"])
        ```
    """
    # Implementation here
    pass
```

### Docstring Format

Use Google-style docstrings:

```python
def function(arg1: str, arg2: int) -> bool:
    """
    Short description of the function.

    Longer description if needed. Can span multiple lines
    and include details about the implementation.

    Args:
        arg1: Description of arg1.
        arg2: Description of arg2.

    Returns:
        Description of return value.

    Raises:
        ValueError: When and why this is raised.
    """
```

## Testing

### Writing Tests

- Place tests in the `tests/` directory
- Name test files `test_*.py`
- Name test functions `test_*`
- Use pytest fixtures for common setup
- Aim for high code coverage

Example:

```python
import pytest
from src.fine_tuning.supervised import SupervisedFineTuner


def test_supervised_tuner_initialization():
    """Test that SupervisedFineTuner initializes correctly."""
    tuner = SupervisedFineTuner(api_key="test-key")
    assert tuner is not None


def test_invalid_training_file():
    """Test that invalid training file raises FileNotFoundError."""
    tuner = SupervisedFineTuner(api_key="test-key")
    with pytest.raises(FileNotFoundError):
        tuner.upload_training_file("nonexistent.jsonl")
```

### Running Tests

```bash
# Run all tests
pytest

# Run specific test file
pytest tests/test_supervised.py

# Run with coverage
pytest --cov=src --cov-report=html

# Run with verbose output
pytest -v
```

## Documentation

### README Updates

If your changes affect how users interact with the project:
- Update README.md
- Update relevant notebook tutorials
- Add examples if applicable

### Code Comments

- Comment complex logic
- Explain "why" not "what"
- Keep comments up-to-date

### Notebooks

If adding or updating notebooks:
- Clear all output before committing
- Ensure notebooks run from top to bottom
- Include markdown cells explaining each step
- Add examples and visualizations

## Pull Request Process

1. **Update Documentation**: Ensure README and docstrings are updated
2. **Add Tests**: Include tests for new features
3. **Pass CI**: Ensure all CI checks pass
4. **Describe Changes**: Write a clear PR description
5. **Link Issues**: Reference related issues
6. **Request Review**: Tag relevant maintainers

### PR Checklist

- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Comments added for complex code
- [ ] Documentation updated
- [ ] Tests added/updated
- [ ] All tests pass
- [ ] No new warnings

## Issue Guidelines

### Reporting Bugs

Use the bug report template and include:
- Clear description
- Steps to reproduce
- Expected vs actual behavior
- Environment details
- Error messages/logs

### Requesting Features

Use the feature request template and include:
- Clear description
- Use case/motivation
- Proposed solution
- Alternative approaches considered

## Code of Conduct

### Our Pledge

We are committed to providing a welcoming and inclusive environment.

### Our Standards

**Positive behavior:**
- Being respectful and inclusive
- Accepting constructive criticism
- Focusing on what's best for the community
- Showing empathy

**Unacceptable behavior:**
- Harassment or discriminatory language
- Personal attacks
- Public or private harassment
- Publishing others' private information

## Questions?

- Open an issue for questions about the project
- Tag issues with "question" label
- Check existing issues first

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be recognized in:
- README acknowledgments
- Release notes
- GitHub contributors page

Thank you for contributing!
