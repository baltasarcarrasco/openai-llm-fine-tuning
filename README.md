# OpenAI LLM Fine-Tuning Showcase

A production-ready repository demonstrating various fine-tuning approaches for OpenAI's Large Language Models, including supervised fine-tuning, vision fine-tuning, and preference-based tuning (RLHF-style). Built with best practices, comprehensive testing, and containerized deployment.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991.svg)](https://openai.com/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

---

## Quick Links

| Getting Started | Core Features | Help & Support |
|----------------|---------------|----------------|
| [Installation](#installation) | [Supervised Fine-Tuning](#supervised-fine-tuning) | [Troubleshooting](#troubleshooting) |
| [Quick Start](#quick-start) | [Vision Fine-Tuning](#vision-fine-tuning) | [FAQ](#faq) |
| [Project Structure](#project-structure) | [Preference Tuning](#preference-based-tuning) | [Contributing](#contributing) |
| [Examples](#examples) | [API Reference](#api-reference) | [GitHub Issues](https://github.com/yourusername/openai-llm-fine-tuning/issues) |

**New to fine-tuning?** Start with [Quick Start](#quick-start) → Run [Example Notebooks](notebooks/) → Deploy with [Docker](#deployment)

---

## Why Use This Repository?

- **Production-Ready Code**: Battle-tested implementations with error handling and logging
- **Cost-Effective**: Built-in cost estimation and optimization strategies
- **Well-Documented**: Extensive documentation, examples, and interactive notebooks
- **Best Practices**: Follows OpenAI's recommended patterns and data formatting
- **Easy Deployment**: Docker support for quick deployment to any environment
- **Comprehensive Testing**: Full test suite with CI/CD integration
- **Flexible**: Modular design allows easy customization for your use case

## Features

- **Supervised Fine-Tuning (SFT)**: Fine-tune GPT-3.5 and GPT-4 models on custom datasets with comprehensive validation
- **Vision Fine-Tuning**: Fine-tune GPT-4 Vision models for custom visual tasks (image classification, VQA, OCR)
- **Preference-Based Tuning**: Implement RLHF-style fine-tuning with preference datasets for alignment
- **Data Processing**: Robust utilities for preparing, validating, and transforming training data
- **Deployment**: Production-ready FastAPI server with Docker and Docker Compose support
- **Monitoring**: Real-time job tracking, metrics visualization, and performance analysis
- **Interactive Notebooks**: Step-by-step Jupyter notebooks for each workflow with detailed explanations
- **Cost Estimation**: Built-in tools to estimate fine-tuning costs before committing

## Table of Contents

- [Why Use This Repository?](#why-use-this-repository)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Fine-Tuning Approaches](#fine-tuning-approaches)
  - [Supervised Fine-Tuning](#supervised-fine-tuning)
  - [Vision Fine-Tuning](#vision-fine-tuning)
  - [Preference-Based Tuning](#preference-based-tuning)
- [Project Structure](#project-structure)
- [Deployment](#deployment)
- [Examples](#examples)
- [API Reference](#api-reference)
- [Monitoring Fine-Tuning Jobs](#monitoring-fine-tuning-jobs)
- [Cost Estimation](#cost-estimation)
- [Best Practices](#best-practices)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Contributing](#contributing)
- [Resources](#resources)
- [License](#license)

## Installation

### Prerequisites

Check that you have the following installed:

- **Python 3.9 or higher** ([Download](https://www.python.org/downloads/))
  ```bash
  python --version  # Should show 3.9 or higher
  ```
- **OpenAI API key** with fine-tuning access ([Get one here](https://platform.openai.com/api-keys))
- **Git** for cloning the repository
- **Docker** (optional, for containerized deployment) ([Install Docker](https://docs.docker.com/get-docker/))

### Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/openai-llm-fine-tuning.git
   cd openai-llm-fine-tuning
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Create virtual environment
   python -m venv venv

   # Activate it
   source venv/bin/activate  # On Windows: venv\Scripts\activate

   # Verify activation
   which python  # Should point to venv/bin/python
   ```

3. **Install dependencies:**
   ```bash
   # Install all required packages
   pip install -r requirements.txt

   # Install in development mode (optional, for contributors)
   pip install -e .

   # Verify installation
   python -c "import openai; print(f'OpenAI version: {openai.__version__}')"
   ```

4. **Set up environment variables:**
   ```bash
   # Copy example env file
   cp .env.example .env

   # Edit .env and add your credentials
   # Required: OPENAI_API_KEY
   # Optional: OPENAI_ORG_ID, LOG_LEVEL
   ```

   Example `.env` file:
   ```env
   OPENAI_API_KEY=sk-proj-xxxxxxxxxxxxx
   OPENAI_ORG_ID=org-xxxxxxxxxxxxx  # Optional
   LOG_LEVEL=INFO
   ```

5. **Verify setup:**
   ```bash
   # Run a simple verification script
   python -c "from src.utils.config import get_config; print('Configuration loaded successfully!')"

   # Check API connectivity
   python scripts/verify_setup.py  # If this script exists
   ```

## Quick Start

Get started with fine-tuning in under 5 minutes! This example walks you through the complete workflow.

### 1. Prepare Your Training Data

Create a properly formatted training dataset:

```python
from src.data.data_processor import DataProcessor

# Initialize processor
processor = DataProcessor()

# Prepare data for supervised fine-tuning
training_data = processor.prepare_sft_data(
    input_file="data/raw/conversations.json",
    output_file="data/processed/training.jsonl"
)

# Validate the formatted data
validation_results = processor.validate(
    file_path="data/processed/training.jsonl"
)

print(f"Validation results: {validation_results}")
# Expected output:
# ✓ Format: Valid JSONL
# ✓ Examples: 150 training examples
# ✓ Tokens: ~45,000 tokens (avg 300 per example)
# ✓ Cost estimate: ~$3.60 for 3 epochs
```

**Data format example** (`data/processed/training.jsonl`):
```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi! How can I help you today?"}]}
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "What's the weather?"}, {"role": "assistant", "content": "I don't have real-time weather data."}]}
```

### 2. Start Fine-Tuning Job

Launch a fine-tuning job with monitoring:

```python
from src.fine_tuning.supervised import SupervisedFineTuner
import os

# Initialize tuner (uses OPENAI_API_KEY from environment)
tuner = SupervisedFineTuner()

# Create fine-tuning job
job = tuner.create_fine_tuning_job(
    training_file="data/processed/training.jsonl",
    model="gpt-3.5-turbo-0125",
    suffix="my-custom-model",
    hyperparameters={
        "n_epochs": 3,
        "batch_size": "auto",
        "learning_rate_multiplier": "auto"
    }
)

print(f"Fine-tuning job created: {job.id}")
print(f"Status: {job.status}")
# Expected output:
# Fine-tuning job created: ftjob-abc123
# Status: validating_files
```

### 3. Monitor Training Progress

Track your fine-tuning job in real-time:

```python
from src.utils.monitoring import JobMonitor

monitor = JobMonitor()

# Get current status
status = monitor.get_job_status(job_id="ftjob-abc123")
print(f"Current status: {status}")

# Stream training events (will show progress in real-time)
for event in monitor.stream_events(job_id="ftjob-abc123"):
    print(f"[{event.created_at}] {event.message}")

# Expected output:
# [2025-11-04 10:00:00] Files validated
# [2025-11-04 10:01:23] Training started
# [2025-11-04 10:15:45] Epoch 1/3 completed - Loss: 0.523
# [2025-11-04 10:30:12] Epoch 2/3 completed - Loss: 0.341
# [2025-11-04 10:45:30] Epoch 3/3 completed - Loss: 0.287
# [2025-11-04 10:46:00] Training completed successfully!
```

### 4. Test Your Fine-Tuned Model

Once training completes, test your model:

```python
from openai import OpenAI

client = OpenAI()

# Use your fine-tuned model
response = client.chat.completions.create(
    model="ft:gpt-3.5-turbo-0125:org:my-custom-model:abc123",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
)

print(response.choices[0].message.content)
```

### 5. Deploy Your Model (Optional)

Deploy as a REST API using Docker:

```bash
# Update docker/.env with your fine-tuned model ID
echo "FINE_TUNED_MODEL=ft:gpt-3.5-turbo-0125:org:my-custom-model:abc123" >> docker/.env

# Start the API server
docker-compose -f docker/docker-compose.yml up -d

# Test the deployment
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

Access the interactive API documentation at `http://localhost:8000/docs`

## Fine-Tuning Approaches

### Supervised Fine-Tuning

Fine-tune models on conversation-style data for specific tasks:

```python
# See notebooks/01_supervised_fine_tuning.ipynb for full workflow
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner()
tuner.train(training_file="data/processed/training.jsonl")
```

**Use Cases:**
- Customer support chatbots
- Domain-specific Q&A systems
- Code generation for specific frameworks
- Creative writing in particular styles

### Vision Fine-Tuning

Fine-tune GPT-4 Vision for custom visual understanding tasks:

```python
# See notebooks/02_vision_fine_tuning.ipynb for full workflow
from src.fine_tuning.vision import VisionFineTuner

tuner = VisionFineTuner()
tuner.train(training_file="data/processed/vision_training.jsonl")
```

**Use Cases:**
- Custom image classification
- Visual question answering
- Document understanding
- Medical image analysis

### Preference-Based Tuning

Implement RLHF-style tuning using preference datasets:

```python
# See notebooks/03_preference_tuning.ipynb for full workflow
from src.fine_tuning.preference import PreferenceFineTuner

tuner = PreferenceFineTuner()
tuner.train(training_file="data/processed/preferences.jsonl")
```

**Use Cases:**
- Aligning model outputs with human preferences
- Reducing harmful or biased outputs
- Improving response quality and helpfulness

## Project Structure

```
openai-llm-fine-tuning/
├── src/
│   ├── fine_tuning/
│   │   ├── supervised.py       # Supervised fine-tuning
│   │   ├── vision.py           # Vision fine-tuning
│   │   └── preference.py       # Preference-based tuning
│   ├── data/
│   │   ├── data_processor.py   # Data processing utilities
│   │   └── validators.py       # Data validation
│   ├── deployment/
│   │   ├── api.py             # FastAPI deployment
│   │   └── model_loader.py    # Model loading utilities
│   └── utils/
│       ├── monitoring.py       # Job monitoring
│       └── config.py          # Configuration management
├── notebooks/
│   ├── 01_supervised_fine_tuning.ipynb
│   ├── 02_vision_fine_tuning.ipynb
│   ├── 03_preference_tuning.ipynb
│   └── 04_deployment_demo.ipynb
├── data/
│   ├── raw/                   # Raw input data
│   ├── processed/             # Processed training data
│   └── examples/              # Example datasets
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml
├── tests/
│   ├── test_supervised.py
│   ├── test_vision.py
│   └── test_data_processor.py
├── .github/
│   └── workflows/
│       └── ci.yml
├── requirements.txt
├── setup.py
├── .env.example
└── README.md
```

## Deployment

### Local Deployment

```bash
python -m src.deployment.api
```

### Docker Deployment

```bash
docker build -t openai-finetuned-model -f docker/Dockerfile .
docker run -p 8000:8000 --env-file .env openai-finetuned-model
```

### Docker Compose

```bash
docker-compose -f docker/docker-compose.yml up -d
```

Access the API at `http://localhost:8000/docs`

## Examples

### Example 1: Customer Support Bot

```python
# Fine-tune a model for customer support
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/customer_support.jsonl",
    model="gpt-3.5-turbo",
    suffix="support-bot"
)
```

### Example 2: Medical Image Analysis

```python
# Fine-tune GPT-4 Vision for medical images
from src.fine_tuning.vision import VisionFineTuner

tuner = VisionFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/medical_images.jsonl",
    model="gpt-4o-2024-08-06",
    suffix="medical-vision"
)
```

### Example 3: Code Review Assistant

```python
# Fine-tune with preferences for code review
from src.fine_tuning.preference import PreferenceFineTuner

tuner = PreferenceFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/code_reviews.jsonl",
    model="gpt-4o-mini-2024-07-18",
    suffix="code-reviewer"
)
```

## Monitoring Fine-Tuning Jobs

```python
from src.utils.monitoring import JobMonitor

monitor = JobMonitor()
status = monitor.get_job_status(job_id="ftjob-xxx")
monitor.stream_events(job_id="ftjob-xxx")
```

## Cost Estimation

Fine-tuning costs vary by model and dataset size. Use the cost estimator:

```python
from src.utils.cost_estimator import estimate_cost

cost = estimate_cost(
    model="gpt-3.5-turbo",
    training_tokens=100000,
    epochs=3
)
print(f"Estimated cost: ${cost:.2f}")
```

## Best Practices

### Data Preparation

1. **Quality Over Quantity**:
   - 100 high-quality examples > 1000 mediocre ones
   - Ensure examples are representative of your use case
   - Remove duplicates and contradictory examples

2. **Data Format**:
   - Always follow OpenAI's JSONL format specifications
   - Use consistent formatting across all examples
   - Include system messages for better context

3. **Data Validation**:
   - Validate data before uploading using built-in validators
   - Check token counts to estimate costs
   - Review a sample of formatted data manually

4. **Train/Validation Split**:
   - Use 80-90% for training, 10-20% for validation
   - Ensure validation set is representative
   - Monitor validation loss to detect overfitting

### Training

5. **Hyperparameter Tuning**:
   - Start with default hyperparameters (`"auto"`)
   - Adjust based on validation metrics
   - Lower learning rate if loss is unstable
   - Increase epochs if validation loss keeps improving

6. **Monitoring**:
   - Track training metrics in real-time
   - Watch for overfitting (validation loss increases while training loss decreases)
   - Save job IDs and configurations for reproducibility

7. **Cost Management**:
   - Estimate costs before starting large jobs
   - Start with a small dataset to validate approach
   - Use validation files to get better metrics without extra cost

### Deployment

8. **Testing**:
   - Test fine-tuned models thoroughly before production deployment
   - Compare against base model on held-out examples
   - Test edge cases and failure modes

9. **Versioning**:
   - Keep track of model versions and training configurations
   - Document changes between versions
   - Maintain training data lineage

10. **Security**:
    - Never commit API keys to version control
    - Use environment variables for sensitive data
    - Implement proper access controls
    - Regularly rotate API keys

### Production Deployment

11. **Error Handling**:
    - Implement retry logic with exponential backoff
    - Handle rate limits gracefully
    - Log all API interactions for debugging

12. **Performance**:
    - Cache responses where appropriate
    - Use batch processing for multiple requests
    - Monitor API usage and costs

13. **Monitoring & Observability**:
    - Track model performance metrics over time
    - Monitor API latency and error rates
    - Set up alerts for anomalies

## API Reference

### Quick API Overview

The repository provides a clean, modular API for all fine-tuning operations:

#### Data Processing
```python
from src.data.data_processor import DataProcessor
from src.data.validators import DataValidator

processor = DataProcessor()
validator = DataValidator()

# Prepare data for different fine-tuning types
processor.prepare_sft_data(input_file, output_file)
processor.prepare_vision_data(input_file, output_file, image_dir)
processor.prepare_preference_data(input_file, output_file)

# Validate data
validator.validate_jsonl(file_path)
validator.check_token_counts(file_path)
```

#### Fine-Tuning Operations
```python
from src.fine_tuning.supervised import SupervisedFineTuner
from src.fine_tuning.vision import VisionFineTuner
from src.fine_tuning.preference import PreferenceFineTuner

# Supervised fine-tuning
sft = SupervisedFineTuner()
job = sft.create_fine_tuning_job(
    training_file="path/to/data.jsonl",
    model="gpt-3.5-turbo",
    validation_file="path/to/validation.jsonl",  # Optional
    hyperparameters={"n_epochs": 3}
)

# Vision fine-tuning
vft = VisionFineTuner()
job = vft.create_fine_tuning_job(
    training_file="path/to/vision_data.jsonl",
    model="gpt-4o-2024-08-06"
)

# Preference-based tuning
pft = PreferenceFineTuner()
job = pft.create_fine_tuning_job(
    training_file="path/to/preferences.jsonl",
    model="gpt-4o-mini-2024-07-18"
)
```

#### Monitoring & Utilities
```python
from src.utils.monitoring import JobMonitor
from src.utils.cost_estimator import estimate_cost

# Monitor jobs
monitor = JobMonitor()
status = monitor.get_job_status(job_id)
events = monitor.get_events(job_id)
metrics = monitor.get_metrics(job_id)

# Estimate costs
cost = estimate_cost(
    model="gpt-3.5-turbo",
    training_tokens=100000,
    epochs=3
)
```

#### Deployment
```python
from src.deployment.model_loader import ModelLoader
from src.deployment.api import create_app

# Load fine-tuned model
loader = ModelLoader(model_id="ft:gpt-3.5-turbo:org:suffix:id")
response = loader.generate_response(messages)

# Create FastAPI app
app = create_app(model_id="ft:gpt-3.5-turbo:org:suffix:id")
```

For complete API documentation, see the docstrings in each module or run:
```bash
make docs  # Generates HTML documentation
```

## Troubleshooting

### Common Issues and Solutions

#### 1. Invalid Training File Format

**Error:**
```
Error: Invalid training file format
```

**Solutions:**
- Use the built-in validator before uploading:
  ```python
  from src.data.validators import DataValidator
  validator = DataValidator()
  results = validator.validate_jsonl("data/processed/training.jsonl")
  print(results)
  ```
- Ensure your JSONL file has one JSON object per line
- Check that each example has the correct structure:
  ```json
  {"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```
- Verify file encoding is UTF-8: `file -i your_file.jsonl`

#### 2. Training Job Failed

**Error:**
```
Job status: failed
```

**Solutions:**
- Check detailed error messages:
  ```python
  from src.utils.monitoring import JobMonitor
  monitor = JobMonitor()
  events = monitor.get_events(job_id="ftjob-xxx")
  for event in events:
      if event.level == "error":
          print(f"Error: {event.message}")
  ```
- Common causes:
  - Insufficient training examples (need at least 10, recommended 50+)
  - File upload issues (try re-uploading)
  - Token limit exceeded (max 50M tokens for GPT-3.5)
  - Invalid hyperparameters

#### 3. Model Not Performing Well

**Symptoms:**
- Model outputs are generic or don't match expected style
- Model ignores fine-tuning and acts like base model
- High validation loss

**Solutions:**
1. **Increase training data**: Add more diverse, high-quality examples (aim for 100-500+)
2. **Adjust hyperparameters**:
   ```python
   hyperparameters = {
       "n_epochs": 4,  # Increase epochs (default: 3, max: 50)
       "learning_rate_multiplier": 0.5,  # Reduce if overfitting
       "batch_size": 2  # Increase for stability
   }
   ```
3. **Improve data quality**:
   - Ensure consistent formatting
   - Remove contradictory examples
   - Balance example distribution
   - Add more edge cases
4. **Check validation loss**: Should decrease with each epoch
5. **Try a larger model**: GPT-4 may perform better than GPT-3.5 for complex tasks

#### 4. API Key or Authentication Errors

**Error:**
```
Error: Incorrect API key provided
Error: You do not have access to fine-tuning
```

**Solutions:**
- Verify your API key is correct in `.env`
- Check you have fine-tuning access: https://platform.openai.com/settings/organization/limits
- Ensure your organization has billing enabled
- Try regenerating your API key

#### 5. File Upload Timeout

**Error:**
```
Error: Request timeout during file upload
```

**Solutions:**
- Check file size (max 512 MB)
- Reduce file size by splitting into smaller batches
- Check network connection
- Retry with exponential backoff:
  ```python
  from src.utils.retry import upload_with_retry
  file_id = upload_with_retry(file_path, max_retries=3)
  ```

#### 6. Out of Memory or Performance Issues

**Symptoms:**
- Slow data processing
- Script crashes during data preparation

**Solutions:**
- Process data in chunks:
  ```python
  processor.prepare_sft_data(
      input_file="large_dataset.json",
      output_file="training.jsonl",
      chunk_size=1000
  )
  ```
- Use streaming mode for large files
- Increase system memory or use a machine with more RAM
- Enable logging to identify bottlenecks:
  ```python
  import logging
  logging.basicConfig(level=logging.DEBUG)
  ```

### Getting Help

If you encounter issues not covered here:

1. Check the [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
2. Search existing [GitHub Issues](https://github.com/yourusername/openai-llm-fine-tuning/issues)
3. Review the [CHANGELOG.md](CHANGELOG.md) for known issues
4. Enable debug logging: `export LOG_LEVEL=DEBUG`
5. Run diagnostics: `python scripts/diagnose.py`
6. Open a new issue with:
   - Your Python version
   - Error messages and stack traces
   - Minimal reproducible example
   - Anonymized data sample (if relevant)

## FAQ

### General Questions

**Q: How much does fine-tuning cost?**

A: Costs vary by model and dataset size. For GPT-3.5-turbo:
- Training: ~$0.008 per 1K tokens
- Usage: ~$0.012 per 1K input tokens, ~$0.016 per 1K output tokens

Example: Fine-tuning on 100K tokens for 3 epochs costs ~$2.40.

Use the built-in estimator:
```python
from src.utils.cost_estimator import estimate_cost
cost = estimate_cost(model="gpt-3.5-turbo", training_tokens=100000, epochs=3)
```

**Q: How many training examples do I need?**

A:
- Minimum: 10 examples (OpenAI requirement)
- Recommended: 50-100 examples for simple tasks
- Ideal: 500-1000+ examples for complex or diverse tasks
- Quality > Quantity: 100 high-quality examples often beat 1000 poor ones

**Q: How long does fine-tuning take?**

A:
- GPT-3.5-turbo: 10-30 minutes for 100-500 examples
- GPT-4: 1-2 hours for 100-500 examples
- Varies based on dataset size, epochs, and queue times

**Q: Can I cancel a fine-tuning job?**

A: Yes, use:
```python
from src.fine_tuning.supervised import SupervisedFineTuner
tuner = SupervisedFineTuner()
tuner.cancel_job(job_id="ftjob-xxx")
```
Note: You'll still be charged for completed training time.

**Q: Can I fine-tune on proprietary/sensitive data?**

A: Yes, OpenAI states that fine-tuning data is not used to train other models. However:
- Review [OpenAI's data usage policies](https://openai.com/policies/usage-policies)
- Consider data anonymization
- Remove any PII (Personal Identifiable Information)
- Implement proper access controls

**Q: How do I know if fine-tuning is working?**

A: Monitor these metrics:
1. **Training loss**: Should decrease consistently
2. **Validation loss**: Should decrease without large increases (indicates overfitting)
3. **Test outputs**: Compare fine-tuned vs base model on held-out examples
4. **Task accuracy**: Measure performance on your specific use case

### Technical Questions

**Q: What's the difference between supervised, vision, and preference fine-tuning?**

A:
- **Supervised (SFT)**: Train on input-output pairs for specific tasks
- **Vision**: Fine-tune multimodal models on image+text data
- **Preference**: Train on ranked outputs to align with preferences (RLHF-style)

**Q: Can I fine-tune on multiple GPUs or in parallel?**

A: OpenAI's API handles infrastructure. You can:
- Submit multiple jobs simultaneously
- Each job runs independently
- No need to manage GPUs yourself

**Q: Can I download my fine-tuned model?**

A: No, fine-tuned models are hosted by OpenAI and accessed via API only. You cannot download model weights.

**Q: What happens if I delete my training file?**

A: Once training starts, deleting the file from OpenAI's servers won't affect the fine-tuned model. However, keep local backups for:
- Retraining or updates
- Debugging issues
- Documentation

**Q: Can I resume a failed fine-tuning job?**

A: No, you need to start a new job. However:
- You won't be charged for failed jobs
- Previous file uploads can be reused
- Check failure reasons before retrying

**Q: How do I update a fine-tuned model with new data?**

A: Two approaches:
1. **Retrain from scratch**: Combine old + new data and create new fine-tuning job
2. **Incremental training**: Fine-tune the already fine-tuned model (experimental, check OpenAI docs)

**Q: What's the maximum file size for training data?**

A:
- File size: Up to 512 MB
- Token count: Up to 50M tokens for GPT-3.5-turbo
- If exceeding limits, split data or sample strategically

## Performance Expectations

### Training Time

| Model | Examples | Epochs | Avg. Time | Token Count |
|-------|----------|--------|-----------|-------------|
| GPT-3.5-turbo | 100 | 3 | 10-15 min | ~30K tokens |
| GPT-3.5-turbo | 500 | 3 | 20-30 min | ~150K tokens |
| GPT-3.5-turbo | 1000 | 3 | 40-60 min | ~300K tokens |
| GPT-4o-mini | 100 | 3 | 15-25 min | ~30K tokens |
| GPT-4 | 100 | 3 | 1-2 hours | ~30K tokens |

*Times are approximate and vary based on queue times and system load*

### Model Performance

**Expected Improvements After Fine-Tuning:**
- **Task-Specific Accuracy**: 20-40% improvement on domain-specific tasks
- **Consistency**: More consistent formatting and style adherence
- **Response Quality**: Better alignment with desired output patterns
- **Reduced Prompting**: Less need for complex few-shot examples

**When Fine-Tuning May Not Help:**
- General knowledge questions (use RAG instead)
- Tasks requiring recent information
- Very complex reasoning (may need GPT-4 base model)
- Extremely diverse use cases (consider prompt engineering)

### Cost Optimization Tips

1. **Start Small**: Test with 50-100 examples before scaling
2. **Use Validation Sets**: Detect overfitting early
3. **Optimize Epochs**: More isn't always better (typically 3-5 epochs)
4. **Choose Right Model**: GPT-3.5 is often sufficient and 10x cheaper than GPT-4
5. **Reuse Files**: Upload training files once, use for multiple jobs

## Security Best Practices

### API Key Management

```bash
# ✅ Good: Use environment variables
export OPENAI_API_KEY="sk-proj-..."

# ✅ Good: Use .env files (never commit them!)
echo "OPENAI_API_KEY=sk-proj-..." >> .env

# ❌ Bad: Hardcode keys in code
api_key = "sk-proj-..."  # NEVER DO THIS
```

### Data Privacy

1. **Sanitize Training Data**:
   ```python
   from src.data.privacy import sanitize_data

   # Remove PII before training
   sanitized = sanitize_data(
       input_file="raw_data.json",
       remove_emails=True,
       remove_phone_numbers=True,
       remove_names=True
   )
   ```

2. **Data Retention**:
   - Fine-tuning data is stored by OpenAI for training purposes
   - Can be deleted after training via API
   - Keep local backups encrypted

3. **Access Control**:
   - Use organization-level API keys
   - Implement role-based access control (RBAC)
   - Audit API key usage regularly

### Deployment Security

1. **API Server**:
   ```python
   # Use authentication middleware
   from src.deployment.auth import require_api_key

   app.add_middleware(require_api_key)
   ```

2. **Rate Limiting**:
   ```python
   from slowapi import Limiter

   limiter = Limiter(key_func=get_remote_address)
   app.state.limiter = limiter

   @app.post("/v1/chat/completions")
   @limiter.limit("10/minute")
   async def chat(request: Request):
       ...
   ```

3. **Input Validation**:
   - Sanitize user inputs
   - Implement max token limits
   - Validate request formats

### Compliance Considerations

- **GDPR**: Implement data deletion and export capabilities
- **SOC 2**: Follow OpenAI's SOC 2 Type 2 compliance
- **HIPAA**: For healthcare data, review OpenAI's BAA (Business Associate Agreement)
- **Data Residency**: OpenAI processes data in US data centers

## Contributing

Contributions are welcome! We appreciate your help in making this project better.

### How to Contribute

1. **Fork the repository**
   ```bash
   git clone https://github.com/yourusername/openai-llm-fine-tuning.git
   cd openai-llm-fine-tuning
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/amazing-feature
   ```

3. **Make your changes**
   - Follow the existing code style (Black formatting)
   - Add tests for new functionality
   - Update documentation as needed

4. **Run tests and linting**
   ```bash
   # Run tests
   pytest tests/

   # Run linting
   black src/ tests/
   flake8 src/ tests/
   mypy src/

   # Run pre-commit hooks
   pre-commit run --all-files
   ```

5. **Commit your changes**
   ```bash
   git add .
   git commit -m "Add amazing feature"
   ```

6. **Push and create a Pull Request**
   ```bash
   git push origin feature/amazing-feature
   ```
   Then open a PR on GitHub with:
   - Clear description of changes
   - Link to any related issues
   - Screenshots (if applicable)

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run in development mode
python -m src.deployment.api --reload
```

### Contribution Guidelines

- Write clear, descriptive commit messages
- Follow [Conventional Commits](https://www.conventionalcommits.org/)
- Add docstrings to all functions and classes
- Maintain test coverage above 80%
- Update CHANGELOG.md for significant changes

See [CONTRIBUTING.md](CONTRIBUTING.md) for detailed guidelines.

## Resources

### Official Documentation
- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning) - Official documentation
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference/fine-tuning) - API endpoints
- [Best Practices for Fine-Tuning](https://platform.openai.com/docs/guides/fine-tuning/preparing-your-dataset) - Data preparation tips
- [OpenAI Cookbook](https://cookbook.openai.com/) - Code examples and guides

### Additional Resources
- [Project Documentation](docs/) - Detailed guides and tutorials
- [Example Notebooks](notebooks/) - Interactive Jupyter notebooks
- [GETTING_STARTED.md](GETTING_STARTED.md) - Step-by-step beginner guide
- [PROJECT_STRUCTURE.md](PROJECT_STRUCTURE.md) - Codebase architecture
- [CHANGELOG.md](CHANGELOG.md) - Version history and updates

### Community & Support
- [GitHub Discussions](https://github.com/yourusername/openai-llm-fine-tuning/discussions) - Ask questions
- [Issues](https://github.com/yourusername/openai-llm-fine-tuning/issues) - Report bugs
- [OpenAI Community Forum](https://community.openai.com/) - Official forum
- [OpenAI Discord](https://discord.gg/openai) - Chat with other developers

### Tools & Libraries
- [tiktoken](https://github.com/openai/tiktoken) - Token counting library
- [OpenAI Python SDK](https://github.com/openai/openai-python) - Official Python client
- [Weights & Biases](https://wandb.ai/) - Experiment tracking (optional integration)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **OpenAI** for providing the fine-tuning API and comprehensive documentation
- **The open-source community** for inspiration, tools, and feedback
- **Contributors** who have helped improve this project (see [Contributors](https://github.com/yourusername/openai-llm-fine-tuning/graphs/contributors))

## Star History

If you find this project helpful, please consider giving it a star! ⭐

[![Star History Chart](https://api.star-history.com/svg?repos=yourusername/openai-llm-fine-tuning&type=Date)](https://star-history.com/#yourusername/openai-llm-fine-tuning&Date)

## Citation

If you use this repository in your research or project, please cite:

```bibtex
@misc{openai-llm-finetuning,
  author = {Your Name},
  title = {OpenAI LLM Fine-Tuning Showcase},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/openai-llm-fine-tuning}
}
```

---

## Summary

This repository provides everything you need to fine-tune OpenAI's language models:

✅ **Data Processing** - Tools to prepare and validate training data
✅ **Fine-Tuning** - Support for supervised, vision, and preference-based tuning
✅ **Monitoring** - Real-time tracking of training progress
✅ **Deployment** - Production-ready API with Docker support
✅ **Best Practices** - Security, performance, and cost optimization guidelines
✅ **Examples** - Interactive notebooks and real-world use cases

**Get started in 5 minutes:** [Quick Start](#quick-start)
**Need help?** Check the [FAQ](#faq) or [open an issue](https://github.com/yourusername/openai-llm-fine-tuning/issues)

---

<p align="center">
  Made with ❤️ by the OpenAI community
</p>

<p align="center">
  <sub>For questions or feedback, please <a href="https://github.com/yourusername/openai-llm-fine-tuning/issues/new">open an issue</a></sub>
</p>
