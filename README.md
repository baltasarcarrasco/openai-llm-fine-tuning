# OpenAI LLM Fine-Tuning Showcase

A comprehensive repository demonstrating various fine-tuning approaches for OpenAI's Large Language Models, including supervised fine-tuning, vision fine-tuning, and preference-based tuning (RLHF-style).

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenAI](https://img.shields.io/badge/OpenAI-API-412991.svg)](https://openai.com/)

## Features

- **Supervised Fine-Tuning (SFT)**: Fine-tune GPT-3.5 and GPT-4 models on custom datasets
- **Vision Fine-Tuning**: Fine-tune GPT-4 Vision models for custom visual tasks
- **Preference-Based Tuning**: Implement RLHF-style fine-tuning with preference datasets
- **Data Processing**: Utilities for preparing and validating training data
- **Deployment**: Containerized deployment with FastAPI
- **Monitoring**: Track fine-tuning jobs and model performance
- **Interactive Notebooks**: Step-by-step Jupyter notebooks for each workflow

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [Fine-Tuning Approaches](#fine-tuning-approaches)
  - [Supervised Fine-Tuning](#supervised-fine-tuning)
  - [Vision Fine-Tuning](#vision-fine-tuning)
  - [Preference-Based Tuning](#preference-based-tuning)
- [Project Structure](#project-structure)
- [Deployment](#deployment)
- [Examples](#examples)
- [Contributing](#contributing)
- [License](#license)

## Installation

### Prerequisites

- Python 3.9 or higher
- OpenAI API key ([Get one here](https://platform.openai.com/api-keys))
- Docker (optional, for containerized deployment)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/baltasarcarrasco/openai-llm-fine-tuning.git
cd openai-llm-fine-tuning
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

## Quick Start

### 1. Prepare Your Data

```python
from src.data.data_processor import DataProcessor

processor = DataProcessor()
training_data = processor.prepare_sft_data(
    input_file="data/raw/conversations.json",
    output_file="data/processed/training.jsonl"
)
```

### 2. Start Fine-Tuning

```python
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner(api_key="your-api-key")
job = tuner.create_fine_tuning_job(
    training_file="data/processed/training.jsonl",
    model="gpt-3.5-turbo",
    suffix="my-custom-model"
)
```

### 3. Deploy Your Model

```bash
docker-compose up -d
```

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

1. **Data Quality**: Ensure high-quality, diverse training examples (50-500+ examples)
2. **Data Format**: Follow OpenAI's JSONL format specifications
3. **Validation**: Always validate your data before uploading
4. **Monitoring**: Track training metrics and validation loss
5. **Testing**: Test fine-tuned models thoroughly before deployment
6. **Versioning**: Keep track of model versions and training configurations

## Troubleshooting

### Common Issues

**Issue: "Invalid training file format"**
- Solution: Use `DataProcessor.validate()` to check your data format

**Issue: "Training job failed"**
- Solution: Check job events with `JobMonitor.get_events()`

**Issue: "Model not performing well"**
- Solution: Increase training examples, adjust hyperparameters, or try more epochs

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Resources

- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [Best Practices for Fine-Tuning](https://platform.openai.com/docs/guides/fine-tuning/preparing-your-dataset)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- OpenAI for providing the fine-tuning API
- The open-source community for inspiration and tools

## Citation

If you use this repository in your research or project, please cite:

```bibtex
@misc{openai-llm-finetuning,
  author = {Your Name},
  title = {OpenAI LLM Fine-Tuning Showcase},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/baltasarcarrasco/openai-llm-fine-tuning}
}
```
