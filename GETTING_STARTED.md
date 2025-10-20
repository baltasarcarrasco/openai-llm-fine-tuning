# Getting Started with OpenAI LLM Fine-Tuning

This guide will walk you through your first fine-tuning project from start to finish.

## Prerequisites

Before you begin, ensure you have:

1. **Python 3.9 or higher** installed
2. **OpenAI API key** with fine-tuning access ([Get one here](https://platform.openai.com/api-keys))
3. **Available credits** in your OpenAI account (fine-tuning costs money)
4. **Git** for cloning the repository

## Step 1: Installation

### Clone the Repository

```bash
git clone https://github.com/yourusername/openai-llm-fine-tuning.git
cd openai-llm-fine-tuning
```

### Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On macOS/Linux:
source venv/bin/activate
# On Windows:
venv\Scripts\activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

## Step 2: Configure Environment

Create a `.env` file in the project root:

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```env
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_ORG_ID=org-your-org-id  # Optional
```

## Step 3: Validate Example Data

Let's start by validating the example customer support dataset:

```python
from src.data.validators import DataValidator

validator = DataValidator()
validator.print_validation_report("data/examples/customer_support.jsonl")
```

You should see output indicating the dataset is valid with statistics about the data.

## Step 4: Your First Fine-Tuning Job

### Option A: Using Python

```python
from src.fine_tuning.supervised import SupervisedFineTuner
from src.utils.monitoring import CostEstimator
from src.data.data_processor import DataProcessor

# 1. Estimate cost first
processor = DataProcessor()
stats = processor.count_tokens_estimate("data/examples/customer_support.jsonl")

cost = CostEstimator.estimate_training_cost(
    model="gpt-3.5-turbo",
    training_tokens=stats["estimated_tokens"],
    epochs=3
)

print(f"Estimated training cost: ${cost:.2f}")

# 2. Create fine-tuning job
tuner = SupervisedFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/customer_support.jsonl",
    model="gpt-3.5-turbo",
    suffix="my-first-model",
    hyperparameters={"n_epochs": 3}
)

print(f"Job created! ID: {job['id']}")
print(f"Status: {job['status']}")

# 3. Monitor progress
status = tuner.get_job_status(job['id'])
print(f"Current status: {status['status']}")

# 4. Wait for completion (optional)
# final_status = tuner.wait_for_completion(job['id'])
```

### Option B: Using Jupyter Notebook

Open and run the interactive tutorial:

```bash
jupyter lab notebooks/01_supervised_fine_tuning.ipynb
```

## Step 5: Monitor Your Job

### Check Status

```python
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner()
status = tuner.get_job_status("ftjob-xxxxx")  # Your job ID

print(f"Status: {status['status']}")
print(f"Model: {status['fine_tuned_model']}")
```

### Stream Events

```python
from src.utils.monitoring import JobMonitor

monitor = JobMonitor()
monitor.stream_events("ftjob-xxxxx", interval=30)
```

### Check on OpenAI Dashboard

Visit [OpenAI Fine-tuning Dashboard](https://platform.openai.com/finetune) to see your jobs.

## Step 6: Test Your Model

Once training completes (usually 10-30 minutes):

```python
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner()

# Replace with your fine-tuned model ID
model_id = "ft:gpt-3.5-turbo:org:my-first-model:xxxxx"

response = tuner.test_model(
    model=model_id,
    messages=[
        {
            "role": "system",
            "content": "You are a helpful customer support assistant."
        },
        {
            "role": "user",
            "content": "I forgot my password"
        }
    ]
)

print(response)
```

## Step 7: Deploy Your Model

### Option A: Quick Test with API

```python
from src.deployment.model_loader import ModelLoader

loader = ModelLoader()
loader.load_model(model_id, alias="support-bot")

response = loader.generate(
    model="support-bot",
    messages=[{"role": "user", "content": "Hello!"}]
)

print(response.content)
```

### Option B: Production Deployment with Docker

```bash
# Set your model ID in .env
echo "DEFAULT_MODELS=ft:gpt-3.5-turbo:org:suffix:id" >> .env

# Start the API server
docker-compose up -d

# Test the API
curl -X POST "http://localhost:8000/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ft:gpt-3.5-turbo:org:suffix:id",
    "messages": [
      {"role": "user", "content": "Hello!"}
    ]
  }'
```

## What's Next?

### Improve Your Model

1. **Add More Training Data**: 50-500+ examples work best
2. **Diversify Examples**: Cover edge cases and various scenarios
3. **Refine Responses**: Ensure consistency in style and quality
4. **Validate Results**: Test on a separate validation set

### Explore Other Features

- **Vision Fine-Tuning**: Fine-tune GPT-4 Vision for image tasks
  - See `notebooks/02_vision_fine_tuning.ipynb`

- **Preference-Based Tuning**: Align models with human preferences
  - See `notebooks/03_preference_tuning.ipynb`

- **Production Deployment**: Scale your API with Docker and Kubernetes
  - See `docker/README.md`

### Advanced Topics

- **Hyperparameter Tuning**: Experiment with epochs, batch size, learning rate
- **Data Augmentation**: Generate variations of training examples
- **A/B Testing**: Compare fine-tuned vs base models
- **Monitoring**: Track model performance in production

## Common Issues

### "Invalid API key"
- Check that your API key is correct in `.env`
- Ensure the key has fine-tuning access

### "Insufficient credits"
- Add credits to your OpenAI account
- Check pricing at [OpenAI Pricing](https://openai.com/pricing)

### "Training file validation failed"
- Use `DataValidator` to check your data format
- Ensure you have at least 10 examples
- Check that all messages have role and content fields

### "Job failed during training"
- Check job events: `tuner.get_job_events(job_id)`
- Verify your training data quality
- Try reducing the number of epochs

## Getting Help

- **Documentation**: Check the [README.md](README.md)
- **Examples**: See `data/examples/` for sample datasets
- **Notebooks**: Interactive tutorials in `notebooks/`
- **Issues**: Report bugs on [GitHub Issues](https://github.com/yourusername/openai-llm-fine-tuning/issues)

## Cost Management

### Before Training
- Use `CostEstimator` to estimate costs
- Start with small datasets for testing
- Use `gpt-3.5-turbo` (cheaper) before `gpt-4`

### During Training
- Monitor job status regularly
- Cancel jobs if issues arise: `tuner.cancel_job(job_id)`

### After Training
- Delete unused fine-tuned models
- Archive training data
- Track inference costs

## Best Practices

1. **Start Small**: Begin with 50-100 examples
2. **Validate Early**: Check data format before uploading
3. **Monitor Closely**: Watch for training failures
4. **Test Thoroughly**: Compare with base model
5. **Iterate Often**: Refine based on results
6. **Document Everything**: Keep track of experiments

## Success Checklist

- [ ] API key configured
- [ ] Dependencies installed
- [ ] Example data validated
- [ ] First job created
- [ ] Training completed
- [ ] Model tested
- [ ] Results compared with base model
- [ ] Deployment considered

## Resources

- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)
- [Project README](README.md)
- [Contributing Guide](CONTRIBUTING.md)

Happy fine-tuning! 🚀
