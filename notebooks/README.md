# Jupyter Notebooks

Interactive notebooks demonstrating OpenAI LLM fine-tuning workflows.

## Notebooks Overview

### 1. [Supervised Fine-Tuning](01_supervised_fine_tuning.ipynb)
Learn how to fine-tune GPT models on custom conversation datasets.

**What you'll learn:**
- Preparing and validating training data
- Creating fine-tuning jobs
- Monitoring training progress
- Testing fine-tuned models
- Cost estimation

**Use cases:**
- Customer support chatbots
- Domain-specific Q&A
- Code generation
- Content creation

---

### 2. [Vision Fine-Tuning](02_vision_fine_tuning.ipynb)
Fine-tune GPT-4 Vision models for custom visual understanding tasks.

**What you'll learn:**
- Preparing image-text datasets
- Vision-specific data formats
- Fine-tuning GPT-4 Vision
- Testing with images

**Use cases:**
- Image classification
- Visual question answering
- Document analysis
- Medical imaging

---

### 3. [Preference-Based Tuning](03_preference_tuning.ipynb)
Implement RLHF-style fine-tuning using preference datasets.

**What you'll learn:**
- Creating preference datasets
- DPO-style training data
- Aligning models with preferences
- Comparative evaluation

**Use cases:**
- Response quality improvement
- Bias reduction
- Style alignment
- Safety improvements

---

### 4. [Deployment Demo](04_deployment_demo.ipynb)
Deploy and serve fine-tuned models via API.

**What you'll learn:**
- Loading fine-tuned models
- Creating API endpoints
- Handling requests
- Performance optimization

**Use cases:**
- Production deployment
- A/B testing
- Monitoring
- Scaling

---

## Getting Started

### Prerequisites

1. Python 3.9+
2. OpenAI API key
3. Jupyter Lab or Jupyter Notebook

### Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Start Jupyter Lab
jupyter lab

# Or start Jupyter Notebook
jupyter notebook
```

### Using Docker

Run notebooks in an isolated environment:

```bash
docker build -f docker/Dockerfile.notebook -t openai-notebooks .
docker run -p 8888:8888 -v $(pwd):/workspace openai-notebooks
```

Access at `http://localhost:8888`

## Environment Setup

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your-api-key-here
OPENAI_ORG_ID=your-org-id  # Optional
```

## Notebook Order

We recommend going through the notebooks in order:

1. Start with **Supervised Fine-Tuning** to understand the basics
2. Move to **Vision Fine-Tuning** if you need image understanding
3. Explore **Preference-Based Tuning** for advanced alignment
4. Complete with **Deployment Demo** to put models into production

## Tips

- **Run cells sequentially**: Execute cells in order from top to bottom
- **Save job IDs**: Keep track of fine-tuning job IDs for later reference
- **Monitor costs**: Use the cost estimator before starting jobs
- **Test incrementally**: Validate each step before proceeding
- **Keep notebooks running**: Fine-tuning jobs take time; notebooks can poll for status

## Common Issues

### Kernel dies or restarts

- Reduce batch size or data size
- Clear output of previous cells
- Restart kernel and run again

### API errors

- Verify OPENAI_API_KEY is set correctly
- Check your account has available credits
- Ensure you have access to the model you're trying to fine-tune

### Import errors

- Ensure you've installed all requirements
- Check that you're in the correct virtual environment
- Try restarting the kernel

## Additional Resources

- [OpenAI Fine-Tuning Guide](https://platform.openai.com/docs/guides/fine-tuning)
- [Example Datasets](../data/examples/)
- [API Documentation](../src/)
- [Docker Deployment](../docker/README.md)

## Contributing

Have ideas for new notebooks? Please open an issue or submit a pull request!
