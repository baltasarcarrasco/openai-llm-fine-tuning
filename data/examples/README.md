# Example Datasets

This directory contains example datasets for different fine-tuning use cases.

## Available Examples

### 1. Customer Support (`customer_support.jsonl`)

A customer support chatbot trained to handle common inquiries for a SaaS company.

**Use case**: Fine-tune a model to provide consistent, helpful customer support responses.

**Training command**:
```python
from src.fine_tuning.supervised import SupervisedFineTuner

tuner = SupervisedFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/customer_support.jsonl",
    model="gpt-3.5-turbo",
    suffix="customer-support"
)
```

### 2. Code Assistant (`code_assistant.jsonl`)

A Python programming assistant that provides clear, well-documented code solutions.

**Use case**: Fine-tune a model to answer programming questions in a specific style.

**Training command**:
```python
tuner = SupervisedFineTuner()
job = tuner.create_fine_tuning_job(
    training_file="data/examples/code_assistant.jsonl",
    model="gpt-4o-mini-2024-07-18",
    suffix="python-assistant"
)
```

## Creating Your Own Datasets

### Format

All training files must be in JSONL format (one JSON object per line):

```json
{
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "User's question here"},
    {"role": "assistant", "content": "Assistant's response here"}
  ]
}
```

### Best Practices

1. **Quantity**: Aim for 50-500+ examples for best results
2. **Quality**: Ensure responses are high-quality and consistent
3. **Diversity**: Cover various scenarios and edge cases
4. **Format**: Follow OpenAI's chat format exactly
5. **System Message**: Use consistent system messages to set behavior

### Validation

Always validate your dataset before training:

```python
from src.data.validators import DataValidator

validator = DataValidator()
is_valid, errors = validator.validate_file("your_data.jsonl")

if not is_valid:
    for error in errors:
        print(error)
```

## Data Preparation Tools

Use the `DataProcessor` to convert various formats to JSONL:

```python
from src.data.data_processor import DataProcessor

processor = DataProcessor()

# From JSON
processor.prepare_sft_data(
    input_file="data.json",
    output_file="training.jsonl",
    system_message="You are a helpful assistant."
)

# From CSV
processor.prepare_sft_data(
    input_file="conversations.csv",
    output_file="training.jsonl"
)
```

## Cost Estimation

Estimate training costs before starting:

```python
from src.utils.monitoring import CostEstimator

stats = processor.count_tokens_estimate("training.jsonl")
cost = CostEstimator.estimate_training_cost(
    model="gpt-3.5-turbo",
    training_tokens=stats["estimated_tokens"],
    epochs=3
)

print(f"Estimated cost: ${cost:.2f}")
```
