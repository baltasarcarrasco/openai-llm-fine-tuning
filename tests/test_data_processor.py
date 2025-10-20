"""Tests for data processing utilities."""

import json
import pytest
from pathlib import Path
from src.data.data_processor import DataProcessor


@pytest.fixture
def temp_json_file(tmp_path):
    """Create a temporary JSON file for testing."""
    data = [
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"}
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "How are you?"},
                {"role": "assistant", "content": "I'm doing well!"}
            ]
        }
    ]

    file_path = tmp_path / "test.json"
    with open(file_path, "w") as f:
        json.dump(data, f)

    return file_path


@pytest.fixture
def temp_jsonl_file(tmp_path):
    """Create a temporary JSONL file for testing."""
    data = [
        {"messages": [{"role": "user", "content": "Hello"}]},
        {"messages": [{"role": "user", "content": "World"}]},
    ]

    file_path = tmp_path / "test.jsonl"
    with open(file_path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    return file_path


def test_data_processor_init():
    """Test DataProcessor initialization."""
    processor = DataProcessor()
    assert processor is not None


def test_prepare_sft_data_json(temp_json_file, tmp_path):
    """Test preparing SFT data from JSON."""
    processor = DataProcessor()
    output_file = tmp_path / "output.jsonl"

    result = processor.prepare_sft_data(
        input_file=temp_json_file,
        output_file=output_file
    )

    assert result.exists()
    assert result == output_file

    # Verify content
    with open(output_file, "r") as f:
        lines = f.readlines()
        assert len(lines) == 2


def test_count_tokens_estimate(temp_jsonl_file):
    """Test token counting estimation."""
    processor = DataProcessor()
    stats = processor.count_tokens_estimate(temp_jsonl_file)

    assert stats["examples"] == 2
    assert stats["estimated_tokens"] > 0
    assert "avg_tokens_per_example" in stats


def test_split_dataset(temp_jsonl_file, tmp_path):
    """Test dataset splitting."""
    processor = DataProcessor()

    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"

    processor.split_dataset(
        input_file=temp_jsonl_file,
        train_file=train_file,
        val_file=val_file,
        val_split=0.5,
        shuffle=False
    )

    assert train_file.exists()
    assert val_file.exists()


def test_create_few_shot_examples(tmp_path):
    """Test creating few-shot examples."""
    processor = DataProcessor()
    output_file = tmp_path / "few_shot.jsonl"

    examples = [
        {"user": "Translate to French: Hello", "assistant": "Bonjour"},
        {"user": "Translate to French: Goodbye", "assistant": "Au revoir"}
    ]

    processor.create_few_shot_examples(
        examples=examples,
        output_file=output_file,
        system_message="You are a translator."
    )

    assert output_file.exists()

    with open(output_file, "r") as f:
        lines = f.readlines()
        assert len(lines) == 2


def test_convert_to_messages():
    """Test message format conversion."""
    processor = DataProcessor()

    # Test with user/assistant format
    item = {"user": "Hello", "assistant": "Hi"}
    messages = processor._convert_to_messages(item)

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[1]["role"] == "assistant"

    # Test with system message
    messages = processor._convert_to_messages(item, system_message="You are helpful")
    assert len(messages) == 3
    assert messages[0]["role"] == "system"
