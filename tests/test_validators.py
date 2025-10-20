"""Tests for data validation utilities."""

import json
import pytest
from pathlib import Path
from src.data.validators import DataValidator


@pytest.fixture
def valid_jsonl_file(tmp_path):
    """Create a valid JSONL file for testing."""
    data = [
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"}
            ]
        }
    ] * 15  # Need at least 10 examples

    file_path = tmp_path / "valid.jsonl"
    with open(file_path, "w") as f:
        for item in data:
            f.write(json.dumps(item) + "\n")

    return file_path


@pytest.fixture
def invalid_jsonl_file(tmp_path):
    """Create an invalid JSONL file for testing."""
    file_path = tmp_path / "invalid.jsonl"
    with open(file_path, "w") as f:
        f.write("invalid json\n")
        f.write("{}\n")

    return file_path


def test_validator_init():
    """Test DataValidator initialization."""
    validator = DataValidator()
    assert validator is not None


def test_validate_valid_file(valid_jsonl_file):
    """Test validation of a valid file."""
    validator = DataValidator()
    is_valid, errors = validator.validate_file(valid_jsonl_file)

    assert is_valid
    assert len(errors) == 0


def test_validate_invalid_file(invalid_jsonl_file):
    """Test validation of an invalid file."""
    validator = DataValidator()
    is_valid, errors = validator.validate_file(invalid_jsonl_file)

    assert not is_valid
    assert len(errors) > 0


def test_validate_nonexistent_file():
    """Test validation of a file that doesn't exist."""
    validator = DataValidator()
    is_valid, errors = validator.validate_file("nonexistent.jsonl")

    assert not is_valid
    assert any("not found" in str(err).lower() for err in errors)


def test_get_dataset_stats(valid_jsonl_file):
    """Test getting dataset statistics."""
    validator = DataValidator()
    stats = validator.get_dataset_stats(valid_jsonl_file)

    assert stats["total_examples"] == 15
    assert stats["total_messages"] > 0
    assert "role_distribution" in stats
    assert "user" in stats["role_distribution"]
    assert "assistant" in stats["role_distribution"]


def test_validate_minimum_examples():
    """Test validation of minimum example count."""
    validator = DataValidator()

    # DataValidator.MIN_EXAMPLES should be at least 10
    assert validator.MIN_EXAMPLES >= 10


def test_validate_line_with_missing_messages(tmp_path):
    """Test validation of line with missing messages field."""
    file_path = tmp_path / "missing_messages.jsonl"
    with open(file_path, "w") as f:
        f.write('{"data": "invalid"}\n' * 15)

    validator = DataValidator()
    is_valid, errors = validator.validate_file(file_path)

    assert not is_valid
    assert any("messages" in str(err).lower() for err in errors)
