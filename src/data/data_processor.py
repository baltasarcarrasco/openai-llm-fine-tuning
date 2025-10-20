"""Data processing utilities for preparing fine-tuning datasets."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from loguru import logger


class DataProcessor:
    """
    Process and prepare data for OpenAI fine-tuning.

    This class provides utilities to convert various data formats into
    the JSONL format required by OpenAI's fine-tuning API.
    """

    @staticmethod
    def prepare_sft_data(
        input_file: Union[str, Path],
        output_file: Union[str, Path],
        system_message: Optional[str] = None,
    ) -> Path:
        """
        Prepare supervised fine-tuning data from various input formats.

        Supported input formats:
        - JSON: List of conversation objects
        - CSV: Columns for user/assistant messages
        - JSONL: Already in correct format (will validate)

        Args:
            input_file: Path to input data file.
            output_file: Path to output JSONL file.
            system_message: Optional system message to add to all conversations.

        Returns:
            Path to the created output file.

        Expected JSON format:
        ```json
        [
            {
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi there!"}
                ]
            },
            ...
        ]
        ```

        Or simplified format:
        ```json
        [
            {
                "user": "Hello",
                "assistant": "Hi there!"
            },
            ...
        ]
        ```
        """
        input_file = Path(input_file)
        output_file = Path(output_file)

        if not input_file.exists():
            raise FileNotFoundError(f"Input file not found: {input_file}")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        suffix = input_file.suffix.lower()

        if suffix == ".json":
            data = DataProcessor._load_json(input_file)
        elif suffix == ".csv":
            data = DataProcessor._load_csv(input_file)
        elif suffix == ".jsonl":
            data = DataProcessor._load_jsonl(input_file)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")

        # Convert to OpenAI format
        converted_data = []
        for item in data:
            messages = DataProcessor._convert_to_messages(item, system_message)
            converted_data.append({"messages": messages})

        # Write to JSONL
        with open(output_file, "w") as f:
            for item in converted_data:
                f.write(json.dumps(item) + "\n")

        logger.info(f"Prepared {len(converted_data)} examples")
        logger.info(f"Output saved to: {output_file}")

        return output_file

    @staticmethod
    def _load_json(file_path: Path) -> List[Dict]:
        """Load data from JSON file."""
        with open(file_path, "r") as f:
            data = json.load(f)

        if not isinstance(data, list):
            data = [data]

        return data

    @staticmethod
    def _load_csv(file_path: Path) -> List[Dict]:
        """Load data from CSV file."""
        df = pd.read_csv(file_path)
        return df.to_dict(orient="records")

    @staticmethod
    def _load_jsonl(file_path: Path) -> List[Dict]:
        """Load data from JSONL file."""
        data = []
        with open(file_path, "r") as f:
            for line in f:
                data.append(json.loads(line))
        return data

    @staticmethod
    def _convert_to_messages(
        item: Dict,
        system_message: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Convert various formats to OpenAI messages format.

        Args:
            item: Data item to convert.
            system_message: Optional system message to prepend.

        Returns:
            List of message dicts.
        """
        messages = []

        # Add system message if provided
        if system_message:
            messages.append({"role": "system", "content": system_message})

        # Check if already in correct format
        if "messages" in item:
            messages.extend(item["messages"])
        # Handle simplified format
        elif "user" in item and "assistant" in item:
            messages.append({"role": "user", "content": item["user"]})
            messages.append({"role": "assistant", "content": item["assistant"]})
        # Handle conversation format
        elif "conversation" in item:
            for msg in item["conversation"]:
                messages.append(msg)
        # Handle prompt/completion format
        elif "prompt" in item and "completion" in item:
            messages.append({"role": "user", "content": item["prompt"]})
            messages.append({"role": "assistant", "content": item["completion"]})
        else:
            raise ValueError(f"Unsupported data format: {item.keys()}")

        return messages

    @staticmethod
    def split_dataset(
        input_file: Union[str, Path],
        train_file: Union[str, Path],
        val_file: Union[str, Path],
        val_split: float = 0.1,
        shuffle: bool = True,
    ):
        """
        Split a dataset into training and validation sets.

        Args:
            input_file: Path to input JSONL file.
            train_file: Path to output training file.
            val_file: Path to output validation file.
            val_split: Fraction of data to use for validation.
            shuffle: Whether to shuffle before splitting.
        """
        input_file = Path(input_file)
        train_file = Path(train_file)
        val_file = Path(val_file)

        # Load data
        data = DataProcessor._load_jsonl(input_file)

        # Shuffle if requested
        if shuffle:
            import random
            random.shuffle(data)

        # Split
        val_size = int(len(data) * val_split)
        val_data = data[:val_size]
        train_data = data[val_size:]

        # Write splits
        train_file.parent.mkdir(parents=True, exist_ok=True)
        val_file.parent.mkdir(parents=True, exist_ok=True)

        with open(train_file, "w") as f:
            for item in train_data:
                f.write(json.dumps(item) + "\n")

        with open(val_file, "w") as f:
            for item in val_data:
                f.write(json.dumps(item) + "\n")

        logger.info(f"Split into {len(train_data)} training and {len(val_data)} validation examples")

    @staticmethod
    def create_few_shot_examples(
        examples: List[Dict[str, str]],
        output_file: Union[str, Path],
        system_message: Optional[str] = None,
    ):
        """
        Create training data from few-shot examples.

        Args:
            examples: List of dicts with 'user' and 'assistant' keys.
            output_file: Path to output JSONL file.
            system_message: Optional system message.

        Example:
            ```python
            examples = [
                {
                    "user": "Translate to French: Hello",
                    "assistant": "Bonjour"
                },
                {
                    "user": "Translate to French: Goodbye",
                    "assistant": "Au revoir"
                }
            ]
            processor.create_few_shot_examples(examples, "training.jsonl")
            ```
        """
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            for example in examples:
                messages = []

                if system_message:
                    messages.append({"role": "system", "content": system_message})

                messages.append({"role": "user", "content": example["user"]})
                messages.append({"role": "assistant", "content": example["assistant"]})

                f.write(json.dumps({"messages": messages}) + "\n")

        logger.info(f"Created {len(examples)} few-shot examples in {output_file}")

    @staticmethod
    def augment_data(
        input_file: Union[str, Path],
        output_file: Union[str, Path],
        augmentation_func: callable,
    ):
        """
        Augment training data using a custom function.

        Args:
            input_file: Path to input JSONL file.
            output_file: Path to output JSONL file.
            augmentation_func: Function that takes a data item and returns
                              a list of augmented items.

        Example:
            ```python
            def augment_with_variations(item):
                # Return original + variations
                return [item, variation1, variation2]

            processor.augment_data(
                "training.jsonl",
                "augmented_training.jsonl",
                augment_with_variations
            )
            ```
        """
        input_file = Path(input_file)
        output_file = Path(output_file)

        data = DataProcessor._load_jsonl(input_file)

        augmented_data = []
        for item in data:
            augmented_items = augmentation_func(item)
            augmented_data.extend(augmented_items)

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            for item in augmented_data:
                f.write(json.dumps(item) + "\n")

        logger.info(
            f"Augmented {len(data)} examples to {len(augmented_data)} examples"
        )

    @staticmethod
    def count_tokens_estimate(file_path: Union[str, Path]) -> Dict[str, int]:
        """
        Estimate token count for a training file.

        This is a rough estimate using the rule of thumb:
        1 token ≈ 4 characters for English text.

        Args:
            file_path: Path to JSONL file.

        Returns:
            Dict with token count statistics.
        """
        file_path = Path(file_path)
        data = DataProcessor._load_jsonl(file_path)

        total_chars = 0
        total_messages = 0

        for item in data:
            messages = item.get("messages", [])
            total_messages += len(messages)

            for msg in messages:
                content = msg.get("content", "")
                if isinstance(content, str):
                    total_chars += len(content)
                elif isinstance(content, list):
                    # Handle vision format
                    for part in content:
                        if part.get("type") == "text":
                            total_chars += len(part.get("text", ""))

        estimated_tokens = total_chars // 4

        return {
            "examples": len(data),
            "total_messages": total_messages,
            "total_characters": total_chars,
            "estimated_tokens": estimated_tokens,
            "avg_tokens_per_example": estimated_tokens // len(data) if data else 0,
        }

    @staticmethod
    def preview_data(
        file_path: Union[str, Path],
        num_examples: int = 3,
    ):
        """
        Preview examples from a training file.

        Args:
            file_path: Path to JSONL file.
            num_examples: Number of examples to display.
        """
        from rich.console import Console
        from rich.panel import Panel
        from rich.syntax import Syntax

        console = Console()
        file_path = Path(file_path)

        data = DataProcessor._load_jsonl(file_path)

        console.print(f"\n[bold]Preview of {file_path.name}[/bold]")
        console.print(f"Total examples: {len(data)}\n")

        for i, item in enumerate(data[:num_examples], 1):
            json_str = json.dumps(item, indent=2)
            syntax = Syntax(json_str, "json", theme="monokai", line_numbers=True)

            panel = Panel(
                syntax,
                title=f"Example {i}",
                border_style="blue",
            )

            console.print(panel)
