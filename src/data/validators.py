"""Data validation utilities for fine-tuning datasets."""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union

from loguru import logger


class DataValidator:
    """
    Validate fine-tuning datasets for OpenAI API compatibility.

    This class checks that training data meets OpenAI's requirements
    for format, structure, and content.
    """

    # OpenAI's requirements
    MIN_EXAMPLES = 10
    RECOMMENDED_EXAMPLES = 50
    MAX_MESSAGE_LENGTH = 100000  # characters

    @staticmethod
    def validate_file(
        file_path: Union[str, Path],
        dataset_type: str = "chat",
    ) -> Tuple[bool, List[str]]:
        """
        Validate a training file for OpenAI fine-tuning.

        Args:
            file_path: Path to the JSONL training file.
            dataset_type: Type of dataset ("chat", "vision").

        Returns:
            Tuple of (is_valid, list_of_errors).

        Example:
            ```python
            validator = DataValidator()
            is_valid, errors = validator.validate_file("training.jsonl")

            if not is_valid:
                for error in errors:
                    print(f"Error: {error}")
            ```
        """
        file_path = Path(file_path)
        errors = []

        if not file_path.exists():
            errors.append(f"File not found: {file_path}")
            return False, errors

        try:
            with open(file_path, "r") as f:
                lines = f.readlines()

            if len(lines) < DataValidator.MIN_EXAMPLES:
                errors.append(
                    f"Too few examples: {len(lines)} "
                    f"(minimum: {DataValidator.MIN_EXAMPLES})"
                )

            if len(lines) < DataValidator.RECOMMENDED_EXAMPLES:
                logger.warning(
                    f"Only {len(lines)} examples. "
                    f"Recommended: {DataValidator.RECOMMENDED_EXAMPLES}+ for better results."
                )

            for i, line in enumerate(lines, 1):
                line_errors = DataValidator._validate_line(
                    line, i, dataset_type
                )
                errors.extend(line_errors)

        except Exception as e:
            errors.append(f"Error reading file: {str(e)}")

        is_valid = len(errors) == 0

        if is_valid:
            logger.info(f"✓ Validation passed: {file_path}")
        else:
            logger.error(f"✗ Validation failed: {len(errors)} errors found")

        return is_valid, errors

    @staticmethod
    def _validate_line(
        line: str,
        line_num: int,
        dataset_type: str,
    ) -> List[str]:
        """
        Validate a single line of the training file.

        Args:
            line: JSON line to validate.
            line_num: Line number (for error reporting).
            dataset_type: Type of dataset.

        Returns:
            List of error messages.
        """
        errors = []

        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            errors.append(f"Line {line_num}: Invalid JSON - {str(e)}")
            return errors

        # Check for required 'messages' field
        if "messages" not in data:
            errors.append(f"Line {line_num}: Missing 'messages' field")
            return errors

        messages = data["messages"]

        if not isinstance(messages, list):
            errors.append(f"Line {line_num}: 'messages' must be a list")
            return errors

        if len(messages) < 2:
            errors.append(
                f"Line {line_num}: At least 2 messages required "
                "(user and assistant)"
            )

        # Validate each message
        has_assistant = False
        for j, msg in enumerate(messages):
            msg_errors = DataValidator._validate_message(
                msg, line_num, j, dataset_type
            )
            errors.extend(msg_errors)

            if msg.get("role") == "assistant":
                has_assistant = True

        if not has_assistant:
            errors.append(
                f"Line {line_num}: At least one assistant message required"
            )

        return errors

    @staticmethod
    def _validate_message(
        message: Dict,
        line_num: int,
        msg_num: int,
        dataset_type: str,
    ) -> List[str]:
        """
        Validate a single message.

        Args:
            message: Message dict to validate.
            line_num: Line number.
            msg_num: Message number within the line.
            dataset_type: Type of dataset.

        Returns:
            List of error messages.
        """
        errors = []

        # Check required fields
        if "role" not in message:
            errors.append(
                f"Line {line_num}, Message {msg_num}: Missing 'role' field"
            )

        if "content" not in message:
            errors.append(
                f"Line {line_num}, Message {msg_num}: Missing 'content' field"
            )
            return errors

        # Validate role
        valid_roles = ["system", "user", "assistant"]
        if message.get("role") not in valid_roles:
            errors.append(
                f"Line {line_num}, Message {msg_num}: "
                f"Invalid role '{message.get('role')}'. "
                f"Must be one of: {', '.join(valid_roles)}"
            )

        # Validate content
        content = message["content"]

        if dataset_type == "chat":
            # For chat, content should be a string
            if not isinstance(content, str):
                errors.append(
                    f"Line {line_num}, Message {msg_num}: "
                    "Content must be a string for chat datasets"
                )
            elif len(content) == 0:
                errors.append(
                    f"Line {line_num}, Message {msg_num}: "
                    "Content cannot be empty"
                )
            elif len(content) > DataValidator.MAX_MESSAGE_LENGTH:
                errors.append(
                    f"Line {line_num}, Message {msg_num}: "
                    f"Content too long ({len(content)} chars, "
                    f"max: {DataValidator.MAX_MESSAGE_LENGTH})"
                )

        elif dataset_type == "vision":
            # For vision, content can be string or list
            if isinstance(content, str):
                if len(content) == 0:
                    errors.append(
                        f"Line {line_num}, Message {msg_num}: "
                        "Content cannot be empty"
                    )
            elif isinstance(content, list):
                # Validate vision content structure
                has_text = False
                has_image = False

                for item in content:
                    if not isinstance(item, dict):
                        errors.append(
                            f"Line {line_num}, Message {msg_num}: "
                            "Content items must be dicts"
                        )
                        continue

                    if "type" not in item:
                        errors.append(
                            f"Line {line_num}, Message {msg_num}: "
                            "Content item missing 'type'"
                        )
                        continue

                    if item["type"] == "text":
                        has_text = True
                        if "text" not in item:
                            errors.append(
                                f"Line {line_num}, Message {msg_num}: "
                                "Text content item missing 'text' field"
                            )

                    elif item["type"] == "image_url":
                        has_image = True
                        if "image_url" not in item:
                            errors.append(
                                f"Line {line_num}, Message {msg_num}: "
                                "Image content item missing 'image_url' field"
                            )

                # Vision messages should have at least one image
                if message.get("role") == "user" and not has_image:
                    logger.warning(
                        f"Line {line_num}, Message {msg_num}: "
                        "Vision dataset user message has no image"
                    )
            else:
                errors.append(
                    f"Line {line_num}, Message {msg_num}: "
                    "Content must be string or list for vision datasets"
                )

        return errors

    @staticmethod
    def get_dataset_stats(file_path: Union[str, Path]) -> Dict:
        """
        Get statistics about a training dataset.

        Args:
            file_path: Path to JSONL file.

        Returns:
            Dict with dataset statistics.
        """
        file_path = Path(file_path)

        with open(file_path, "r") as f:
            lines = f.readlines()

        total_messages = 0
        total_chars = 0
        role_counts = {"system": 0, "user": 0, "assistant": 0}
        message_lengths = []

        for line in lines:
            try:
                data = json.loads(line)
                messages = data.get("messages", [])

                total_messages += len(messages)

                for msg in messages:
                    role = msg.get("role")
                    if role in role_counts:
                        role_counts[role] += 1

                    content = msg.get("content", "")
                    if isinstance(content, str):
                        length = len(content)
                        total_chars += length
                        message_lengths.append(length)

            except json.JSONDecodeError:
                continue

        avg_message_length = total_chars / total_messages if total_messages > 0 else 0

        return {
            "total_examples": len(lines),
            "total_messages": total_messages,
            "total_characters": total_chars,
            "estimated_tokens": total_chars // 4,
            "average_message_length": round(avg_message_length, 2),
            "role_distribution": role_counts,
            "messages_per_example": round(total_messages / len(lines), 2),
        }

    @staticmethod
    def print_validation_report(file_path: Union[str, Path]):
        """
        Print a comprehensive validation report.

        Args:
            file_path: Path to JSONL file.
        """
        from rich.console import Console
        from rich.table import Table
        from rich.panel import Panel

        console = Console()
        file_path = Path(file_path)

        # Validate
        is_valid, errors = DataValidator.validate_file(file_path)

        # Get stats
        stats = DataValidator.get_dataset_stats(file_path)

        # Create report
        console.print(f"\n[bold]Validation Report: {file_path.name}[/bold]\n")

        # Status
        status_color = "green" if is_valid else "red"
        status_text = "✓ VALID" if is_valid else "✗ INVALID"
        console.print(f"[{status_color}]{status_text}[/{status_color}]\n")

        # Errors
        if errors:
            console.print("[bold red]Errors:[/bold red]")
            for error in errors[:10]:  # Show first 10
                console.print(f"  • {error}")
            if len(errors) > 10:
                console.print(f"  ... and {len(errors) - 10} more errors")
            console.print()

        # Stats table
        table = Table(title="Dataset Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green", justify="right")

        table.add_row("Total Examples", str(stats["total_examples"]))
        table.add_row("Total Messages", str(stats["total_messages"]))
        table.add_row("Messages per Example", str(stats["messages_per_example"]))
        table.add_row("Total Characters", f"{stats['total_characters']:,}")
        table.add_row("Estimated Tokens", f"{stats['estimated_tokens']:,}")
        table.add_row("Avg Message Length", f"{stats['average_message_length']:.0f} chars")

        console.print(table)
        console.print()

        # Role distribution
        console.print("[bold]Role Distribution:[/bold]")
        for role, count in stats["role_distribution"].items():
            console.print(f"  {role}: {count}")
