"""Preference-based fine-tuning (RLHF-style) for OpenAI models."""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from openai import OpenAI
from loguru import logger


class PreferenceFineTuner:
    """
    Preference-based fine-tuning handler for OpenAI models.

    This class provides methods to fine-tune models using preference/comparison
    datasets, similar to RLHF (Reinforcement Learning from Human Feedback).

    Note: OpenAI's API doesn't directly support RLHF, but we can simulate it
    by creating training data from preference comparisons.

    Example:
        ```python
        tuner = PreferenceFineTuner(api_key="your-api-key")

        # Create training data from preferences
        tuner.create_training_from_preferences(
            preferences_file="data/preferences.json",
            output_file="data/processed/preference_training.jsonl"
        )

        # Fine-tune on the generated data
        job = tuner.create_fine_tuning_job(
            training_file="data/processed/preference_training.jsonl",
            model="gpt-4o-mini-2024-07-18"
        )
        ```
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
    ):
        """
        Initialize the preference fine-tuner.

        Args:
            api_key: OpenAI API key. If None, will look for OPENAI_API_KEY env var.
            organization: OpenAI organization ID (optional).
        """
        self.client = OpenAI(api_key=api_key, organization=organization)
        logger.info("Initialized PreferenceFineTuner")

    def create_training_from_preferences(
        self,
        preferences_file: Union[str, Path],
        output_file: Union[str, Path],
        include_rejected: bool = False,
    ):
        """
        Convert preference data to training data.

        The preference file should contain comparisons where one response is
        preferred over another for the same prompt.

        Expected format:
        ```json
        [
            {
                "prompt": "Explain quantum computing",
                "chosen": "Quantum computing uses quantum mechanics...",
                "rejected": "It's complicated computer stuff...",
                "metadata": {"category": "science"}
            },
            ...
        ]
        ```

        Args:
            preferences_file: Path to preferences JSON file.
            output_file: Output JSONL file for training.
            include_rejected: If True, include rejected examples as negative samples.

        The output will be in OpenAI's chat format with the chosen responses.
        """
        preferences_file = Path(preferences_file)
        output_file = Path(output_file)

        if not preferences_file.exists():
            raise FileNotFoundError(f"Preferences file not found: {preferences_file}")

        with open(preferences_file, "r") as f:
            preferences = json.load(f)

        logger.info(f"Converting {len(preferences)} preference pairs to training data")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            for pref in preferences:
                # Create example with chosen response
                chosen_example = {
                    "messages": [
                        {"role": "user", "content": pref["prompt"]},
                        {"role": "assistant", "content": pref["chosen"]},
                    ]
                }

                f.write(json.dumps(chosen_example) + "\n")

                # Optionally include rejected as what NOT to do
                # (with a prefix to indicate it's a negative example)
                if include_rejected and pref.get("rejected"):
                    rejected_example = {
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are being shown an example of a poor response to avoid."
                            },
                            {"role": "user", "content": pref["prompt"]},
                            {
                                "role": "assistant",
                                "content": f"[POOR EXAMPLE - DO NOT EMULATE] {pref['rejected']}"
                            },
                            {
                                "role": "user",
                                "content": "Now provide a better response:"
                            },
                            {"role": "assistant", "content": pref["chosen"]},
                        ]
                    }

                    f.write(json.dumps(rejected_example) + "\n")

        logger.info(f"Training data saved to: {output_file}")

    def create_dpo_style_dataset(
        self,
        preferences_file: Union[str, Path],
        output_file: Union[str, Path],
    ):
        """
        Create a DPO (Direct Preference Optimization) style dataset.

        This format explicitly teaches the model to prefer one response over another
        by contrasting them in the training data.

        Args:
            preferences_file: Path to preferences JSON file.
            output_file: Output JSONL file for training.
        """
        preferences_file = Path(preferences_file)
        output_file = Path(output_file)

        with open(preferences_file, "r") as f:
            preferences = json.load(f)

        logger.info(f"Creating DPO-style dataset from {len(preferences)} preferences")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            for pref in preferences:
                # Create an example that shows both responses and teaches preference
                example = {
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are being trained to provide high-quality responses. "
                                "You will see two responses to the same prompt. "
                                "Learn to produce responses like Response A, not Response B."
                            )
                        },
                        {"role": "user", "content": pref["prompt"]},
                        {
                            "role": "assistant",
                            "content": (
                                f"Response A (Preferred): {pref['chosen']}\n\n"
                                f"Response B (Not Preferred): {pref['rejected']}\n\n"
                                f"The preferred response is Response A."
                            )
                        },
                        {
                            "role": "user",
                            "content": f"Now respond to this: {pref['prompt']}"
                        },
                        {"role": "assistant", "content": pref["chosen"]},
                    ]
                }

                f.write(json.dumps(example) + "\n")

        logger.info(f"DPO-style dataset saved to: {output_file}")

    def upload_training_file(self, file_path: Union[str, Path]) -> str:
        """
        Upload a training file to OpenAI.

        Args:
            file_path: Path to the JSONL training file.

        Returns:
            The file ID for use in fine-tuning.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Training file not found: {file_path}")

        logger.info(f"Uploading training file: {file_path}")

        with open(file_path, "rb") as f:
            response = self.client.files.create(
                file=f,
                purpose="fine-tune"
            )

        logger.info(f"File uploaded successfully. File ID: {response.id}")
        return response.id

    def create_fine_tuning_job(
        self,
        training_file: Union[str, Path],
        model: str = "gpt-4o-mini-2024-07-18",
        validation_file: Optional[Union[str, Path]] = None,
        suffix: Optional[str] = None,
        hyperparameters: Optional[Dict] = None,
    ) -> Dict:
        """
        Create a preference-based fine-tuning job.

        Args:
            training_file: Path to training JSONL file or file ID.
            model: Base model to fine-tune.
            validation_file: Optional validation file path or file ID.
            suffix: Optional suffix for the fine-tuned model name.
            hyperparameters: Optional training hyperparameters.

        Returns:
            Dict containing job information.
        """
        # Upload file if it's a path
        if isinstance(training_file, (str, Path)) and Path(training_file).exists():
            training_file_id = self.upload_training_file(training_file)
        else:
            training_file_id = str(training_file)

        # Upload validation file if provided
        validation_file_id = None
        if validation_file:
            if isinstance(validation_file, (str, Path)) and Path(validation_file).exists():
                validation_file_id = self.upload_training_file(validation_file)
            else:
                validation_file_id = str(validation_file)

        hp = hyperparameters or {}

        logger.info(f"Creating preference fine-tuning job for model: {model}")

        job_params = {
            "training_file": training_file_id,
            "model": model,
        }

        if validation_file_id:
            job_params["validation_file"] = validation_file_id

        if suffix:
            job_params["suffix"] = suffix[:40]

        if hp:
            job_params["hyperparameters"] = hp

        response = self.client.fine_tuning.jobs.create(**job_params)

        job_info = {
            "id": response.id,
            "model": response.model,
            "status": response.status,
            "created_at": response.created_at,
            "training_file": response.training_file,
        }

        logger.info(f"Preference fine-tuning job created: {job_info['id']}")

        return job_info

    def create_example_preferences(
        self,
        output_file: Union[str, Path],
        domain: str = "general",
    ):
        """
        Create example preference data for demonstration purposes.

        Args:
            output_file: Path to save example preferences.
            domain: Domain for examples ("general", "code", "creative").
        """
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if domain == "code":
            examples = [
                {
                    "prompt": "Write a Python function to check if a number is prime.",
                    "chosen": (
                        "Here's an efficient prime checking function:\n\n"
                        "```python\n"
                        "def is_prime(n: int) -> bool:\n"
                        "    if n < 2:\n"
                        "        return False\n"
                        "    if n == 2:\n"
                        "        return True\n"
                        "    if n % 2 == 0:\n"
                        "        return False\n"
                        "    for i in range(3, int(n**0.5) + 1, 2):\n"
                        "        if n % i == 0:\n"
                        "            return False\n"
                        "    return True\n"
                        "```\n\n"
                        "This function handles edge cases and uses an optimized algorithm "
                        "that only checks odd numbers up to the square root of n."
                    ),
                    "rejected": (
                        "def check_prime(num):\n"
                        "    for i in range(2, num):\n"
                        "        if num % i == 0:\n"
                        "            return False\n"
                        "    return True"
                    ),
                    "metadata": {"category": "code", "language": "python"}
                },
            ]
        elif domain == "creative":
            examples = [
                {
                    "prompt": "Write a haiku about artificial intelligence.",
                    "chosen": (
                        "Silicon neurons\n"
                        "Learning patterns, seeking truth—\n"
                        "Mind beyond the flesh"
                    ),
                    "rejected": (
                        "AI is very smart\n"
                        "It can do many things now\n"
                        "Technology wow"
                    ),
                    "metadata": {"category": "creative", "type": "poetry"}
                },
            ]
        else:  # general
            examples = [
                {
                    "prompt": "Explain the concept of machine learning to a beginner.",
                    "chosen": (
                        "Machine learning is like teaching a computer to learn from examples, "
                        "similar to how you learned to recognize cats and dogs as a child. "
                        "Instead of programming explicit rules, we show the computer many examples "
                        "and it finds patterns on its own. For instance, if we show it thousands "
                        "of pictures of cats and dogs, it learns to distinguish between them "
                        "by recognizing features like ear shape, fur patterns, and size."
                    ),
                    "rejected": (
                        "Machine learning is when computers use algorithms and statistical models "
                        "to perform tasks without explicit instructions by relying on patterns "
                        "and inference instead."
                    ),
                    "metadata": {"category": "education", "level": "beginner"}
                },
            ]

        with open(output_file, "w") as f:
            json.dump(examples, f, indent=2)

        logger.info(f"Example preferences saved to: {output_file}")
