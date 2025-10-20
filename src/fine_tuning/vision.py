"""Vision fine-tuning for GPT-4 Vision models."""

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Union

from openai import OpenAI
from loguru import logger
from PIL import Image
import io


class VisionFineTuner:
    """
    Vision fine-tuning handler for GPT-4 Vision models.

    This class provides methods to fine-tune GPT-4 Vision models on custom
    image-text datasets for tasks like image classification, VQA, OCR, etc.

    Example:
        ```python
        tuner = VisionFineTuner(api_key="your-api-key")
        job = tuner.create_fine_tuning_job(
            training_file="data/processed/vision_training.jsonl",
            model="gpt-4o-2024-08-06",
            suffix="medical-vision"
        )
        ```
    """

    SUPPORTED_MODELS = [
        "gpt-4o-2024-08-06",
        "gpt-4o-mini-2024-07-18",
    ]

    def __init__(
        self,
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
    ):
        """
        Initialize the vision fine-tuner.

        Args:
            api_key: OpenAI API key. If None, will look for OPENAI_API_KEY env var.
            organization: OpenAI organization ID (optional).
        """
        self.client = OpenAI(api_key=api_key, organization=organization)
        logger.info("Initialized VisionFineTuner")

    def encode_image(self, image_path: Union[str, Path]) -> str:
        """
        Encode an image to base64 for use in training data.

        Args:
            image_path: Path to the image file.

        Returns:
            Base64 encoded image string with data URL prefix.

        Raises:
            FileNotFoundError: If image doesn't exist.
        """
        image_path = Path(image_path)

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        # Determine image format
        suffix = image_path.suffix.lower()
        mime_type = {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".png": "image/png",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/jpeg")

        # Read and encode image
        with open(image_path, "rb") as image_file:
            encoded = base64.b64encode(image_file.read()).decode("utf-8")

        return f"data:{mime_type};base64,{encoded}"

    def create_vision_training_example(
        self,
        image_path: Union[str, Path],
        prompt: str,
        completion: str,
        detail: str = "auto",
    ) -> Dict:
        """
        Create a training example for vision fine-tuning.

        Args:
            image_path: Path to the image file.
            prompt: The text prompt/question about the image.
            completion: The expected completion/answer.
            detail: Image detail level ("auto", "low", "high").

        Returns:
            Dict in the format required for vision fine-tuning.

        Example:
            ```python
            example = tuner.create_vision_training_example(
                image_path="images/medical_scan.jpg",
                prompt="What abnormality is visible in this scan?",
                completion="There is a suspicious mass in the upper right quadrant."
            )
            ```
        """
        image_url = self.encode_image(image_path)

        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url,
                                "detail": detail,
                            },
                        },
                    ],
                },
                {
                    "role": "assistant",
                    "content": completion,
                },
            ]
        }

    def validate_training_file(self, file_path: Union[str, Path]) -> bool:
        """
        Validate a vision training JSONL file.

        Args:
            file_path: Path to the training file.

        Returns:
            True if valid, raises ValueError if not.

        Raises:
            ValueError: If the file format is invalid.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Training file not found: {file_path}")

        with open(file_path, "r") as f:
            for i, line in enumerate(f, 1):
                try:
                    data = json.loads(line)

                    if "messages" not in data:
                        raise ValueError(f"Line {i}: Missing 'messages' field")

                    messages = data["messages"]
                    if not isinstance(messages, list) or len(messages) < 2:
                        raise ValueError(f"Line {i}: Invalid messages format")

                    # Check for image content
                    user_message = messages[0]
                    has_image = False

                    if isinstance(user_message.get("content"), list):
                        for content in user_message["content"]:
                            if content.get("type") == "image_url":
                                has_image = True
                                break

                    if not has_image:
                        raise ValueError(f"Line {i}: No image found in user message")

                except json.JSONDecodeError:
                    raise ValueError(f"Line {i}: Invalid JSON")

        logger.info(f"Training file validated: {file_path}")
        return True

    def upload_training_file(self, file_path: Union[str, Path]) -> str:
        """
        Upload a vision training file to OpenAI.

        Args:
            file_path: Path to the JSONL training file.

        Returns:
            The file ID for use in fine-tuning.

        Raises:
            FileNotFoundError: If the training file doesn't exist.
            ValueError: If the file format is invalid.
        """
        file_path = Path(file_path)

        # Validate before uploading
        self.validate_training_file(file_path)

        logger.info(f"Uploading vision training file: {file_path}")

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
        model: str = "gpt-4o-2024-08-06",
        validation_file: Optional[Union[str, Path]] = None,
        suffix: Optional[str] = None,
        hyperparameters: Optional[Dict] = None,
    ) -> Dict:
        """
        Create a vision fine-tuning job.

        Args:
            training_file: Path to training JSONL file or file ID.
            model: Vision model to fine-tune (must be from SUPPORTED_MODELS).
            validation_file: Optional validation file path or file ID.
            suffix: Optional suffix for the fine-tuned model name (max 40 chars).
            hyperparameters: Optional dict with training hyperparameters:
                - n_epochs: Number of training epochs (default: auto)
                - batch_size: Batch size (default: auto)
                - learning_rate_multiplier: Learning rate multiplier (default: auto)

        Returns:
            Dict containing job information including job ID.

        Raises:
            ValueError: If model is not supported for vision fine-tuning.

        Example:
            ```python
            job = tuner.create_fine_tuning_job(
                training_file="data/vision_training.jsonl",
                model="gpt-4o-2024-08-06",
                suffix="custom-vision",
                hyperparameters={"n_epochs": 3}
            )
            ```
        """
        if model not in self.SUPPORTED_MODELS:
            raise ValueError(
                f"Model {model} not supported for vision fine-tuning. "
                f"Supported models: {', '.join(self.SUPPORTED_MODELS)}"
            )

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

        # Prepare hyperparameters
        hp = hyperparameters or {}

        logger.info(f"Creating vision fine-tuning job for model: {model}")
        logger.info(f"Training file ID: {training_file_id}")

        # Create the fine-tuning job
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
            "validation_file": getattr(response, "validation_file", None),
            "hyperparameters": getattr(response, "hyperparameters", {}),
        }

        logger.info(f"Vision fine-tuning job created: {job_info['id']}")
        logger.info(f"Status: {job_info['status']}")

        return job_info

    def get_job_status(self, job_id: str) -> Dict:
        """
        Get the status of a vision fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            Dict containing job status information.
        """
        response = self.client.fine_tuning.jobs.retrieve(job_id)

        return {
            "id": response.id,
            "status": response.status,
            "model": response.model,
            "fine_tuned_model": response.fine_tuned_model,
            "created_at": response.created_at,
            "finished_at": response.finished_at,
            "trained_tokens": getattr(response, "trained_tokens", None),
            "error": getattr(response, "error", None),
        }

    def test_vision_model(
        self,
        model: str,
        image_path: Union[str, Path],
        prompt: str,
        max_tokens: int = 300,
        temperature: float = 0.7,
        detail: str = "auto",
    ) -> str:
        """
        Test a fine-tuned vision model with an image and prompt.

        Args:
            model: The fine-tuned model ID.
            image_path: Path to the test image.
            prompt: Text prompt about the image.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            detail: Image detail level ("auto", "low", "high").

        Returns:
            The model's response text.

        Example:
            ```python
            response = tuner.test_vision_model(
                model="ft:gpt-4o-2024-08-06:org:suffix:id",
                image_path="test_image.jpg",
                prompt="What do you see in this image?"
            )
            print(response)
            ```
        """
        logger.info(f"Testing vision model: {model}")

        image_url = self.encode_image(image_path)

        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt,
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": image_url,
                                "detail": detail,
                            },
                        },
                    ],
                }
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )

        return response.choices[0].message.content

    def prepare_image_classification_dataset(
        self,
        image_dir: Union[str, Path],
        labels_file: Union[str, Path],
        output_file: Union[str, Path],
        prompt_template: str = "Classify this image:",
    ):
        """
        Prepare an image classification dataset for fine-tuning.

        Args:
            image_dir: Directory containing images.
            labels_file: JSON file with image_name -> label mapping.
            output_file: Output JSONL file path.
            prompt_template: Template for the classification prompt.

        Example labels_file format:
            {
                "image1.jpg": "cat",
                "image2.jpg": "dog",
                ...
            }
        """
        image_dir = Path(image_dir)
        output_file = Path(output_file)

        with open(labels_file, "r") as f:
            labels = json.load(f)

        logger.info(f"Preparing classification dataset from {len(labels)} images")

        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w") as f:
            for image_name, label in labels.items():
                image_path = image_dir / image_name

                if not image_path.exists():
                    logger.warning(f"Image not found: {image_path}")
                    continue

                try:
                    example = self.create_vision_training_example(
                        image_path=image_path,
                        prompt=prompt_template,
                        completion=label,
                    )

                    f.write(json.dumps(example) + "\n")

                except Exception as e:
                    logger.error(f"Error processing {image_name}: {e}")

        logger.info(f"Dataset saved to: {output_file}")
