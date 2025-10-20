"""Supervised fine-tuning for OpenAI models."""

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Union

from openai import OpenAI
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential


class SupervisedFineTuner:
    """
    Supervised fine-tuning handler for OpenAI models.

    This class provides methods to fine-tune GPT models using supervised learning
    on custom datasets formatted in OpenAI's JSONL format.

    Example:
        ```python
        tuner = SupervisedFineTuner(api_key="your-api-key")
        job = tuner.create_fine_tuning_job(
            training_file="data/processed/training.jsonl",
            model="gpt-3.5-turbo",
            suffix="my-model"
        )
        ```
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
    ):
        """
        Initialize the supervised fine-tuner.

        Args:
            api_key: OpenAI API key. If None, will look for OPENAI_API_KEY env var.
            organization: OpenAI organization ID (optional).
        """
        self.client = OpenAI(api_key=api_key, organization=organization)
        logger.info("Initialized SupervisedFineTuner")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
    def upload_training_file(self, file_path: Union[str, Path]) -> str:
        """
        Upload a training file to OpenAI.

        Args:
            file_path: Path to the JSONL training file.

        Returns:
            The file ID for use in fine-tuning.

        Raises:
            FileNotFoundError: If the training file doesn't exist.
            ValueError: If the file format is invalid.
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
        model: str = "gpt-3.5-turbo",
        validation_file: Optional[Union[str, Path]] = None,
        suffix: Optional[str] = None,
        hyperparameters: Optional[Dict] = None,
    ) -> Dict:
        """
        Create a fine-tuning job.

        Args:
            training_file: Path to training JSONL file or file ID.
            model: Base model to fine-tune (e.g., "gpt-3.5-turbo", "gpt-4o-mini-2024-07-18").
            validation_file: Optional validation file path or file ID.
            suffix: Optional suffix for the fine-tuned model name (max 40 chars).
            hyperparameters: Optional dict with training hyperparameters:
                - n_epochs: Number of training epochs (default: auto)
                - batch_size: Batch size (default: auto)
                - learning_rate_multiplier: Learning rate multiplier (default: auto)

        Returns:
            Dict containing job information including job ID.

        Example:
            ```python
            job = tuner.create_fine_tuning_job(
                training_file="data/training.jsonl",
                model="gpt-3.5-turbo",
                suffix="customer-support",
                hyperparameters={"n_epochs": 3}
            )
            print(f"Job ID: {job['id']}")
            ```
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

        # Prepare hyperparameters
        hp = hyperparameters or {}

        logger.info(f"Creating fine-tuning job for model: {model}")
        logger.info(f"Training file ID: {training_file_id}")

        # Create the fine-tuning job
        job_params = {
            "training_file": training_file_id,
            "model": model,
        }

        if validation_file_id:
            job_params["validation_file"] = validation_file_id

        if suffix:
            job_params["suffix"] = suffix[:40]  # Max 40 characters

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

        logger.info(f"Fine-tuning job created: {job_info['id']}")
        logger.info(f"Status: {job_info['status']}")

        return job_info

    def get_job_status(self, job_id: str) -> Dict:
        """
        Get the status of a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            Dict containing job status information.
        """
        response = self.client.fine_tuning.jobs.retrieve(job_id)

        status = {
            "id": response.id,
            "status": response.status,
            "model": response.model,
            "fine_tuned_model": response.fine_tuned_model,
            "created_at": response.created_at,
            "finished_at": response.finished_at,
            "trained_tokens": getattr(response, "trained_tokens", None),
            "error": getattr(response, "error", None),
        }

        return status

    def list_jobs(self, limit: int = 20) -> List[Dict]:
        """
        List fine-tuning jobs.

        Args:
            limit: Maximum number of jobs to return.

        Returns:
            List of job information dicts.
        """
        response = self.client.fine_tuning.jobs.list(limit=limit)

        jobs = []
        for job in response.data:
            jobs.append({
                "id": job.id,
                "status": job.status,
                "model": job.model,
                "fine_tuned_model": job.fine_tuned_model,
                "created_at": job.created_at,
            })

        return jobs

    def cancel_job(self, job_id: str) -> Dict:
        """
        Cancel a running fine-tuning job.

        Args:
            job_id: The job ID to cancel.

        Returns:
            Dict with cancellation status.
        """
        logger.warning(f"Cancelling fine-tuning job: {job_id}")
        response = self.client.fine_tuning.jobs.cancel(job_id)

        return {
            "id": response.id,
            "status": response.status,
        }

    def get_job_events(self, job_id: str, limit: int = 50) -> List[Dict]:
        """
        Get events for a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.
            limit: Maximum number of events to return.

        Returns:
            List of event dicts.
        """
        response = self.client.fine_tuning.jobs.list_events(
            fine_tuning_job_id=job_id,
            limit=limit
        )

        events = []
        for event in response.data:
            events.append({
                "created_at": event.created_at,
                "level": event.level,
                "message": event.message,
            })

        return events

    def wait_for_completion(
        self,
        job_id: str,
        check_interval: int = 60,
        timeout: int = 3600,
    ) -> Dict:
        """
        Wait for a fine-tuning job to complete.

        Args:
            job_id: The fine-tuning job ID.
            check_interval: Seconds between status checks.
            timeout: Maximum seconds to wait.

        Returns:
            Final job status dict.

        Raises:
            TimeoutError: If job doesn't complete within timeout.
        """
        logger.info(f"Waiting for job {job_id} to complete...")
        start_time = time.time()

        while True:
            if time.time() - start_time > timeout:
                raise TimeoutError(f"Job {job_id} did not complete within {timeout} seconds")

            status = self.get_job_status(job_id)
            current_status = status["status"]

            logger.info(f"Job status: {current_status}")

            if current_status == "succeeded":
                logger.info(f"Job completed successfully! Model: {status['fine_tuned_model']}")
                return status
            elif current_status in ["failed", "cancelled"]:
                logger.error(f"Job {current_status}: {status.get('error', 'Unknown error')}")
                return status

            time.sleep(check_interval)

    def test_model(
        self,
        model: str,
        messages: List[Dict[str, str]],
        max_tokens: int = 150,
        temperature: float = 0.7,
    ) -> str:
        """
        Test a fine-tuned model with a sample prompt.

        Args:
            model: The fine-tuned model ID.
            messages: List of message dicts (OpenAI chat format).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.

        Returns:
            The model's response text.

        Example:
            ```python
            response = tuner.test_model(
                model="ft:gpt-3.5-turbo:org:suffix:id",
                messages=[{"role": "user", "content": "Hello!"}]
            )
            ```
        """
        logger.info(f"Testing model: {model}")

        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        return response.choices[0].message.content
