"""Monitoring utilities for fine-tuning jobs."""

import time
from typing import Dict, List, Optional

from openai import OpenAI
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.live import Live
from rich.panel import Panel


class JobMonitor:
    """Monitor and display fine-tuning job progress."""

    def __init__(self, api_key: Optional[str] = None, organization: Optional[str] = None):
        """
        Initialize the job monitor.

        Args:
            api_key: OpenAI API key. If None, will look for OPENAI_API_KEY env var.
            organization: OpenAI organization ID (optional).
        """
        self.client = OpenAI(api_key=api_key, organization=organization)
        self.console = Console()

    def get_job_status(self, job_id: str) -> Dict:
        """
        Get detailed status of a fine-tuning job.

        Args:
            job_id: The fine-tuning job ID.

        Returns:
            Dict with job status information.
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
            "hyperparameters": getattr(response, "hyperparameters", {}),
        }

    def get_events(self, job_id: str, limit: int = 100) -> List[Dict]:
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

    def stream_events(self, job_id: str, interval: int = 10, max_duration: int = 3600):
        """
        Stream and display job events in real-time.

        Args:
            job_id: The fine-tuning job ID.
            interval: Seconds between checks.
            max_duration: Maximum duration to stream (seconds).
        """
        self.console.print(f"\n[bold blue]Streaming events for job: {job_id}[/bold blue]\n")

        start_time = time.time()
        seen_events = set()

        while time.time() - start_time < max_duration:
            status = self.get_job_status(job_id)
            events = self.get_events(job_id)

            # Display new events
            for event in reversed(events):
                event_id = f"{event['created_at']}_{event['message']}"
                if event_id not in seen_events:
                    seen_events.add(event_id)

                    color = {
                        "info": "blue",
                        "error": "red",
                        "warning": "yellow",
                    }.get(event["level"], "white")

                    timestamp = time.strftime(
                        "%Y-%m-%d %H:%M:%S",
                        time.localtime(event["created_at"])
                    )

                    self.console.print(
                        f"[{color}]{timestamp} [{event['level'].upper()}][/{color}] "
                        f"{event['message']}"
                    )

            # Check if job is complete
            if status["status"] in ["succeeded", "failed", "cancelled"]:
                self.console.print(
                    f"\n[bold]Job {status['status'].upper()}[/bold]"
                )
                if status["fine_tuned_model"]:
                    self.console.print(
                        f"[green]Fine-tuned model: {status['fine_tuned_model']}[/green]"
                    )
                break

            time.sleep(interval)

    def display_status_table(self, job_ids: List[str]):
        """
        Display a formatted table of job statuses.

        Args:
            job_ids: List of job IDs to display.
        """
        table = Table(title="Fine-Tuning Jobs Status")

        table.add_column("Job ID", style="cyan", no_wrap=True)
        table.add_column("Status", style="magenta")
        table.add_column("Base Model", style="green")
        table.add_column("Fine-tuned Model", style="yellow")
        table.add_column("Trained Tokens", justify="right", style="blue")

        for job_id in job_ids:
            try:
                status = self.get_job_status(job_id)
                table.add_row(
                    status["id"][:20] + "...",
                    status["status"],
                    status["model"],
                    status["fine_tuned_model"] or "N/A",
                    str(status["trained_tokens"] or 0),
                )
            except Exception as e:
                logger.error(f"Error fetching status for job {job_id}: {e}")

        self.console.print(table)

    def monitor_job(
        self,
        job_id: str,
        check_interval: int = 30,
        max_duration: int = 7200,
    ) -> Dict:
        """
        Monitor a job with a live-updating display.

        Args:
            job_id: The fine-tuning job ID.
            check_interval: Seconds between status checks.
            max_duration: Maximum duration to monitor (seconds).

        Returns:
            Final job status.
        """
        start_time = time.time()

        with Live(console=self.console, refresh_per_second=1) as live:
            while time.time() - start_time < max_duration:
                status = self.get_job_status(job_id)

                # Create status panel
                status_text = f"""
[bold]Job ID:[/bold] {status['id']}
[bold]Status:[/bold] {status['status']}
[bold]Base Model:[/bold] {status['model']}
[bold]Fine-tuned Model:[/bold] {status['fine_tuned_model'] or 'Pending...'}
[bold]Trained Tokens:[/bold] {status['trained_tokens'] or 0}
                """

                if status["error"]:
                    status_text += f"\n[bold red]Error:[/bold red] {status['error']}"

                panel = Panel(
                    status_text,
                    title="Fine-Tuning Job Monitor",
                    border_style="blue",
                )

                live.update(panel)

                # Check if complete
                if status["status"] in ["succeeded", "failed", "cancelled"]:
                    return status

                time.sleep(check_interval)

        return self.get_job_status(job_id)


class CostEstimator:
    """Estimate costs for fine-tuning jobs."""

    # Pricing per 1M tokens (as of early 2025 - check OpenAI pricing for updates)
    PRICING = {
        "gpt-3.5-turbo": {
            "training": 8.00,
            "input": 3.00,
            "output": 6.00,
        },
        "gpt-4o-mini-2024-07-18": {
            "training": 3.00,
            "input": 0.30,
            "output": 1.20,
        },
        "gpt-4o-2024-08-06": {
            "training": 25.00,
            "input": 3.75,
            "output": 15.00,
        },
    }

    @classmethod
    def estimate_training_cost(
        cls,
        model: str,
        training_tokens: int,
        epochs: int = 3,
    ) -> float:
        """
        Estimate the cost of fine-tuning.

        Args:
            model: The base model name.
            training_tokens: Number of tokens in training data.
            epochs: Number of training epochs.

        Returns:
            Estimated cost in USD.
        """
        if model not in cls.PRICING:
            logger.warning(f"No pricing data for model {model}")
            return 0.0

        cost_per_million = cls.PRICING[model]["training"]
        total_tokens = training_tokens * epochs
        cost = (total_tokens / 1_000_000) * cost_per_million

        return round(cost, 2)

    @classmethod
    def estimate_inference_cost(
        cls,
        model: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """
        Estimate the cost of inference with a fine-tuned model.

        Args:
            model: The base model name.
            input_tokens: Number of input tokens.
            output_tokens: Number of output tokens.

        Returns:
            Estimated cost in USD.
        """
        if model not in cls.PRICING:
            logger.warning(f"No pricing data for model {model}")
            return 0.0

        input_cost = (input_tokens / 1_000_000) * cls.PRICING[model]["input"]
        output_cost = (output_tokens / 1_000_000) * cls.PRICING[model]["output"]

        return round(input_cost + output_cost, 4)

    @classmethod
    def display_cost_estimate(
        cls,
        model: str,
        training_tokens: int,
        epochs: int = 3,
        monthly_requests: int = 1000,
        avg_input_tokens: int = 100,
        avg_output_tokens: int = 150,
    ):
        """
        Display a comprehensive cost estimate.

        Args:
            model: The base model name.
            training_tokens: Number of tokens in training data.
            epochs: Number of training epochs.
            monthly_requests: Estimated monthly requests.
            avg_input_tokens: Average input tokens per request.
            avg_output_tokens: Average output tokens per request.
        """
        console = Console()

        training_cost = cls.estimate_training_cost(model, training_tokens, epochs)
        inference_cost = cls.estimate_inference_cost(
            model,
            avg_input_tokens * monthly_requests,
            avg_output_tokens * monthly_requests,
        )

        table = Table(title=f"Cost Estimate for {model}")
        table.add_column("Item", style="cyan")
        table.add_column("Details", style="white")
        table.add_column("Cost", style="green", justify="right")

        table.add_row(
            "Training",
            f"{training_tokens:,} tokens × {epochs} epochs",
            f"${training_cost:.2f}",
        )
        table.add_row(
            "Monthly Inference",
            f"{monthly_requests:,} requests",
            f"${inference_cost:.2f}",
        )
        table.add_row(
            "Annual Inference",
            f"{monthly_requests * 12:,} requests",
            f"${inference_cost * 12:.2f}",
        )

        console.print(table)
        console.print(
            f"\n[bold]Total First Year Cost:[/bold] "
            f"[green]${training_cost + (inference_cost * 12):.2f}[/green]"
        )
