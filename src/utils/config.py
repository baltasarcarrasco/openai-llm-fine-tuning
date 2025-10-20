"""Configuration management for fine-tuning."""

import os
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # OpenAI Configuration
    openai_api_key: Optional[str] = None  # Allow runtime provision
    openai_org_id: Optional[str] = None

    # Model Configuration
    default_model: str = "gpt-3.5-turbo"
    default_vision_model: str = "gpt-4o-2024-08-06"

    # Training Configuration
    max_training_epochs: int = 3
    batch_size: str = "auto"
    learning_rate_multiplier: str = "auto"

    # Deployment Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    environment: str = "development"

    # Monitoring
    log_level: str = "INFO"
    enable_metrics: bool = True

    # Storage
    data_dir: Path = Path("./data")
    models_dir: Path = Path("./models")
    logs_dir: Path = Path("./logs")

    # Cost Limits
    max_cost_per_job: float = 100.00
    enable_cost_alerts: bool = True

    # Database
    database_url: str = "sqlite:///./finetuning.db"

    # Redis
    redis_url: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    def __init__(self, **kwargs):
        """Initialize settings and create necessary directories."""
        super().__init__(**kwargs)
        self._create_directories()

    def _create_directories(self):
        """Create necessary directories if they don't exist."""
        for directory in [self.data_dir, self.models_dir, self.logs_dir]:
            directory.mkdir(parents=True, exist_ok=True)
            # Create subdirectories
            if directory == self.data_dir:
                (directory / "raw").mkdir(exist_ok=True)
                (directory / "processed").mkdir(exist_ok=True)
                (directory / "examples").mkdir(exist_ok=True)


def get_settings() -> Settings:
    """Get application settings singleton."""
    return Settings()
