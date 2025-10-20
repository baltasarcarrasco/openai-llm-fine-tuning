"""Model loading and management utilities."""

import os
from typing import Dict, List, Optional

from openai import OpenAI
from loguru import logger
from pydantic import BaseModel


class ChatMessage(BaseModel):
    """Chat message model."""
    role: str
    content: str


class ChatRequest(BaseModel):
    """Request model for chat completions."""
    model: str
    messages: List[ChatMessage]
    temperature: float = 0.7
    max_tokens: int = 500
    top_p: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0


class ChatResponse(BaseModel):
    """Response model for chat completions."""
    id: str
    model: str
    content: str
    usage: Dict[str, int]
    finish_reason: str


class ModelLoader:
    """
    Manage and load fine-tuned models for inference.

    This class provides a convenient interface for loading and using
    fine-tuned models in deployment scenarios.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        organization: Optional[str] = None,
    ):
        """
        Initialize the model loader.

        Args:
            api_key: OpenAI API key. If None, will look for OPENAI_API_KEY env var.
            organization: OpenAI organization ID (optional).
        """
        self.client = OpenAI(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            organization=organization or os.getenv("OPENAI_ORG_ID"),
        )
        self.loaded_models: Dict[str, str] = {}
        logger.info("Initialized ModelLoader")

    def list_fine_tuned_models(self) -> List[Dict]:
        """
        List all available fine-tuned models.

        Returns:
            List of model information dicts.
        """
        try:
            models = self.client.models.list()

            fine_tuned_models = []
            for model in models.data:
                if model.id.startswith("ft:"):
                    fine_tuned_models.append({
                        "id": model.id,
                        "created": model.created,
                        "owned_by": model.owned_by,
                    })

            return fine_tuned_models

        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

    def load_model(self, model_id: str, alias: Optional[str] = None):
        """
        Load a fine-tuned model for use.

        Args:
            model_id: The fine-tuned model ID.
            alias: Optional alias to refer to this model.
        """
        # Verify the model exists
        try:
            self.client.models.retrieve(model_id)
            key = alias or model_id
            self.loaded_models[key] = model_id
            logger.info(f"Loaded model: {model_id} (alias: {key})")
        except Exception as e:
            logger.error(f"Error loading model {model_id}: {e}")
            raise

    def get_model_id(self, identifier: str) -> str:
        """
        Get the actual model ID from an identifier (alias or ID).

        Args:
            identifier: Model alias or ID.

        Returns:
            The actual model ID.
        """
        return self.loaded_models.get(identifier, identifier)

    def generate(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 500,
        **kwargs,
    ) -> ChatResponse:
        """
        Generate a completion using a fine-tuned model.

        Args:
            model: Model identifier (alias or ID).
            messages: List of message dicts.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters for the API.

        Returns:
            ChatResponse with the generated content.

        Example:
            ```python
            loader = ModelLoader()
            loader.load_model("ft:gpt-3.5-turbo:...", alias="support-bot")

            response = loader.generate(
                model="support-bot",
                messages=[
                    {"role": "user", "content": "How do I reset my password?"}
                ]
            )

            print(response.content)
            ```
        """
        model_id = self.get_model_id(model)

        logger.info(f"Generating completion with model: {model_id}")

        try:
            response = self.client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )

            return ChatResponse(
                id=response.id,
                model=response.model,
                content=response.choices[0].message.content,
                usage={
                    "prompt_tokens": response.usage.prompt_tokens,
                    "completion_tokens": response.usage.completion_tokens,
                    "total_tokens": response.usage.total_tokens,
                },
                finish_reason=response.choices[0].finish_reason,
            )

        except Exception as e:
            logger.error(f"Error generating completion: {e}")
            raise

    def stream_generate(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 500,
        **kwargs,
    ):
        """
        Generate a streaming completion using a fine-tuned model.

        Args:
            model: Model identifier (alias or ID).
            messages: List of message dicts.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.
            **kwargs: Additional parameters for the API.

        Yields:
            Content chunks as they are generated.

        Example:
            ```python
            for chunk in loader.stream_generate(
                model="support-bot",
                messages=[{"role": "user", "content": "Hello"}]
            ):
                print(chunk, end="", flush=True)
            ```
        """
        model_id = self.get_model_id(model)

        logger.info(f"Streaming completion with model: {model_id}")

        try:
            stream = self.client.chat.completions.create(
                model=model_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=True,
                **kwargs,
            )

            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"Error streaming completion: {e}")
            raise

    def batch_generate(
        self,
        model: str,
        batch_messages: List[List[Dict[str, str]]],
        **kwargs,
    ) -> List[ChatResponse]:
        """
        Generate completions for multiple inputs.

        Args:
            model: Model identifier (alias or ID).
            batch_messages: List of message lists.
            **kwargs: Additional parameters for the API.

        Returns:
            List of ChatResponse objects.
        """
        responses = []

        for messages in batch_messages:
            try:
                response = self.generate(model=model, messages=messages, **kwargs)
                responses.append(response)
            except Exception as e:
                logger.error(f"Error in batch generation: {e}")
                responses.append(None)

        return responses
