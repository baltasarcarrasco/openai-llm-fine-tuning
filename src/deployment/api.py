"""FastAPI application for serving fine-tuned models."""

import os
from typing import List, Optional

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

from .model_loader import ModelLoader, ChatMessage, ChatRequest, ChatResponse


# Initialize FastAPI app
app = FastAPI(
    title="OpenAI Fine-Tuned Model API",
    description="API for serving OpenAI fine-tuned models",
    version="0.1.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "*").split(","),  # Configure via environment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize model loader
model_loader = ModelLoader(
    api_key=os.getenv("OPENAI_API_KEY"),
    organization=os.getenv("OPENAI_ORG_ID"),
)


class ModelInfo(BaseModel):
    """Model information response."""
    id: str
    alias: Optional[str] = None
    created: Optional[int] = None
    owned_by: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str


class StreamRequest(ChatRequest):
    """Request model for streaming completions."""
    stream: bool = True


@app.on_event("startup")
async def startup_event():
    """Initialize on startup."""
    logger.info("Starting OpenAI Fine-Tuned Model API")

    # Load default models from environment
    default_models = os.getenv("DEFAULT_MODELS", "").split(",")
    for model_id in default_models:
        if model_id.strip():
            try:
                model_loader.load_model(model_id.strip())
                logger.info(f"Loaded default model: {model_id.strip()}")
            except Exception as e:
                logger.warning(f"Could not load default model {model_id}: {e}")


@app.get("/", response_model=HealthResponse)
async def root():
    """Root endpoint - health check."""
    return HealthResponse(status="healthy", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(status="healthy", version="0.1.0")


@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """
    List all available fine-tuned models.

    Returns:
        List of model information.
    """
    try:
        models = model_loader.list_fine_tuned_models()
        return [ModelInfo(**model) for model in models]
    except Exception as e:
        logger.error(f"Error listing models: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.post("/models/load")
async def load_model(model_id: str, alias: Optional[str] = None):
    """
    Load a fine-tuned model.

    Args:
        model_id: The fine-tuned model ID.
        alias: Optional alias for the model.

    Returns:
        Success message.
    """
    try:
        model_loader.load_model(model_id, alias)
        return {
            "message": f"Model loaded successfully",
            "model_id": model_id,
            "alias": alias or model_id,
        }
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )


@app.post("/chat/completions", response_model=ChatResponse)
async def create_chat_completion(request: ChatRequest):
    """
    Create a chat completion using a fine-tuned model.

    Args:
        request: Chat completion request.

    Returns:
        Chat completion response.

    Example:
        ```bash
        curl -X POST "http://localhost:8000/chat/completions" \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "ft:gpt-3.5-turbo:org:suffix:id",
            "messages": [
              {"role": "user", "content": "Hello!"}
            ]
          }'
        ```
    """
    try:
        messages = [msg.model_dump() for msg in request.messages]

        response = model_loader.generate(
            model=request.model,
            messages=messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
        )

        return response

    except Exception as e:
        logger.error(f"Error creating completion: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.post("/chat/completions/stream")
async def create_streaming_completion(request: StreamRequest):
    """
    Create a streaming chat completion using a fine-tuned model.

    Args:
        request: Streaming chat completion request.

    Returns:
        Streaming response.

    Example:
        ```bash
        curl -X POST "http://localhost:8000/chat/completions/stream" \\
          -H "Content-Type: application/json" \\
          -d '{
            "model": "ft:gpt-3.5-turbo:org:suffix:id",
            "messages": [
              {"role": "user", "content": "Tell me a story"}
            ],
            "stream": true
          }'
        ```
    """
    try:
        messages = [msg.model_dump() for msg in request.messages]

        async def generate():
            for chunk in model_loader.stream_generate(
                model=request.model,
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            ):
                yield chunk

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
        )

    except Exception as e:
        logger.error(f"Error creating streaming completion: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.get("/models/loaded")
async def get_loaded_models():
    """
    Get currently loaded models.

    Returns:
        Dict of loaded models.
    """
    return {"loaded_models": model_loader.loaded_models}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("API_PORT", "8000"))
    host = os.getenv("API_HOST", "0.0.0.0")

    uvicorn.run(
        "src.deployment.api:app",
        host=host,
        port=port,
        reload=True,
        log_level="info",
    )
