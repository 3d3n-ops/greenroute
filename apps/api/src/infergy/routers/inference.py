import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from infergy.middleware.auth import require_scope
from infergy.middleware.rate_limit import check_rate_limit
from infergy.models.api_key import ApiKey
from infergy.services.upstream import stream_completion, non_streaming_completion, UpstreamError

router = APIRouter(prefix="/v1", tags=["inference"])


class Message(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[Message]
    max_tokens: int | None = Field(None, ge=1, le=128_000)
    temperature: float | None = Field(None, ge=0.0, le=2.0)
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    stream: bool = False
    n: int = 1


@router.post("/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    api_key: ApiKey = Depends(check_rate_limit),
):
    request_id = str(uuid.uuid4())
    messages = [{"role": m.role, "content": m.content} for m in body.messages]

    try:
        if body.stream:
            return StreamingResponse(
                stream_completion(
                    body.model, messages, request_id,
                    max_tokens=body.max_tokens,
                    temperature=body.temperature,
                ),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Request-Id": request_id,
                },
            )
        else:
            result = await non_streaming_completion(
                body.model, messages, request_id,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
            )
            return result

    except UpstreamError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


@router.get("/models")
async def list_models(api_key: ApiKey = Depends(require_scope("inference"))):
    return {
        "object": "list",
        "data": [
            {"id": "gpt-4o", "object": "model", "owned_by": "openai"},
            {"id": "gpt-4o-mini", "object": "model", "owned_by": "openai"},
            {"id": "gpt-4.1", "object": "model", "owned_by": "openai"},
            {"id": "gpt-4.1-mini", "object": "model", "owned_by": "openai"},
            {"id": "o3-mini", "object": "model", "owned_by": "openai"},
            {"id": "o4-mini", "object": "model", "owned_by": "openai"},
            {"id": "claude-sonnet-4-5", "object": "model", "owned_by": "anthropic"},
            {"id": "claude-sonnet-5-5", "object": "model", "owned_by": "anthropic"},
            {"id": "claude-haiku-5-5", "object": "model", "owned_by": "anthropic"},
            {"id": "gemini-2.5-pro", "object": "model", "owned_by": "google"},
            {"id": "gemini-2.5-flash", "object": "model", "owned_by": "google"},
        ],
    }
