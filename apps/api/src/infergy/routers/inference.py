import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.db import get_db
from infergy.middleware.auth import require_scope
from infergy.middleware.rate_limit import check_rate_limit, check_spend_cap, get_limiter
from infergy.models.api_key import ApiKey
from infergy.services.upstream import stream_completion, non_streaming_completion, UpstreamError
from infergy.services.usage import log_usage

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
    db: AsyncSession = Depends(get_db),
):
    request_id = str(uuid.uuid4())
    messages = [{"role": m.role, "content": m.content} for m in body.messages]

    await check_spend_cap(api_key, body.model, body.max_tokens)

    try:
        if body.stream:
            return StreamingResponse(
                _streaming_with_logging(
                    body.model, messages, request_id, api_key, db,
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
            t0 = time.perf_counter()
            result = await non_streaming_completion(
                body.model, messages, request_id,
                max_tokens=body.max_tokens,
                temperature=body.temperature,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)

            x = result.get("x_infergy") or {}
            usage = result.get("usage") or {}
            total_tokens = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)

            limiter = get_limiter()
            limiter.charge_tpm(str(api_key.id), api_key.rate_limit_tpm, total_tokens)

            await log_usage(
                db,
                api_key=api_key,
                request_id=request_id,
                model=body.model,
                provider=x.get("provider", "unknown"),
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
                reasoning_tokens=x.get("reasoning_tokens", 0),
                ttft_ms=x.get("ttft_ms"),
                latency_ms=latency_ms,
                finish_reason=result.get("choices", [{}])[0].get("finish_reason"),
            )

            return result

    except UpstreamError as e:
        raise HTTPException(status_code=e.status, detail=e.detail)


async def _streaming_with_logging(
    model, messages, request_id, api_key, db,
    *, max_tokens, temperature,
):
    """Wrap stream_completion to capture the final chunk's metadata and log usage."""
    t0 = time.perf_counter()
    last_usage = {}
    last_x_infergy = {}
    finish_reason = None

    async for line in stream_completion(
        model, messages, request_id,
        max_tokens=max_tokens, temperature=temperature,
    ):
        yield line

        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            try:
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    last_usage = chunk["usage"]
                if chunk.get("x_infergy"):
                    last_x_infergy = chunk["x_infergy"]
                for ch in chunk.get("choices", []):
                    if ch.get("finish_reason"):
                        finish_reason = ch["finish_reason"]
            except (json.JSONDecodeError, KeyError):
                pass

    latency_ms = int((time.perf_counter() - t0) * 1000)
    total_tokens = last_usage.get("prompt_tokens", 0) + last_usage.get("completion_tokens", 0)

    limiter = get_limiter()
    limiter.charge_tpm(str(api_key.id), api_key.rate_limit_tpm, total_tokens)

    await log_usage(
        db,
        api_key=api_key,
        request_id=request_id,
        model=model,
        provider=last_x_infergy.get("provider", "unknown"),
        input_tokens=last_usage.get("prompt_tokens", 0),
        output_tokens=last_usage.get("completion_tokens", 0),
        reasoning_tokens=last_x_infergy.get("reasoning_tokens", 0),
        ttft_ms=last_x_infergy.get("ttft_ms"),
        latency_ms=latency_ms,
        finish_reason=finish_reason,
    )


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
