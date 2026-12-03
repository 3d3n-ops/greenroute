"""Usage logging and spend tracking.

Writes a UsageLog row and updates the API key's spend_used_usd after
each request completes.
"""

from __future__ import annotations

import uuid

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.models.api_key import ApiKey
from infergy.models.usage import UsageLog
from infergy.services.pricing import estimate_cost


async def log_usage(
    db: AsyncSession,
    *,
    api_key: ApiKey,
    request_id: str,
    model: str,
    provider: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
    cached_input_tokens: int = 0,
    ttft_ms: int | None = None,
    latency_ms: int | None = None,
    finish_reason: str | None = None,
    was_escalated: bool = False,
    routing_mode: str = "balanced",
):
    cost = estimate_cost(model, input_tokens, output_tokens, cached_input_tokens)

    log = UsageLog(
        api_key_id=api_key.id,
        org_id=api_key.org_id,
        request_id=uuid.UUID(request_id),
        model=model,
        requested_model=model,
        provider=provider,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cached_input_tokens=cached_input_tokens,
        cost_usd=cost,
        ttft_ms=ttft_ms,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
        was_escalated=was_escalated,
        routing_mode=routing_mode,
    )
    db.add(log)

    await db.execute(
        update(ApiKey)
        .where(ApiKey.id == api_key.id)
        .values(spend_used_usd=ApiKey.spend_used_usd + cost)
    )

    await db.commit()
    return cost
