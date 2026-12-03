"""Internal dashboard endpoints — session-authenticated via WorkOS.

For Phase 1, these use API key auth (admin scope) as a stand-in until
WorkOS session auth is wired up. The Next.js dashboard stores an API key
in a server-side cookie and passes it as a Bearer token.
"""

from datetime import datetime, timezone, timedelta

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.db import get_db
from infergy.middleware.auth import require_scope
from infergy.models.api_key import ApiKey
from infergy.models.org import Organization
from infergy.models.usage import UsageLog

router = APIRouter(prefix="/internal", tags=["dashboard"])


@router.get("/org")
async def get_org(
    key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(Organization).where(Organization.id == key.org_id)
    result = await db.execute(stmt)
    org = result.scalar_one_or_none()
    if not org:
        return {"error": "Organization not found"}
    return {
        "id": str(org.id),
        "name": org.name,
        "routing_mode": org.routing_mode,
        "carbon_weight": org.carbon_weight,
        "cost_weight": org.cost_weight,
        "latency_weight": org.latency_weight,
        "monthly_spend_limit_usd": org.monthly_spend_limit_usd,
    }


@router.get("/usage/summary")
async def usage_summary(
    key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
    days: int = Query(30, ge=1, le=365),
):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    base = select(
        func.count().label("total_requests"),
        func.coalesce(func.sum(UsageLog.input_tokens), 0).label("total_input_tokens"),
        func.coalesce(func.sum(UsageLog.output_tokens), 0).label("total_output_tokens"),
        func.coalesce(func.sum(UsageLog.cost_usd), 0).label("total_cost_usd"),
        func.coalesce(func.sum(UsageLog.carbon_grams), 0).label("total_carbon_grams"),
        func.avg(UsageLog.latency_ms).label("avg_latency_ms"),
        func.avg(UsageLog.ttft_ms).label("avg_ttft_ms"),
    ).where(
        UsageLog.org_id == key.org_id,
        UsageLog.created_at >= since,
    )
    result = await db.execute(base)
    row = result.one()
    return {
        "period_days": days,
        "total_requests": row.total_requests,
        "total_input_tokens": row.total_input_tokens,
        "total_output_tokens": row.total_output_tokens,
        "total_cost_usd": float(row.total_cost_usd),
        "total_carbon_grams": float(row.total_carbon_grams),
        "avg_latency_ms": round(float(row.avg_latency_ms), 1) if row.avg_latency_ms else None,
        "avg_ttft_ms": round(float(row.avg_ttft_ms), 1) if row.avg_ttft_ms else None,
    }


@router.get("/usage/by-model")
async def usage_by_model(
    key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
    days: int = Query(30, ge=1, le=365),
):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    stmt = (
        select(
            UsageLog.model,
            UsageLog.provider,
            func.count().label("requests"),
            func.coalesce(func.sum(UsageLog.output_tokens), 0).label("output_tokens"),
            func.coalesce(func.sum(UsageLog.cost_usd), 0).label("cost_usd"),
            func.avg(UsageLog.latency_ms).label("avg_latency_ms"),
        )
        .where(UsageLog.org_id == key.org_id, UsageLog.created_at >= since)
        .group_by(UsageLog.model, UsageLog.provider)
        .order_by(func.count().desc())
    )
    result = await db.execute(stmt)
    return [
        {
            "model": r.model,
            "provider": r.provider,
            "requests": r.requests,
            "output_tokens": r.output_tokens,
            "cost_usd": float(r.cost_usd),
            "avg_latency_ms": round(float(r.avg_latency_ms), 1) if r.avg_latency_ms else None,
        }
        for r in result.all()
    ]


@router.get("/usage/daily")
async def usage_daily(
    key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
    days: int = Query(30, ge=1, le=365),
):
    since = datetime.now(timezone.utc) - timedelta(days=days)
    stmt = (
        select(
            func.date(UsageLog.created_at).label("date"),
            func.count().label("requests"),
            func.coalesce(func.sum(UsageLog.cost_usd), 0).label("cost_usd"),
            func.coalesce(func.sum(UsageLog.input_tokens + UsageLog.output_tokens), 0).label("tokens"),
        )
        .where(UsageLog.org_id == key.org_id, UsageLog.created_at >= since)
        .group_by(func.date(UsageLog.created_at))
        .order_by(func.date(UsageLog.created_at))
    )
    result = await db.execute(stmt)
    return [
        {
            "date": str(r.date),
            "requests": r.requests,
            "cost_usd": float(r.cost_usd),
            "tokens": r.tokens,
        }
        for r in result.all()
    ]
