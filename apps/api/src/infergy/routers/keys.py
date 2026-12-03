import uuid

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.db import get_db
from infergy.middleware.auth import require_api_key, require_scope
from infergy.models.api_key import ApiKey
from infergy.services.keys import create_api_key, revoke_api_key

router = APIRouter(prefix="/v1/keys", tags=["keys"])


class CreateKeyRequest(BaseModel):
    name: str | None = None
    scopes: list[str] = ["inference"]
    allowed_models: list[str] = ["*"]
    rate_limit_rpm: int = 60
    rate_limit_tpm: int = 100_000
    spend_limit_usd: float | None = None


class KeyResponse(BaseModel):
    id: str
    key_prefix: str
    name: str | None
    scopes: list
    allowed_models: list
    rate_limit_rpm: int
    rate_limit_tpm: int
    spend_limit_usd: float | None
    is_active: bool
    created_at: str
    last_used_at: str | None


class CreateKeyResponse(BaseModel):
    key: str
    id: str
    key_prefix: str
    name: str | None
    message: str = "Store this key securely. It will not be shown again."


@router.post("", response_model=CreateKeyResponse)
async def create_key(
    body: CreateKeyRequest,
    api_key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
):
    plaintext, key = await create_api_key(
        db,
        org_id=api_key.org_id,
        name=body.name,
        created_by=api_key.created_by,
        scopes=body.scopes,
        allowed_models=body.allowed_models,
        rate_limit_rpm=body.rate_limit_rpm,
        rate_limit_tpm=body.rate_limit_tpm,
        spend_limit_usd=body.spend_limit_usd,
    )
    return CreateKeyResponse(
        key=plaintext,
        id=str(key.id),
        key_prefix=key.key_prefix,
        name=key.name,
    )


@router.get("", response_model=list[KeyResponse])
async def list_keys(
    api_key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(ApiKey).where(ApiKey.org_id == api_key.org_id).order_by(ApiKey.created_at.desc())
    result = await db.execute(stmt)
    keys = result.scalars().all()
    return [
        KeyResponse(
            id=str(k.id),
            key_prefix=k.key_prefix,
            name=k.name,
            scopes=k.scopes,
            allowed_models=k.allowed_models,
            rate_limit_rpm=k.rate_limit_rpm,
            rate_limit_tpm=k.rate_limit_tpm,
            spend_limit_usd=k.spend_limit_usd,
            is_active=k.is_active,
            created_at=k.created_at.isoformat(),
            last_used_at=k.last_used_at.isoformat() if k.last_used_at else None,
        )
        for k in keys
    ]


@router.delete("/{key_id}")
async def revoke_key(
    key_id: uuid.UUID,
    api_key: ApiKey = Depends(require_scope("admin")),
    db: AsyncSession = Depends(get_db),
):
    revoked = await revoke_api_key(db, key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail="Key not found or already revoked.")
    return {"status": "revoked", "id": str(key_id)}
