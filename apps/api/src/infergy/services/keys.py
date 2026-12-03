import hashlib
import secrets
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.config import get_settings
from infergy.models.api_key import ApiKey


def generate_api_key(*, test: bool = False) -> tuple[str, str]:
    """Generate an API key. Returns (plaintext_key, sha256_hash)."""
    settings = get_settings()
    prefix = settings.api_key_test_prefix if test else settings.api_key_prefix
    random_bytes = secrets.token_bytes(32)
    key_body = random_bytes.hex()
    checksum = hashlib.sha256(random_bytes).hexdigest()[:8]
    plaintext = f"{prefix}{key_body}_{checksum}"
    key_hash = hashlib.sha256(plaintext.encode()).hexdigest()
    return plaintext, key_hash


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode()).hexdigest()


async def validate_api_key(db: AsyncSession, plaintext: str) -> ApiKey | None:
    """Validate an API key and return the key record if valid."""
    key_hash = hash_api_key(plaintext)
    stmt = select(ApiKey).where(
        ApiKey.key_hash == key_hash,
        ApiKey.is_active.is_(True),
        ApiKey.revoked_at.is_(None),
    )
    result = await db.execute(stmt)
    key = result.scalar_one_or_none()
    if key is None:
        return None
    if key.expires_at and key.expires_at < datetime.now(timezone.utc):
        return None
    await db.execute(
        update(ApiKey).where(ApiKey.id == key.id).values(last_used_at=datetime.now(timezone.utc))
    )
    await db.commit()
    return key


async def create_api_key(
    db: AsyncSession,
    *,
    org_id,
    name: str | None = None,
    created_by=None,
    scopes: list[str] | None = None,
    allowed_models: list[str] | None = None,
    rate_limit_rpm: int = 60,
    rate_limit_tpm: int = 100_000,
    spend_limit_usd: float | None = None,
    test: bool = False,
) -> tuple[str, ApiKey]:
    """Create a new API key. Returns (plaintext_shown_once, key_record)."""
    plaintext, key_hash = generate_api_key(test=test)
    key = ApiKey(
        key_hash=key_hash,
        key_prefix=plaintext[:16],
        name=name,
        org_id=org_id,
        created_by=created_by,
        scopes=scopes or ["inference"],
        allowed_models=allowed_models or ["*"],
        rate_limit_rpm=rate_limit_rpm,
        rate_limit_tpm=rate_limit_tpm,
        spend_limit_usd=spend_limit_usd,
    )
    db.add(key)
    await db.commit()
    await db.refresh(key)
    return plaintext, key


async def revoke_api_key(db: AsyncSession, key_id) -> bool:
    result = await db.execute(
        update(ApiKey)
        .where(ApiKey.id == key_id, ApiKey.revoked_at.is_(None))
        .values(revoked_at=datetime.now(timezone.utc), is_active=False)
    )
    await db.commit()
    return result.rowcount > 0
