import time
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException

from infergy.middleware.auth import require_api_key
from infergy.models.api_key import ApiKey
from infergy.services.pricing import worst_case_cost


@dataclass
class _Bucket:
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)


class RateLimiter:
    """In-process token bucket rate limiter, keyed by API key ID."""

    def __init__(self):
        self._rpm_buckets: dict[str, _Bucket] = {}
        self._tpm_buckets: dict[str, _Bucket] = {}

    def check_rpm(self, key_id: str, limit_rpm: int) -> bool:
        if key_id not in self._rpm_buckets:
            self._rpm_buckets[key_id] = _Bucket(tokens=float(limit_rpm))
        bucket = self._rpm_buckets[key_id]
        now = time.monotonic()
        elapsed = now - bucket.last_refill
        bucket.tokens = min(limit_rpm, bucket.tokens + elapsed * (limit_rpm / 60.0))
        bucket.last_refill = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True
        return False

    def check_tpm(self, key_id: str, limit_tpm: int, tokens_needed: int) -> bool:
        """Pre-check whether the estimated token usage fits in the TPM budget."""
        if key_id not in self._tpm_buckets:
            self._tpm_buckets[key_id] = _Bucket(tokens=float(limit_tpm))
        bucket = self._tpm_buckets[key_id]
        now = time.monotonic()
        elapsed = now - bucket.last_refill
        bucket.tokens = min(limit_tpm, bucket.tokens + elapsed * (limit_tpm / 60.0))
        bucket.last_refill = now
        if bucket.tokens >= tokens_needed:
            bucket.tokens -= tokens_needed
            return True
        return False

    def charge_tpm(self, key_id: str, limit_tpm: int, actual_tokens: int):
        """Adjust TPM bucket after learning the actual token usage."""
        if key_id not in self._tpm_buckets:
            return
        bucket = self._tpm_buckets[key_id]
        now = time.monotonic()
        elapsed = now - bucket.last_refill
        bucket.tokens = min(limit_tpm, bucket.tokens + elapsed * (limit_tpm / 60.0))
        bucket.last_refill = now
        bucket.tokens -= actual_tokens
        # Can go negative — that's intentional; next request will wait for refill


_limiter = RateLimiter()


def get_limiter() -> RateLimiter:
    return _limiter


async def check_rate_limit(key: ApiKey = Depends(require_api_key)) -> ApiKey:
    kid = str(key.id)
    if not _limiter.check_rpm(kid, key.rate_limit_rpm):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded (RPM). Try again shortly.",
            headers={"Retry-After": "1"},
        )
    return key


async def check_spend_cap(key: ApiKey, model: str, max_tokens: int | None):
    """Pre-request spend cap check. Raises 402 if the key would exceed its limit."""
    if key.spend_limit_usd is None:
        return
    reserved = worst_case_cost(model, max_tokens)
    if key.spend_used_usd + reserved > key.spend_limit_usd:
        raise HTTPException(
            status_code=402,
            detail=(
                f"Spend limit would be exceeded. "
                f"Used ${key.spend_used_usd:.4f} of ${key.spend_limit_usd:.2f} limit. "
                f"Estimated cost: ${reserved:.4f}."
            ),
        )
