import time
from collections import defaultdict
from dataclasses import dataclass, field

from fastapi import Depends, HTTPException

from infergy.middleware.auth import require_api_key
from infergy.models.api_key import ApiKey


@dataclass
class _Bucket:
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)


class RateLimiter:
    """In-process token bucket rate limiter, keyed by API key ID."""

    def __init__(self):
        self._buckets: dict[str, _Bucket] = {}

    def check(self, key_id: str, limit_rpm: int) -> bool:
        if key_id not in self._buckets:
            self._buckets[key_id] = _Bucket(tokens=float(limit_rpm))
        bucket = self._buckets[key_id]
        now = time.monotonic()
        elapsed = now - bucket.last_refill
        refill = elapsed * (limit_rpm / 60.0)
        bucket.tokens = min(limit_rpm, bucket.tokens + refill)
        bucket.last_refill = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True
        return False


_limiter = RateLimiter()


async def check_rate_limit(key: ApiKey = Depends(require_api_key)) -> ApiKey:
    if not _limiter.check(str(key.id), key.rate_limit_rpm):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Try again shortly.",
            headers={"Retry-After": "1"},
        )
    return key
