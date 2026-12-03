from fastapi import Depends, HTTPException, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from infergy.db import get_db
from infergy.models.api_key import ApiKey
from infergy.services.keys import validate_api_key

security = HTTPBearer()


async def require_api_key(
    credentials: HTTPAuthorizationCredentials = Security(security),
    db: AsyncSession = Depends(get_db),
) -> ApiKey:
    """Validate the Bearer token as an Infergy API key."""
    token = credentials.credentials
    if not (token.startswith("inf_live_") or token.startswith("inf_test_")):
        raise HTTPException(status_code=401, detail="Invalid API key format.")
    key = await validate_api_key(db, token)
    if key is None:
        raise HTTPException(status_code=401, detail="Invalid or expired API key.")
    return key


def require_scope(scope: str):
    """Dependency that checks the API key has the required scope."""
    async def check(key: ApiKey = Depends(require_api_key)) -> ApiKey:
        if "*" in key.scopes or scope in key.scopes:
            return key
        raise HTTPException(
            status_code=403,
            detail=f"API key lacks required scope: {scope}",
        )
    return check
