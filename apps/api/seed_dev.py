"""Seed the dev database with an org and admin API key."""
import asyncio
import os
import uuid

os.environ.setdefault("INFERGY_DATABASE_URL", "sqlite+aiosqlite:///./dev.db")

from infergy.db import _engine, _session_factory, Base
from infergy.services.keys import create_api_key
from infergy.models.org import Organization
from infergy.models.user import User
import infergy.models  # noqa: F401


async def main():
    engine = _engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with _session_factory()() as db:
        from sqlalchemy import select

        existing = (await db.execute(select(Organization))).scalar_one_or_none()
        if existing:
            print(f"Org already exists: {existing.name} ({existing.id})")
        else:
            org = Organization(name="Infergy Dev")
            db.add(org)
            await db.flush()
            print(f"Created org: {org.name} ({org.id})")

            user = User(
                workos_user_id="dev-user",
                email="dev@infergy.local",
                name="Dev User",
                role="admin",
                org_id=org.id,
            )
            db.add(user)
            await db.flush()

            plaintext, key = await create_api_key(
                db,
                org_id=org.id,
                name="dev-admin",
                created_by=user.id,
                scopes=["inference", "admin"],
            )
            await db.commit()
            print(f"\nAdmin API key (save this):\n  {plaintext}\n")
            print(f"Key prefix: {key.key_prefix}")
            print(f"Key ID:     {key.id}")

    await engine.dispose()


asyncio.run(main())
