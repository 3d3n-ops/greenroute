import uuid
from datetime import datetime

from sqlalchemy import String, Float, DateTime, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column

from infergy.db import Base


class Organization(Base):
    __tablename__ = "organizations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    workos_org_id: Mapped[str | None] = mapped_column(String(255), unique=True)
    routing_mode: Mapped[str] = mapped_column(String(50), default="balanced")
    carbon_weight: Mapped[float] = mapped_column(Float, default=0.3)
    cost_weight: Mapped[float] = mapped_column(Float, default=0.3)
    latency_weight: Mapped[float] = mapped_column(Float, default=0.4)
    monthly_spend_limit_usd: Mapped[float | None] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())
