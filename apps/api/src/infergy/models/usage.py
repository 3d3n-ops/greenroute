import uuid
from datetime import datetime

from sqlalchemy import String, Integer, Float, Boolean, DateTime, Uuid, ForeignKey, func
from sqlalchemy.orm import Mapped, mapped_column

from infergy.db import Base


class UsageLog(Base):
    __tablename__ = "usage_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    api_key_id: Mapped[uuid.UUID] = mapped_column(Uuid(), nullable=False)
    org_id: Mapped[uuid.UUID] = mapped_column(Uuid(), nullable=False, index=True)
    request_id: Mapped[uuid.UUID] = mapped_column(Uuid(), nullable=False)
    model: Mapped[str] = mapped_column(String(255), nullable=False)
    requested_model: Mapped[str | None] = mapped_column(String(255))
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    region: Mapped[str | None] = mapped_column(String(100))
    input_tokens: Mapped[int | None] = mapped_column(Integer)
    output_tokens: Mapped[int | None] = mapped_column(Integer)
    reasoning_tokens: Mapped[int | None] = mapped_column(Integer)
    cached_input_tokens: Mapped[int | None] = mapped_column(Integer)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    carbon_grams: Mapped[float | None] = mapped_column(Float)
    energy_joules: Mapped[float | None] = mapped_column(Float)
    carbon_intensity_gco2_kwh: Mapped[float | None] = mapped_column(Float)
    ttft_ms: Mapped[int | None] = mapped_column(Integer)
    latency_ms: Mapped[int | None] = mapped_column(Integer)
    routing_mode: Mapped[str | None] = mapped_column(String(50))
    was_escalated: Mapped[bool] = mapped_column(Boolean, default=False)
    finish_reason: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
