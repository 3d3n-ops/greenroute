from sqlalchemy import String, Float, Boolean
from sqlalchemy.orm import Mapped, mapped_column

from infergy.db import Base


class Region(Base):
    __tablename__ = "regions"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)
    display_name: Mapped[str] = mapped_column(String(255), nullable=False)
    electricity_map_zone: Mapped[str | None] = mapped_column(String(100))
    watttime_region: Mapped[str | None] = mapped_column(String(100))
    latitude: Mapped[float | None] = mapped_column(Float)
    longitude: Mapped[float | None] = mapped_column(Float)
    provider: Mapped[str | None] = mapped_column(String(50))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
