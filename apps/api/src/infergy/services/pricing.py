"""Model pricing table for cost estimation and usage tracking.

Prices in USD per million tokens. Updated as of 2026-12.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_m: float
    output_per_m: float
    cached_input_per_m: float = 0.0


PRICES: dict[str, ModelPrice] = {
    "gpt-4o": ModelPrice(2.50, 10.00, 1.25),
    "gpt-4o-mini": ModelPrice(0.15, 0.60, 0.075),
    "gpt-4.1": ModelPrice(2.00, 8.00, 0.50),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, 0.10),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, 0.025),
    "o3": ModelPrice(10.00, 40.00, 2.50),
    "o3-mini": ModelPrice(1.10, 4.40, 0.55),
    "o4-mini": ModelPrice(1.10, 4.40, 0.55),
    "claude-opus-4": ModelPrice(15.00, 75.00, 1.50),
    "claude-sonnet-4": ModelPrice(3.00, 15.00, 0.30),
    "claude-sonnet-4-5": ModelPrice(3.00, 15.00, 0.30),
    "claude-haiku-4": ModelPrice(0.80, 4.00, 0.08),
    "claude-opus-5-5": ModelPrice(15.00, 75.00, 1.50),
    "claude-sonnet-5-5": ModelPrice(3.00, 15.00, 0.30),
    "claude-haiku-5-5": ModelPrice(0.80, 4.00, 0.08),
    "gemini-2.5-pro": ModelPrice(1.25, 10.00, 0.3125),
    "gemini-2.5-flash": ModelPrice(0.15, 0.60, 0.0375),
}

_FALLBACK = ModelPrice(5.00, 15.00, 1.25)


def get_price(model: str) -> ModelPrice:
    return PRICES.get(model, _FALLBACK)


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cached_tokens: int = 0,
) -> float:
    p = get_price(model)
    uncached = max(0, input_tokens - cached_tokens)
    return (
        uncached * p.input_per_m / 1_000_000
        + cached_tokens * p.cached_input_per_m / 1_000_000
        + output_tokens * p.output_per_m / 1_000_000
    )


def worst_case_cost(model: str, max_tokens: int | None) -> float:
    """Estimate the worst-case cost for a request (for spend cap reservation)."""
    p = get_price(model)
    out = max_tokens or 4096
    return out * p.output_per_m / 1_000_000
