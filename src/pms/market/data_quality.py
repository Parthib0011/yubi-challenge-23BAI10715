"""Data-quality anomaly injector and validator helpers for MarketSnapshot."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from pms.domain.models import MarketSnapshot
from pms.domain.money import ZERO, round_cash


@dataclass(frozen=True)
class DataQualityFault:
    """Deterministic bad-price injection directive."""

    day: int
    instrument_id: str
    kind: str  # "nan", "zero", "negative", "stale", "jump"
    jump_multiplier: float = 1.5


def inject_data_quality_faults(
    snapshot: MarketSnapshot,
    faults: list[DataQualityFault],
) -> MarketSnapshot:
    """Apply matching bad-data faults for snapshot.day deterministically."""
    matching = [f for f in faults if f.day == snapshot.day]
    if not matching:
        return snapshot

    prices = dict(snapshot.prices)
    raw_prices = dict(snapshot.raw_prices) if snapshot.raw_prices else {
        k: float(v) for k, v in prices.items()
    }
    stale_days = dict(snapshot.stale_days)

    for fault in matching:
        if fault.instrument_id not in prices:
            continue
        if fault.kind == "nan":
            raw_prices[fault.instrument_id] = float("nan")
            prices[fault.instrument_id] = ZERO
        elif fault.kind == "zero":
            raw_prices[fault.instrument_id] = 0.0
            prices[fault.instrument_id] = ZERO
        elif fault.kind == "negative":
            raw_prices[fault.instrument_id] = -10.0
            prices[fault.instrument_id] = Decimal("-10.00")
        elif fault.kind == "stale":
            stale_days[fault.instrument_id] = max(stale_days.get(fault.instrument_id, 0), 5)
            prev = snapshot.prev_prices.get(fault.instrument_id, prices[fault.instrument_id])
            prices[fault.instrument_id] = prev
            raw_prices[fault.instrument_id] = float(prev)
        elif fault.kind == "jump":
            jumped = round_cash(prices[fault.instrument_id] * Decimal(str(fault.jump_multiplier)))
            prices[fault.instrument_id] = jumped
            raw_prices[fault.instrument_id] = float(jumped)

    return snapshot.model_copy(
        update={
            "prices": prices,
            "raw_prices": raw_prices,
            "stale_days": stale_days,
        }
    )
