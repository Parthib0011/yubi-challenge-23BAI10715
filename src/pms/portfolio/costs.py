"""Transaction cost, spread, fee, and square-root market impact model."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from pms.domain.enums import OrderSide
from pms.domain.money import ZERO, compute_notional, round_cash


@dataclass(frozen=True)
class FeeSchedule:
    """Fee and market-impact configuration parameters."""

    brokerage_bps: float = 2.0
    statutory_bps: float = 3.0
    impact_coeff: float = 0.15


def simulate_execution_price_and_fee(
    ref_price: Decimal,
    side: OrderSide,
    shares: int,
    adv_shares: int,
    bid_ask_bps: float,
    schedule: FeeSchedule = FeeSchedule(),
) -> tuple[Decimal, Decimal]:
    """Compute realistic fill price (with half-spread + sqrt impact) and Decimal fee.

    Returns (fill_price, total_fee) quantized to 2dp ROUND_HALF_EVEN.
    """
    if shares <= 0 or ref_price <= ZERO:
        raise ValueError(f"Invalid shares={shares} or ref_price={ref_price}")

    half_spread_frac = 0.5 * (bid_ask_bps / 10_000.0)
    participation = float(shares) / float(max(1, adv_shares))
    impact_frac = schedule.impact_coeff * float(np.sqrt(max(0.0, participation))) * 0.01
    slippage = half_spread_frac + impact_frac

    raw_ref = float(ref_price)
    if side == OrderSide.BUY:
        raw_fill = raw_ref * (1.0 + slippage)
    else:
        raw_fill = max(0.01, raw_ref * (1.0 - slippage))

    fill_price = max(Decimal("0.01"), round_cash(raw_fill))
    notional = compute_notional(shares, fill_price)
    fee_bps = (schedule.brokerage_bps + schedule.statutory_bps) / 10_000.0
    fee = round_cash(float(notional) * fee_bps)
    return fill_price, fee
