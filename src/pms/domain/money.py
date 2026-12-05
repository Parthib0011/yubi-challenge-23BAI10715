"""Deterministic Decimal money and share-count arithmetic helpers.

Invariants:
- All monetary quantities are quantized to 2 decimal places using ROUND_HALF_EVEN.
- Non-finite floats (NaN, Inf) are rejected immediately.
- Share counts are strictly non-negative integers.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

CASH_QUANT = Decimal("0.01")
ZERO = Decimal("0.00")
ONE = Decimal("1.00")


def to_decimal(value: Decimal | int | float | str) -> Decimal:
    """Convert numeric input to a finite Decimal without float binary artifacts."""
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal: {value}")
        return value
    if isinstance(value, bool):
        raise TypeError("Boolean cannot be converted to money Decimal")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float: {value}")
        return Decimal(str(value))
    try:
        dec = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid Decimal string: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite Decimal string: {value!r}")
    return dec


def round_cash(value: Decimal | int | float | str) -> Decimal:
    """Round a monetary amount to 2 decimal places using ROUND_HALF_EVEN."""
    return to_decimal(value).quantize(CASH_QUANT, rounding=ROUND_HALF_EVEN)


def compute_notional(shares: int, price: Decimal | int | float | str) -> Decimal:
    """Compute cash notional for integer shares at a given price (2dp ROUND_HALF_EVEN)."""
    if shares < 0:
        raise ValueError(f"Share count cannot be negative: {shares}")
    price_dec = to_decimal(price)
    if price_dec < Decimal("0"):
        raise ValueError(f"Price cannot be negative: {price_dec}")
    return round_cash(Decimal(shares) * price_dec)


def floor_shares(notional: Decimal | int | float | str, price: Decimal | int | float | str) -> int:
    """Compute maximum affordable integer shares for a cash budget and positive price."""
    notional_dec = round_cash(notional)
    price_dec = to_decimal(price)
    if price_dec <= Decimal("0"):
        raise ValueError(f"Price must be positive to compute shares: {price_dec}")
    if notional_dec <= ZERO:
        return 0
    return int(notional_dec // price_dec)


def validate_positive_shares(shares: int) -> int:
    """Ensure share quantity is a strictly positive integer."""
    if isinstance(shares, bool) or not isinstance(shares, int):
        raise TypeError(f"Shares must be int, got {type(shares).__name__}")
    if shares <= 0:
        raise ValueError(f"Shares must be positive, got {shares}")
    return shares
