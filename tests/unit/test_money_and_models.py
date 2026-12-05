"""Unit tests for Decimal money helpers and frozen Pydantic domain models."""

from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from pms.domain.enums import AssetClass, CreditRating, OrderSide, RiskClass, SettlementType
from pms.domain.models import ClientProfile, Instrument, Order, Position
from pms.domain.money import (
    ZERO,
    compute_notional,
    floor_shares,
    round_cash,
    to_decimal,
    validate_positive_shares,
)


def test_round_half_even_bankers_rounding() -> None:
    assert round_cash("10.005") == Decimal("10.00")
    assert round_cash("10.015") == Decimal("10.02")
    assert round_cash(12.345) == Decimal("12.34")
    assert round_cash(12.355) == Decimal("12.36")


def test_reject_non_finite_values() -> None:
    with pytest.raises(ValueError):
        to_decimal(float("nan"))
    with pytest.raises(ValueError):
        to_decimal(float("inf"))
    with pytest.raises(TypeError):
        to_decimal(True)  # type: ignore[arg-type]


def test_compute_notional_and_floor_shares() -> None:
    assert compute_notional(15, Decimal("101.25")) == Decimal("1518.75")
    assert floor_shares(Decimal("1000.00"), Decimal("300.00")) == 3
    assert floor_shares(Decimal("100.00"), Decimal("300.00")) == 0
    assert floor_shares(ZERO, Decimal("100.00")) == 0
    with pytest.raises(ValueError):
        floor_shares(Decimal("100.00"), ZERO)
    assert validate_positive_shares(5) == 5
    with pytest.raises(ValueError):
        validate_positive_shares(0)


def test_models_are_frozen() -> None:
    inst = Instrument(
        instrument_id="EQ_01",
        ticker="NIFTY50",
        asset_class=AssetClass.LARGE_CAP_EQUITY,
        issuer_id="ISS_01",
        sector="INDEX",
        esg_flag=True,
        credit_rating=CreditRating.AAA,
        maturity_days=0,
        adv_shares=100_000,
        bid_ask_bps=5.0,
        settlement=SettlementType.T1,
    )
    with pytest.raises(ValidationError):
        inst.adv_shares = 500  # type: ignore[misc]

    pos = Position(instrument_id="EQ_01", shares=10, cost_basis=Decimal("1005.00"))
    assert pos.avg_cost == Decimal("100.50")

    order = Order(
        order_id="ORD-1",
        client_id="C001",
        instrument_id="EQ_01",
        side=OrderSide.BUY,
        shares=10,
        day=1,
    )
    assert order.shares == 10

    client = ClientProfile(
        client_id="C001",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.1,
        kyc_valid_until_day=500,
        benchmark_mix={AssetClass.LARGE_CAP_EQUITY: 0.6, AssetClass.GOVT_BOND: 0.4},
    )
    assert client.initial_capital == Decimal("1000000.00")
