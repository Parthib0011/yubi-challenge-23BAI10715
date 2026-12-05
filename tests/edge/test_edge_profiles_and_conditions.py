"""Edge-case tests covering every mandatory edge condition in project_spec."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from pms.clients import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, ComplianceMonitor, GateState
from pms.domain.enums import GateDecisionKind, OrderSide, Regime, RiskClass
from pms.domain.models import ClientProfile, MarketSnapshot, Order, PortfolioSnapshot, Position
from pms.domain.money import ZERO
from pms.market import build_instrument_universe


def _market(day: int = 10) -> MarketSnapshot:
    universe = build_instrument_universe(40)
    prices = {u.instrument_id: Decimal("1000.00") for u in universe}
    return MarketSnapshot(
        day=day,
        prices=prices,
        prev_prices=prices,
        adv_shares={u.instrument_id: u.adv_shares for u in universe},
        bid_ask_bps={u.instrument_id: u.bid_ask_bps for u in universe},
        credit_ratings={u.instrument_id: u.credit_rating for u in universe},
        stale_days={u.instrument_id: 0 for u in universe},
        regime=Regime.CALM,
        vol_sigma={u.instrument_id: 0.01 for u in universe},
    )


def test_tiny_capital_cannot_afford_one_expensive_share_and_zero_cash() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)
    market = _market()
    prices = dict(market.prices)
    prices["LC_EQ_02"] = Decimal("5000.00")
    market = market.model_copy(update={"prices": prices, "prev_prices": prices})

    client = ClientProfile(
        client_id="C_TINY",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("3000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    tiny_port = PortfolioSnapshot(
        client_id="C_TINY",
        day=10,
        cash=Decimal("3000.00"),
        positions={},
        initial_nav=Decimal("3000.00"),
    )
    order = Order(
        order_id="O_TINY1",
        client_id="C_TINY",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=1,
        day=10,
    )
    dec_tiny = gate.evaluate(order, GateState(tiny_port, client, market))
    assert dec_tiny.kind == GateDecisionKind.REJECT

    zero_cash_port = tiny_port.model_copy(update={"cash": ZERO})
    assert (
        gate.evaluate(
            order.model_copy(update={"order_id": "O_ZC"}),
            GateState(zero_cash_port, client, market),
        ).kind
        == GateDecisionKind.REJECT
    )


def test_all_restricted_universe_and_horizon_shorter_than_all_bonds() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)
    all_ids = frozenset(u.instrument_id for u in universe)
    market = _market().model_copy(update={"restricted_instruments": all_ids})

    client = ClientProfile(
        client_id="C_REST",
        risk_class=RiskClass.CONSERVATIVE,
        initial_capital=Decimal("1000000.00"),
        horizon_years=0.1,  # 36.5d + 90d = 126.5d < shortest 180d GOVT_BOND
        liquidity_need_pct=1.0,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.CONSERVATIVE),
    )
    port = PortfolioSnapshot(
        client_id="C_REST",
        day=10,
        cash=Decimal("1000000.00"),
        positions={},
        initial_nav=Decimal("1000000.00"),
    )

    # All-restricted BUY rejected by R06
    o1 = Order(
        order_id="O_ALLR",
        client_id="C_REST",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=10,
        day=10,
    )
    assert gate.evaluate(o1, GateState(port, client, market)).kind == GateDecisionKind.REJECT

    # Unrestrict universe, test horizon < all bond maturities (180d > 126.5d)
    open_market = market.model_copy(update={"restricted_instruments": frozenset()})
    o_bond = Order(
        order_id="O_SHRT",
        client_id="C_REST",
        instrument_id="GV_BD_01",
        side=OrderSide.BUY,
        shares=10,
        day=10,
    )
    dec_bond = gate.evaluate(o_bond, GateState(port, client, open_market))
    assert dec_bond.kind == GateDecisionKind.REJECT
    assert "R10" in dec_bond.rule_ids


def test_simultaneous_restricted_plus_drift_and_holiday_gap() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)
    monitor = ComplianceMonitor(universe, rules)
    market = _market(day=25).model_copy(update={"restricted_instruments": frozenset({"LC_EQ_02"})})

    client = ClientProfile(
        client_id="C_SIM",
        risk_class=RiskClass.CONSERVATIVE,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.CONSERVATIVE),
    )
    port = PortfolioSnapshot(
        client_id="C_SIM",
        day=25,
        cash=Decimal("500000.00"),
        positions={
            "LC_EQ_02": Position(
                instrument_id="LC_EQ_02", shares=500, cost_basis=Decimal("500000.00")
            )
        },
        initial_nav=Decimal("1000000.00"),
        last_trade_day_by_instrument={"LC_EQ_02": (23, OrderSide.BUY)},
    )
    rep = monitor.inspect_eod(port, client, market)
    assert any(b.startswith("R06") for b in rep.passive_breaches)
    assert any(b.startswith("R02") for b in rep.passive_breaches)

    cures = monitor.plan_cure_orders(port, client, market)
    assert len(cures) >= 1
    # Even with 2-day holiday gap since last BUY, CURE sell passes R09 cooldown and cures!
    dec = gate.evaluate(cures[0], GateState(port, client, market))
    assert dec.kind in (GateDecisionKind.APPROVE, GateDecisionKind.REPAIR)

    # Holiday gap / stale quote (> max_stale_days=2) blocks non-cure trades
    stale_m = replace(
        GateState(port, client, market),
        market=market.model_copy(
            update={
                "restricted_instruments": frozenset(),
                "stale_days": {**market.stale_days, "GV_BD_01": 4},
            }
        ),
    )
    stale_buy = Order(
        order_id="O_HOL",
        client_id="C_SIM",
        instrument_id="GV_BD_01",
        side=OrderSide.BUY,
        shares=10,
        day=25,
    )
    assert "R13" in gate.evaluate(stale_buy, stale_m).rule_ids
