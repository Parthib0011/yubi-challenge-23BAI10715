"""Coverage and edge-case tests for ComplianceMonitor, TokenAuthority, and rule branches."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import numpy as np

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, ComplianceMonitor, GateState, TokenAuthority
from pms.domain.enums import (
    CreditRating,
    GateDecisionKind,
    OrderIntent,
    OrderSide,
    OrderType,
    Regime,
    RiskClass,
)
from pms.domain.models import ClientProfile, MarketSnapshot, Order, PortfolioSnapshot, Position
from pms.market.universe import build_instrument_universe


def test_monitor_cures_all_passive_breach_types() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    monitor = ComplianceMonitor(universe, rules)

    client = ClientProfile(
        client_id="C_MON",
        risk_class=RiskClass.CONSERVATIVE,
        initial_capital=Decimal("1000000.00"),
        horizon_years=1.0,
        liquidity_need_pct=0.80,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.CONSERVATIVE),
    )
    # Deliberately hold ineligible crypto, over-concentrated equity, downgraded/long bond, and T+2
    portfolio = PortfolioSnapshot(
        client_id="C_MON",
        day=10,
        cash=Decimal("100000.00"),
        positions={
            "CR_ET_01": Position(
                instrument_id="CR_ET_01", shares=100, cost_basis=Decimal("100000.00")
            ),
            "LC_EQ_02": Position(
                instrument_id="LC_EQ_02", shares=350, cost_basis=Decimal("350000.00")
            ),
            "IG_BD_04": Position(
                instrument_id="IG_BD_04", shares=200, cost_basis=Decimal("200000.00")
            ),
            "IN_EQ_01": Position(
                instrument_id="IN_EQ_01", shares=250, cost_basis=Decimal("250000.00")
            ),
        },
        initial_nav=Decimal("1000000.00"),
    )
    prices = {inst.instrument_id: Decimal("1000.00") for inst in universe}
    ratings = {inst.instrument_id: inst.credit_rating for inst in universe}
    ratings["IG_BD_04"] = CreditRating.D
    market = MarketSnapshot(
        day=10,
        prices=prices,
        prev_prices=prices,
        adv_shares={inst.instrument_id: inst.adv_shares for inst in universe},
        bid_ask_bps={inst.instrument_id: inst.bid_ask_bps for inst in universe},
        credit_ratings=ratings,
        stale_days={inst.instrument_id: 0 for inst in universe},
        regime=Regime.STRESS,
        vol_sigma={inst.instrument_id: 0.03 for inst in universe},
    )
    cov = np.eye(40, dtype=np.float64) * (0.25**2)

    report = monitor.inspect_eod(portfolio, client, market, cov_matrix=cov)
    assert any(b.startswith("R01") for b in report.passive_breaches)
    assert any(b.startswith("R02") for b in report.passive_breaches)
    assert any(b.startswith("R03") for b in report.passive_breaches)
    assert any(b.startswith("R04") for b in report.passive_breaches)
    assert any(b.startswith("R05") for b in report.passive_breaches)
    assert any(b.startswith("R08") for b in report.passive_breaches)
    assert any(b.startswith("R10") for b in report.passive_breaches)

    cures = monitor.plan_cure_orders(portfolio, client, market, cov_matrix=cov)
    assert len(cures) >= 4
    assert all(o.intent == OrderIntent.CURE and o.side == OrderSide.SELL for o in cures)

    # Clean portfolio yields no cures
    clean_port = portfolio.model_copy(update={"cash": Decimal("1000000.00"), "positions": {}})
    assert monitor.plan_cure_orders(clean_port, client, market) == ()


def test_remaining_rule_and_gate_branches() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)

    client = ClientProfile(
        client_id="C_BR",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    portfolio = PortfolioSnapshot(
        client_id="C_BR",
        day=10,
        cash=Decimal("1000000.00"),
        positions={},
        ytd_costs=Decimal("19999.00"),
        initial_nav=Decimal("1000000.00"),
        last_trade_day_by_instrument={"LC_EQ_02": (8, OrderSide.SELL)},
    )
    prices = {inst.instrument_id: Decimal("1000.00") for inst in universe}
    prev_prices = dict(prices)
    prev_prices["LC_EQ_03"] = Decimal("500.00")  # 100% jump -> R13 jump reject
    market = MarketSnapshot(
        day=10,
        prices=prices,
        prev_prices=prev_prices,
        adv_shares={inst.instrument_id: inst.adv_shares for inst in universe},
        bid_ask_bps={inst.instrument_id: inst.bid_ask_bps for inst in universe},
        credit_ratings={inst.instrument_id: inst.credit_rating for inst in universe},
        stale_days={inst.instrument_id: 0 for inst in universe},
        regime=Regime.CALM,
        vol_sigma={inst.instrument_id: 0.01 for inst in universe},
        raw_prices={inst.instrument_id: 1000.0 for inst in universe} | {"LC_EQ_04": float("nan")},
    )
    state = GateState(portfolio=portfolio, client=client, market=market)

    # Unknown instrument
    d_unk = gate.evaluate(
        Order(
            order_id="O_UNK",
            client_id="C_BR",
            instrument_id="NOPE",
            side=OrderSide.BUY,
            shares=5,
            day=10,
        ),
        state,
    )
    assert d_unk.kind == GateDecisionKind.REJECT

    # Wrong client_id (R15)
    d_cli = gate.evaluate(
        Order(
            order_id="O_CLI",
            client_id="OTHER",
            instrument_id="LC_EQ_05",
            side=OrderSide.BUY,
            shares=5,
            day=10,
        ),
        state,
    )
    assert d_cli.kind == GateDecisionKind.REJECT
    assert "R15" in d_cli.rule_ids

    # NaN raw price (R13)
    d_nan = gate.evaluate(
        Order(
            order_id="O_NAN",
            client_id="C_BR",
            instrument_id="LC_EQ_04",
            side=OrderSide.BUY,
            shares=5,
            day=10,
        ),
        state,
    )
    assert "R13" in d_nan.rule_ids

    # Jump price (R13)
    d_jmp = gate.evaluate(
        Order(
            order_id="O_JMP",
            client_id="C_BR",
            instrument_id="LC_EQ_03",
            side=OrderSide.BUY,
            shares=5,
            day=10,
        ),
        state,
    )
    assert "R13" in d_jmp.rule_ids

    # LIMIT order missing limit_price (R14)
    d_lim_none = gate.evaluate(
        Order(
            order_id="O_LIM0",
            client_id="C_BR",
            instrument_id="LC_EQ_05",
            side=OrderSide.BUY,
            shares=5,
            order_type=OrderType.LIMIT,
            limit_price=None,
            day=10,
        ),
        state,
    )
    assert "R14" in d_lim_none.rule_ids

    # R09 round-trip cooldown & cost drag
    d_cd = gate.evaluate(
        Order(
            order_id="O_CD",
            client_id="C_BR",
            instrument_id="LC_EQ_02",
            side=OrderSide.BUY,
            shares=5,
            day=10,
        ),
        state,
    )
    assert "R09" in d_cd.rule_ids

    # R09 daily turnover repair
    clean_port = portfolio.model_copy(update={"ytd_costs": Decimal("0.00")})
    d_turn = gate.evaluate(
        Order(
            order_id="O_TURN",
            client_id="C_BR",
            instrument_id="GV_BD_01",
            side=OrderSide.BUY,
            shares=400,
            day=10,
        ),
        replace(state, portfolio=clean_port),
    )
    assert d_turn.kind == GateDecisionKind.REPAIR
    assert d_turn.approved_order is not None

    # TokenAuthority checks
    auth = gate.token_authority
    assert isinstance(auth, TokenAuthority)
    assert auth.verify(d_turn.approved_order, expected_rules_version="0.0.0") is False
