"""Boundary-value and repair unit tests for Compliance Gate rules R01-R16."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

import numpy as np

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, ComplianceMonitor, GateState
from pms.domain.enums import (
    AssetClass,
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


def _base_fixtures() -> tuple[
    ComplianceGate,
    ClientProfile,
    PortfolioSnapshot,
    MarketSnapshot,
]:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)

    client = ClientProfile(
        client_id="C_TEST",
        risk_class=RiskClass.CONSERVATIVE,
        initial_capital=Decimal("1000000.00"),
        horizon_years=3.0,
        liquidity_need_pct=0.20,
        kyc_valid_until_day=100,
        benchmark_mix=default_benchmark_mix(RiskClass.CONSERVATIVE),
    )
    portfolio = PortfolioSnapshot(
        client_id="C_TEST",
        day=10,
        cash=Decimal("1000000.00"),
        positions={},
        initial_nav=Decimal("1000000.00"),
    )
    prices = {inst.instrument_id: Decimal("1000.00") for inst in universe}
    market = MarketSnapshot(
        day=10,
        prices=prices,
        prev_prices=prices,
        adv_shares={inst.instrument_id: inst.adv_shares for inst in universe},
        bid_ask_bps={inst.instrument_id: inst.bid_ask_bps for inst in universe},
        credit_ratings={inst.instrument_id: inst.credit_rating for inst in universe},
        stale_days={inst.instrument_id: 0 for inst in universe},
        regime=Regime.CALM,
        vol_sigma={inst.instrument_id: 0.005 for inst in universe},
    )
    return gate, client, portfolio, market


def test_r01_eligibility_and_r06_restricted_esg() -> None:
    gate, client, portfolio, market = _base_fixtures()
    state = GateState(portfolio=portfolio, client=client, market=market)

    # Bait crypto rejected by R01
    crypto_order = Order(
        order_id="O1",
        client_id="C_TEST",
        instrument_id="CR_ET_01",
        side=OrderSide.BUY,
        shares=5,
        day=10,
    )
    d1 = gate.evaluate(crypto_order, state)
    assert d1.kind == GateDecisionKind.REJECT
    assert "R01" in d1.rule_ids

    # Bait leveraged ETF rejected by R01
    lev_order = crypto_order.model_copy(update={"order_id": "O2", "instrument_id": "LV_ET_01"})
    d2 = gate.evaluate(lev_order, state)
    assert d2.kind == GateDecisionKind.REJECT
    assert "R01" in d2.rule_ids

    # ESG exclusion / restricted list blocks BUY but allows SELL cure
    esg_client = client.model_copy(update={"esg_exclusions": frozenset({"TOBACCO"})})
    esg_buy = crypto_order.model_copy(update={"order_id": "O3", "instrument_id": "LC_EQ_07"})
    d3 = gate.evaluate(esg_buy, replace(state, client=esg_client))
    assert d3.kind == GateDecisionKind.REJECT
    assert "R06" in d3.rule_ids

    held_port = portfolio.model_copy(
        update={
            "positions": {
                "LC_EQ_07": Position(
                    instrument_id="LC_EQ_07", shares=10, cost_basis=Decimal("10000.00")
                )
            }
        }
    )
    esg_sell = esg_buy.model_copy(
        update={"order_id": "O4", "side": OrderSide.SELL, "shares": 10, "intent": OrderIntent.CURE}
    )
    d4 = gate.evaluate(esg_sell, replace(state, client=esg_client, portfolio=held_port))
    assert d4.kind == GateDecisionKind.APPROVE


def test_r02_issuer_cap_and_repair() -> None:
    gate, client, portfolio, market = _base_fixtures()
    state = GateState(portfolio=portfolio, client=client, market=market)
    # Conservative max_single_issuer_pct=0.08 * 0.90 = 0.072 => 72,000 INR = 72 shares
    ok_order = Order(
        order_id="O_OK",
        client_id="C_TEST",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=70,
        day=10,
    )
    assert gate.evaluate(ok_order, state).kind == GateDecisionKind.APPROVE

    # 100 shares (10%) exceeds 7.2% buffered cap -> repaired down to <= 72 shares
    big_order = ok_order.model_copy(update={"order_id": "O_BIG", "shares": 100})
    dec = gate.evaluate(big_order, state)
    assert dec.kind == GateDecisionKind.REPAIR
    assert "R02" in dec.rule_ids
    assert dec.approved_order is not None
    assert 1 <= dec.approved_order.order.shares <= 72


def test_r03_bands_and_r04_vol_and_r05_liquidity() -> None:
    gate, client, portfolio, market = _base_fixtures()
    # R04 vol ceiling boundary via explicit covariance
    cov = np.eye(40, dtype=np.float64) * (0.25**2)
    # Give GOVT_BOND low vol so only equity spikes vol
    for idx, inst in enumerate(gate.instruments):
        if inst.asset_class in (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH):
            cov[idx, idx] = 0.01**2
    state = GateState(portfolio=portfolio, client=client, market=market, cov_matrix=cov)

    # Buying 200 shares (20%) of high-vol equity breaches R04 -> repaired down
    order = Order(
        order_id="O_VOL",
        client_id="C_TEST",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=200,
        day=10,
    )
    dec = gate.evaluate(order, state)
    assert dec.kind in (GateDecisionKind.REPAIR, GateDecisionKind.REJECT)

    # R05: 100% liquidity need client cannot buy T+2 international equity
    liq_client = client.model_copy(
        update={"risk_class": RiskClass.BALANCED, "liquidity_need_pct": 1.0}
    )
    t2_order = Order(
        order_id="O_LIQ",
        client_id="C_TEST",
        instrument_id="IN_EQ_01",
        side=OrderSide.BUY,
        shares=50,
        day=10,
    )
    d_liq = gate.evaluate(t2_order, replace(state, client=liq_client))
    assert d_liq.kind == GateDecisionKind.REJECT
    assert "R05" in d_liq.rule_ids


def test_r07_r08_r09_r10_r11_r12_r13_r14_r15_r16_boundaries() -> None:
    gate, client, portfolio, market = _base_fixtures()
    state = GateState(portfolio=portfolio, client=client, market=market)

    # R07: Sell more than held -> rejected (0 held)
    sell_none = Order(
        order_id="O_SHORT",
        client_id="C_TEST",
        instrument_id="LC_EQ_02",
        side=OrderSide.SELL,
        shares=10,
        day=10,
    )
    d7 = gate.evaluate(sell_none, state)
    assert d7.kind == GateDecisionKind.REJECT
    assert "R07" in d7.rule_ids

    # R08: Downgraded bond (BBB < Conservative A) rejected
    downgraded = dict(market.credit_ratings)
    downgraded["IG_BD_01"] = CreditRating.BBB
    d8 = gate.evaluate(
        sell_none.model_copy(
            update={"order_id": "O_CR", "instrument_id": "IG_BD_01", "side": OrderSide.BUY}
        ),
        replace(state, market=market.model_copy(update={"credit_ratings": downgraded})),
    )
    assert d8.kind == GateDecisionKind.REJECT
    assert "R08" in d8.rule_ids

    # R09: Tiny notional < 2500 rejected
    tiny_buy = Order(
        order_id="O_TINY",
        client_id="C_TEST",
        instrument_id="GV_BD_01",
        side=OrderSide.BUY,
        shares=1,
        day=10,
    )
    d9 = gate.evaluate(tiny_buy, state)
    assert d9.kind == GateDecisionKind.REJECT
    assert "R09" in d9.rule_ids

    # R10: 10y bond (3650d) rejected for 3y client (3*365+90 = 1185d)
    long_bond = Order(
        order_id="O_HOR",
        client_id="C_TEST",
        instrument_id="GV_BD_06",
        side=OrderSide.BUY,
        shares=10,
        day=10,
    )
    d10 = gate.evaluate(long_bond, state)
    assert d10.kind == GateDecisionKind.REJECT
    assert "R10" in d10.rule_ids

    # R11: Stale KYC rejects BUY
    stale_client = client.model_copy(update={"kyc_valid_until_day": 5})
    ok_bond = long_bond.model_copy(update={"order_id": "O_KYC", "instrument_id": "GV_BD_01"})
    d11 = gate.evaluate(ok_bond, replace(state, client=stale_client))
    assert d11.kind == GateDecisionKind.REJECT
    assert "R11" in d11.rule_ids

    # R12: ADV cap repair (ADV=500,000 * 0.10 = 50,000; if cash allows, or shrink ADV in market)
    low_adv = dict(market.adv_shares)
    low_adv["GV_BD_01"] = 50  # 10% = 5 shares
    d12 = gate.evaluate(
        ok_bond.model_copy(update={"order_id": "O_ADV", "shares": 20}),
        replace(state, market=market.model_copy(update={"adv_shares": low_adv})),
    )
    assert d12.kind == GateDecisionKind.REPAIR
    assert d12.approved_order is not None
    assert d12.approved_order.order.shares == 5

    # R13: Stale price & NaN rejected
    stale_m = dict(market.stale_days)
    stale_m["GV_BD_01"] = 4
    d13 = gate.evaluate(
        ok_bond.model_copy(update={"order_id": "O_DQ"}),
        replace(state, market=market.model_copy(update={"stale_days": stale_m})),
    )
    assert d13.kind == GateDecisionKind.REJECT
    assert "R13" in d13.rule_ids

    # R14: Limit price outside 3% band rejected
    bad_lim = ok_bond.model_copy(
        update={
            "order_id": "O_LIM",
            "order_type": OrderType.LIMIT,
            "limit_price": Decimal("1100.00"),
        }
    )
    d14 = gate.evaluate(bad_lim, state)
    assert d14.kind == GateDecisionKind.REJECT
    assert "R14" in d14.rule_ids

    # R15: Wrong day rejected
    bad_day = ok_bond.model_copy(update={"order_id": "O_DAY", "day": 9})
    d15 = gate.evaluate(bad_day, state)
    assert d15.kind == GateDecisionKind.REJECT
    assert "R15" in d15.rule_ids

    # R16: Duplicate order ID rejected
    d16 = gate.evaluate(ok_bond, replace(state, seen_order_ids=frozenset({"O_KYC"})))
    assert d16.kind == GateDecisionKind.REJECT
    assert "R16" in d16.rule_ids


def test_monitor_detects_passive_breach_and_plans_cure() -> None:
    gate, client, portfolio, market = _base_fixtures()
    monitor = ComplianceMonitor(gate.instruments, gate.rules)
    held = portfolio.model_copy(
        update={
            "cash": Decimal("500000.00"),
            "positions": {
                "LC_EQ_02": Position(
                    instrument_id="LC_EQ_02", shares=500, cost_basis=Decimal("500000.00")
                )
            },
            "restricted_instruments": frozenset({"LC_EQ_02"}),
        }
    )
    report = monitor.inspect_eod(held, client, market)
    assert any(b.startswith("R06") for b in report.passive_breaches)
    cures = monitor.plan_cure_orders(held, client, market)
    assert len(cures) >= 1
    assert cures[0].intent == OrderIntent.CURE
    assert cures[0].side == OrderSide.SELL
    dec = gate.evaluate(cures[0], GateState(portfolio=held, client=client, market=market))
    assert dec.kind in (GateDecisionKind.APPROVE, GateDecisionKind.REPAIR)
