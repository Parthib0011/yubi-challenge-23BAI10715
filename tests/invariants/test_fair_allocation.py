"""INV-08: Fair pro-rata block allocation without systematic price bias."""

from __future__ import annotations

from decimal import Decimal

import numpy as np

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, GateState
from pms.domain.enums import OrderSide, Regime, RiskClass
from pms.domain.models import ApprovedOrder, ClientProfile, MarketSnapshot, Order, PortfolioSnapshot
from pms.market.universe import build_instrument_universe
from pms.portfolio.allocation import allocate_block_orders


def test_fair_block_allocation_exact_sum_and_equal_price() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)
    prices = {u.instrument_id: Decimal("1000.00") for u in universe}
    market = MarketSnapshot(
        day=1,
        prices=prices,
        prev_prices=prices,
        adv_shares={u.instrument_id: u.adv_shares for u in universe},
        bid_ask_bps={u.instrument_id: u.bid_ask_bps for u in universe},
        credit_ratings={u.instrument_id: u.credit_rating for u in universe},
        stale_days={u.instrument_id: 0 for u in universe},
        regime=Regime.CALM,
        vol_sigma={u.instrument_id: 0.01 for u in universe},
    )

    tokens: list[ApprovedOrder] = []
    for idx, shares in enumerate((30, 50, 20), start=1):
        cid = f"C{idx:03d}"
        client = ClientProfile(
            client_id=cid,
            risk_class=RiskClass.AGGRESSIVE,
            initial_capital=Decimal("1000000.00"),
            horizon_years=5.0,
            liquidity_need_pct=0.05,
            kyc_valid_until_day=500,
            benchmark_mix=default_benchmark_mix(RiskClass.AGGRESSIVE),
        )
        port = PortfolioSnapshot(
            client_id=cid,
            day=1,
            cash=Decimal("1000000.00"),
            positions={},
            initial_nav=Decimal("1000000.00"),
        )
        order = Order(
            order_id=f"O-{cid}",
            client_id=cid,
            instrument_id="LC_EQ_02",
            side=OrderSide.BUY,
            shares=shares,
            day=1,
        )
        dec = gate.evaluate(order, GateState(portfolio=port, client=client, market=market))
        assert dec.approved_order is not None
        tokens.append(dec.approved_order)

    # Partial fill of 77 out of 100 requested shares
    res = allocate_block_orders(
        approved_orders=tuple(tokens),
        fill_price=Decimal("1001.25"),
        total_block_fee=Decimal("38.55"),
        day=1,
        total_available_shares=77,
    )
    assert res.total_filled_shares == 77
    assert res.total_fee == Decimal("38.55")
    assert all(f.fill_price == Decimal("1001.25") for f in res.fills)
    # Largest remainder pro-rata: 23.1 -> 23, 38.5 -> 39, 15.4 -> 15 (sum = 77)
    shares_by_client = {f.client_id: f.shares for f in res.fills}
    assert shares_by_client == {"C001": 23, "C002": 39, "C003": 15}
    assert np.isclose(sum(shares_by_client.values()), 77)
