"""INV-12: Compliance Gate latency p99 benchmark test."""

from __future__ import annotations

import time
from decimal import Decimal

import numpy as np
import pytest

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, GateState
from pms.domain.enums import OrderSide, Regime, RiskClass
from pms.domain.models import ClientProfile, MarketSnapshot, Order, PortfolioSnapshot
from pms.market.universe import build_instrument_universe


@pytest.mark.perf
def test_gate_latency_p99_under_threshold() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)

    client = ClientProfile(
        client_id="C_PERF",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("5000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    portfolio = PortfolioSnapshot(
        client_id="C_PERF",
        day=1,
        cash=Decimal("5000000.00"),
        positions={},
        initial_nav=Decimal("5000000.00"),
    )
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
    cov = np.eye(40, dtype=np.float64) * 0.02
    state = GateState(portfolio=portfolio, client=client, market=market, cov_matrix=cov)

    orders = [
        Order(
            order_id=f"P-{i}",
            client_id="C_PERF",
            instrument_id=universe[i % 40].instrument_id,
            side=OrderSide.BUY,
            shares=20,
            day=1,
        )
        for i in range(400)
    ]

    # Warmup
    for o in orders[:20]:
        gate.evaluate(o, state)

    latencies_ms: list[float] = []
    for o in orders:
        t0 = time.perf_counter_ns()
        gate.evaluate(o, state)
        t1 = time.perf_counter_ns()
        latencies_ms.append((t1 - t0) / 1_000_000.0)

    p99 = float(np.percentile(latencies_ms, 99))
    # Generous CI ceiling (5 ms); bench target is < 1 ms
    assert p99 < 5.0, f"Gate p99 latency too slow: {p99:.3f} ms"
