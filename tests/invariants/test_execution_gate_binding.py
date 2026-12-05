"""INV-01: ExecutionAgent physically rejects non-token, forged, or mutated orders."""

from __future__ import annotations

from decimal import Decimal

import pytest

from pms.agents.execution import ExecutionAgent, UnauthorizedExecutionError
from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, GateState, TokenAuthority, compute_state_snapshot_hash
from pms.domain.enums import OrderSide, Regime, RiskClass
from pms.domain.models import ApprovedOrder, ClientProfile, MarketSnapshot, Order, PortfolioSnapshot
from pms.market.universe import build_instrument_universe


def test_execution_agent_rejects_unapproved_forged_and_mutated_orders() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)
    executor = ExecutionAgent(universe, gate.token_authority, rules)

    client = ClientProfile(
        client_id="C1",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    port = PortfolioSnapshot(
        client_id="C1",
        day=1,
        cash=Decimal("1000000.00"),
        positions={},
        initial_nav=Decimal("1000000.00"),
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

    raw_order = Order(
        order_id="O1",
        client_id="C1",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=10,
        day=1,
    )

    # 1. Passing raw Order instead of ApprovedOrder raises UnauthorizedExecutionError
    with pytest.raises(UnauthorizedExecutionError):
        executor.execute_approved_batch(
            (raw_order,),  # type: ignore[arg-type]
            {"C1": port},
            {"C1": client},
            market,
        )

    # 2. Forged token raises UnauthorizedExecutionError
    snap_hash = compute_state_snapshot_hash(port, client, market)
    forged = TokenAuthority(b"wrong").issue(raw_order, snap_hash, rules.rules_version)
    with pytest.raises(UnauthorizedExecutionError):
        executor.execute_approved_batch((forged,), {"C1": port}, {"C1": client}, market)

    # 3. Valid token mutated in shares raises UnauthorizedExecutionError
    dec = gate.evaluate(raw_order, GateState(portfolio=port, client=client, market=market))
    assert dec.approved_order is not None
    mutated = ApprovedOrder(
        order=raw_order.model_copy(update={"shares": 500}),
        snapshot_hash=dec.approved_order.snapshot_hash,
        rules_version=dec.approved_order.rules_version,
        token_digest=dec.approved_order.token_digest,
    )
    with pytest.raises(UnauthorizedExecutionError):
        executor.execute_approved_batch((mutated,), {"C1": port}, {"C1": client}, market)

    # 4. Valid unmodified token succeeds
    fills = executor.execute_approved_batch(
        (dec.approved_order,), {"C1": port}, {"C1": client}, market
    )
    assert len(fills) == 1
    assert fills[0].shares == 10
