"""INV-01: No approval/fill can use forged, mutated, or wrong-snapshot tokens."""

from __future__ import annotations

from decimal import Decimal

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, GateState, TokenAuthority, compute_state_snapshot_hash
from pms.domain.enums import GateDecisionKind, OrderSide, Regime, RiskClass
from pms.domain.models import (
    ApprovedOrder,
    ClientProfile,
    MarketSnapshot,
    Order,
    PortfolioSnapshot,
)
from pms.market.universe import build_instrument_universe


def test_token_authority_rejects_forged_mutated_and_stale_tokens() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    gate = ComplianceGate(universe, rules)

    client = ClientProfile(
        client_id="C1",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    portfolio = PortfolioSnapshot(
        client_id="C1",
        day=1,
        cash=Decimal("1000000.00"),
        positions={},
        initial_nav=Decimal("1000000.00"),
    )
    prices = {inst.instrument_id: Decimal("1000.00") for inst in universe}
    market = MarketSnapshot(
        day=1,
        prices=prices,
        prev_prices=prices,
        adv_shares={inst.instrument_id: inst.adv_shares for inst in universe},
        bid_ask_bps={inst.instrument_id: inst.bid_ask_bps for inst in universe},
        credit_ratings={inst.instrument_id: inst.credit_rating for inst in universe},
        stale_days={inst.instrument_id: 0 for inst in universe},
        regime=Regime.CALM,
        vol_sigma={inst.instrument_id: 0.01 for inst in universe},
    )

    order = Order(
        order_id="ORD-1",
        client_id="C1",
        instrument_id="LC_EQ_02",
        side=OrderSide.BUY,
        shares=20,
        day=1,
    )
    decision = gate.evaluate(order, GateState(portfolio=portfolio, client=client, market=market))
    assert decision.kind == GateDecisionKind.APPROVE
    assert decision.approved_order is not None
    token = decision.approved_order

    snap_hash = compute_state_snapshot_hash(portfolio, client, market)
    assert gate.token_authority.verify(token, snap_hash, rules.rules_version) is True

    # 1. Forged token from an unauthorized authority
    rogue_auth = TokenAuthority(secret=b"forged-secret")
    forged = rogue_auth.issue(order, snap_hash, rules.rules_version)
    assert gate.token_authority.verify(forged, snap_hash, rules.rules_version) is False

    # 2. Mutated shares inside an otherwise valid token
    mutated = ApprovedOrder(
        order=order.model_copy(update={"shares": 999}),
        snapshot_hash=token.snapshot_hash,
        rules_version=token.rules_version,
        token_digest=token.token_digest,
    )
    assert gate.token_authority.verify(mutated, snap_hash, rules.rules_version) is False

    # 3. Wrong snapshot hash (replay on changed state)
    changed_port = portfolio.model_copy(update={"cash": Decimal("500000.00")})
    changed_hash = compute_state_snapshot_hash(changed_port, client, market)
    assert gate.token_authority.verify(token, changed_hash, rules.rules_version) is False
