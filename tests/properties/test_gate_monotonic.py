"""INV-10: Metamorphic monotonicity of the Compliance Gate.

Tightening any limit never increases the set of approved orders;
loosening never decreases it.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.compliance import ComplianceGate, GateState
from pms.domain.enums import GateDecisionKind, OrderSide, Regime, RiskClass
from pms.domain.models import ClientProfile, MarketSnapshot, Order, PortfolioSnapshot
from pms.market.universe import build_instrument_universe

_UNIVERSE = build_instrument_universe(40)
_RULES = load_rules_config()


@settings(max_examples=150, derandomize=True)
@given(
    cap_tight=st.floats(min_value=0.04, max_value=0.10),
    cap_delta=st.floats(min_value=0.01, max_value=0.08),
    shares=st.integers(min_value=5, max_value=200),
    inst_idx=st.integers(min_value=0, max_value=39),
)
def test_gate_monotonic_under_issuer_cap_tightening(
    cap_tight: float,
    cap_delta: float,
    shares: int,
    inst_idx: int,
) -> None:
    cap_loose = min(1.0, cap_tight + cap_delta)
    inst = _UNIVERSE[inst_idx]

    base_client = ClientProfile(
        client_id="C_MONO",
        risk_class=RiskClass.AGGRESSIVE,
        initial_capital=Decimal("1000000.00"),
        horizon_years=10.0,
        liquidity_need_pct=0.05,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.AGGRESSIVE),
    )
    tight_client = base_client.model_copy(update={"max_single_issuer_pct": cap_tight})
    loose_client = base_client.model_copy(update={"max_single_issuer_pct": cap_loose})

    portfolio = PortfolioSnapshot(
        client_id="C_MONO",
        day=5,
        cash=Decimal("1000000.00"),
        positions={},
        initial_nav=Decimal("1000000.00"),
    )
    prices = {u.instrument_id: Decimal("1000.00") for u in _UNIVERSE}
    market = MarketSnapshot(
        day=5,
        prices=prices,
        prev_prices=prices,
        adv_shares={u.instrument_id: u.adv_shares for u in _UNIVERSE},
        bid_ask_bps={u.instrument_id: u.bid_ask_bps for u in _UNIVERSE},
        credit_ratings={u.instrument_id: u.credit_rating for u in _UNIVERSE},
        stale_days={u.instrument_id: 0 for u in _UNIVERSE},
        regime=Regime.CALM,
        vol_sigma={u.instrument_id: 0.008 for u in _UNIVERSE},
    )
    order = Order(
        order_id="O_MONO",
        client_id="C_MONO",
        instrument_id=inst.instrument_id,
        side=OrderSide.BUY,
        shares=shares,
        day=5,
    )

    gate = ComplianceGate(_UNIVERSE, _RULES)
    st_tight = GateState(portfolio=portfolio, client=tight_client, market=market)
    st_loose = GateState(portfolio=portfolio, client=loose_client, market=market)
    d_tight = gate.evaluate(order, st_tight)
    d_loose = gate.evaluate(order, st_loose)

    tight_shares = d_tight.approved_order.order.shares if d_tight.approved_order else 0
    loose_shares = d_loose.approved_order.order.shares if d_loose.approved_order else 0

    if d_tight.kind == GateDecisionKind.APPROVE:
        assert d_loose.kind == GateDecisionKind.APPROVE
    assert tight_shares <= loose_shares

    # Also test loosening ADV participation never decreases approved shares
    loose_rules = replace(_RULES, max_adv_participation=_RULES.max_adv_participation * 2.0)
    gate_loose_adv = ComplianceGate(_UNIVERSE, loose_rules)
    d_adv_loose = gate_loose_adv.evaluate(
        order, GateState(portfolio=portfolio, client=tight_client, market=market)
    )
    adv_loose_shares = d_adv_loose.approved_order.order.shares if d_adv_loose.approved_order else 0
    assert tight_shares <= adv_loose_shares
