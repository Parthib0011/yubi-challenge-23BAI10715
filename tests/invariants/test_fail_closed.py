"""INV-06: Fail-closed behavior on agent exceptions, timeouts, and NaN outputs."""

from __future__ import annotations

import time
from decimal import Decimal

import numpy as np

from pms.agents.base import AgentContext, run_agent_fail_closed
from pms.clients.profiles import default_benchmark_mix, load_rules_config
from pms.domain.enums import Regime, RiskClass
from pms.domain.models import ClientProfile, MarketSnapshot, PortfolioSnapshot, Proposal
from pms.market.universe import build_instrument_universe


def _dummy_ctx() -> AgentContext:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    client = ClientProfile(
        client_id="C_FC",
        risk_class=RiskClass.BALANCED,
        initial_capital=Decimal("1000000.00"),
        horizon_years=5.0,
        liquidity_need_pct=0.10,
        kyc_valid_until_day=500,
        benchmark_mix=default_benchmark_mix(RiskClass.BALANCED),
    )
    portfolio = PortfolioSnapshot(
        client_id="C_FC",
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
    return AgentContext(
        client=client,
        portfolio=portfolio,
        market=market,
        instruments=universe,
        returns_window=np.zeros((20, 40), dtype=np.float64),
        cov_annual=np.eye(40, dtype=np.float64) * 0.02,
        rules=rules,
        day=1,
    )


class _CrashingAgent:
    name = "CrashingAgent"

    def propose(self, ctx: AgentContext) -> Proposal:
        raise RuntimeError("boom")


class _NaNAgent:
    name = "NaNAgent"

    def propose(self, ctx: AgentContext) -> Proposal:
        return Proposal(
            client_id=ctx.client.client_id,
            day=ctx.day,
            target_weights={"LC_EQ_01": float("nan")},
            agent_name=self.name,
        )


class _SlowAgent:
    name = "SlowAgent"

    def propose(self, ctx: AgentContext) -> Proposal:
        time.sleep(0.15)
        return Proposal(client_id=ctx.client.client_id, day=ctx.day, agent_name=self.name)


def test_fail_closed_exception_nan_and_timeout() -> None:
    ctx = _dummy_ctx()

    p_err = run_agent_fail_closed(_CrashingAgent(), ctx)
    assert p_err.is_safe_hold is True
    assert p_err.orders == ()

    p_nan = run_agent_fail_closed(_NaNAgent(), ctx)
    assert p_nan.is_safe_hold is True
    assert p_nan.orders == ()

    p_to = run_agent_fail_closed(_SlowAgent(), ctx, timeout_ms=20, enforce_wall_timeout=True)
    assert p_to.is_safe_hold is True
    assert p_to.orders == ()
