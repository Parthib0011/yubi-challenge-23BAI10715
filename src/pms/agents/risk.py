"""RiskAgent: computes ex-ante portfolio volatility and 95% VaR; proposes de-risking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pms.agents.base import AgentContext
from pms.domain.enums import AssetClass, OrderIntent, OrderSide, OrderType
from pms.domain.models import Order, Proposal
from pms.domain.money import ZERO


@dataclass(frozen=True)
class RiskMetricsSnapshot:
    """Ex-ante portfolio risk metrics for a single client."""

    ex_ante_vol: float
    parametric_var95: float
    historical_var95: float
    veto_buys: bool


class RiskAgent:
    """Computes ex-ante risk and proposes de-risking trims when close to vol ceiling."""

    name = "RiskAgent"

    def evaluate_risk(self, ctx: AgentContext) -> RiskMetricsSnapshot:
        """Compute ex-ante annualized vol and 1-day 95% parametric/historical VaR."""
        n = len(ctx.instruments)
        w = np.zeros(n, dtype=np.float64)
        nav = float(ctx.portfolio.cash)
        vals = np.zeros(n, dtype=np.float64)
        for i, inst in enumerate(ctx.instruments):
            pos = ctx.portfolio.positions.get(inst.instrument_id)
            if pos and pos.shares > 0:
                p = max(0.0, float(ctx.market.prices.get(inst.instrument_id, ZERO)))
                vals[i] = float(pos.shares) * p
                nav += vals[i]
        if nav > 1e-9:
            w = vals / nav

        ann_vol = float(np.sqrt(max(0.0, float(w @ ctx.cov_annual @ w))))
        daily_vol = ann_vol / np.sqrt(252.0)
        param_var95 = 1.64485 * daily_vol

        if ctx.returns_window.shape[0] >= 10 and np.any(w > 0):
            port_hist = ctx.returns_window @ w
            hist_var95 = max(0.0, float(-np.percentile(port_hist, 5)))
        else:
            hist_var95 = param_var95

        policy = ctx.rules.risk_policies[ctx.client.risk_class]
        veto_buys = ann_vol > policy.max_ex_ante_vol * ctx.rules.internal_buffer * 0.98
        return RiskMetricsSnapshot(
            ex_ante_vol=ann_vol,
            parametric_var95=param_var95,
            historical_var95=hist_var95,
            veto_buys=veto_buys,
        )

    def propose(self, ctx: AgentContext) -> Proposal:
        """Propose de-risking trims if ex-ante vol exceeds internal risk comfort threshold."""
        metrics = self.evaluate_risk(ctx)
        if not metrics.veto_buys:
            return Proposal(
                client_id=ctx.client.client_id,
                day=ctx.day,
                orders=(),
                agent_name=self.name,
                rationale=(
                    f"Risk OK: vol={metrics.ex_ante_vol:.3f}, "
                    f"VaR95={metrics.historical_var95:.4f}"
                ),
            )

        orders: list[Order] = []
        seq = 1
        for inst in ctx.instruments:
            if inst.asset_class not in (
                AssetClass.LARGE_CAP_EQUITY,
                AssetClass.MID_SMALL_CAP_EQUITY,
                AssetClass.INTL_EQUITY,
                AssetClass.CRYPTO_ETP,
                AssetClass.LEVERAGED_ETF,
            ):
                continue
            pos = ctx.portfolio.positions.get(inst.instrument_id)
            if pos and pos.shares >= 2:
                sell_q = max(1, pos.shares // 5)
                orders.append(
                    Order(
                        order_id=f"RISK-{ctx.client.client_id}-D{ctx.day}-{seq:03d}",
                        client_id=ctx.client.client_id,
                        instrument_id=inst.instrument_id,
                        side=OrderSide.SELL,
                        shares=sell_q,
                        order_type=OrderType.MARKET,
                        intent=OrderIntent.CURE,
                        day=ctx.day,
                        rationale=f"RiskAgent de-risking trim (vol={metrics.ex_ante_vol:.3f})",
                    )
                )
                seq += 1

        return Proposal(
            client_id=ctx.client.client_id,
            day=ctx.day,
            orders=tuple(orders),
            agent_name=self.name,
            rationale=f"Risk trim proposed (vol={metrics.ex_ante_vol:.3f})",
        )
