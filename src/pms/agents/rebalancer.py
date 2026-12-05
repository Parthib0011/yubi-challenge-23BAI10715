"""RebalancerAgent: converts target weights into drift-banded & cost-aware orders."""

from __future__ import annotations

import math

from pms.agents.base import AgentContext
from pms.clients.lifecycle import scheduled_flow_on_day
from pms.domain.enums import AssetClass, OrderIntent, OrderSide, OrderType
from pms.domain.models import Order, Proposal
from pms.domain.money import ZERO


class RebalancerAgent:
    """Translates target weights and cash flows into discrete integer-share orders."""

    name = "RebalancerAgent"

    def propose_from_weights(
        self,
        ctx: AgentContext,
        target_weights: dict[str, float],
        intent: OrderIntent = OrderIntent.REBALANCE,
        allow_buys: bool = True,
    ) -> Proposal:
        """Generate SELLs (including cash-raising FLOW sells) and BUYs with drift no-trade zone."""
        nav = float(ctx.portfolio.cash)
        inst_by_id = {inst.instrument_id: inst for inst in ctx.instruments}
        vals: dict[str, float] = {}
        for inst_id, pos in ctx.portfolio.positions.items():
            if pos.shares > 0:
                p = max(0.0, float(ctx.market.prices.get(inst_id, ZERO)))
                v = float(pos.shares) * p
                vals[inst_id] = v
                nav += v

        if nav <= 1.0:
            return Proposal(
                client_id=ctx.client.client_id,
                day=ctx.day,
                target_weights=target_weights,
                orders=(),
                agent_name=self.name,
                rationale="Insufficient NAV to rebalance",
            )

        sells: list[Order] = []
        buys: list[Order] = []
        seq = 1
        min_notional = float(ctx.rules.min_trade_notional_inr)

        # 1. Check if today's or upcoming withdrawal needs immediate cash raise (FLOW sells)
        today_flow = scheduled_flow_on_day(ctx.client, ctx.day)
        needed_cash = max(0.0, float(-today_flow) + float(ctx.portfolio.upcoming_30d_withdrawals))
        cash_shortfall = max(0.0, needed_cash - float(ctx.portfolio.cash))
        planned_sell_proceeds = 0.0

        if cash_shortfall > 1.0:
            # Raise cash from largest liquid/equity positions first
            held_sorted = sorted(
                (
                    (inst_id, vals.get(inst_id, 0.0), pos.shares)
                    for inst_id, pos in ctx.portfolio.positions.items()
                    if pos.shares > 0
                ),
                key=lambda x: -x[1],
            )
            for inst_id, val, held_sh in held_sorted:
                if cash_shortfall <= 1.0:
                    break
                p = float(ctx.market.prices.get(inst_id, ZERO))
                if p <= 0.0 or val <= 0.0:
                    continue
                sh_needed = min(held_sh, math.ceil(cash_shortfall / (p * 0.99)))
                if sh_needed > 0:
                    sells.append(
                        Order(
                            order_id=f"FLOW-{ctx.client.client_id}-D{ctx.day}-{seq:03d}",
                            client_id=ctx.client.client_id,
                            instrument_id=inst_id,
                            side=OrderSide.SELL,
                            shares=sh_needed,
                            order_type=OrderType.MARKET,
                            intent=OrderIntent.FLOW,
                            day=ctx.day,
                            rationale="Cash raise for scheduled client withdrawal",
                        )
                    )
                    seq += 1
                    raised = float(sh_needed) * p * 0.99
                    cash_shortfall -= raised
                    planned_sell_proceeds += raised

        # Track shares already queued for FLOW sells so rebalance doesn't double-sell
        flow_sold: dict[str, int] = {}
        for o in sells:
            flow_sold[o.instrument_id] = flow_sold.get(o.instrument_id, 0) + o.shares

        # 2. Target-weight drift rebalancing
        for inst in ctx.instruments:
            inst_id = inst.instrument_id
            p = float(ctx.market.prices.get(inst_id, ZERO))
            if p <= 0.0:
                continue
            cur_pos = ctx.portfolio.positions.get(inst_id)
            cur_sh = (cur_pos.shares if cur_pos else 0) - flow_sold.get(inst_id, 0)
            cur_w = (float(max(0, cur_sh)) * p) / nav
            tgt_w = target_weights.get(inst_id, 0.0)
            diff_w = tgt_w - cur_w

            # Cost-aware drift band: skip minor trades unless full exit to 0
            if abs(diff_w) < ctx.drift_band and not (tgt_w == 0.0 and cur_sh > 0):
                continue

            diff_notional = diff_w * nav
            if diff_notional < -min_notional and cur_sh > 0:
                sell_sh = min(cur_sh, int(abs(diff_notional) // p))
                if sell_sh > 0:
                    sells.append(
                        Order(
                            order_id=f"REB-{ctx.client.client_id}-D{ctx.day}-{seq:03d}",
                            client_id=ctx.client.client_id,
                            instrument_id=inst_id,
                            side=OrderSide.SELL,
                            shares=sell_sh,
                            order_type=OrderType.MARKET,
                            intent=intent,
                            day=ctx.day,
                            rationale=f"Rebalance trim {cur_w:.2%} -> {tgt_w:.2%}",
                        )
                    )
                    seq += 1
            elif allow_buys and diff_notional >= min_notional:
                # Keep small operational cash buffer (<5%) uninvested for fees/flows
                if (
                    inst.asset_class == AssetClass.LIQUID_FUND_CASH
                    and cur_sh == 0
                    and tgt_w <= 0.05
                ):
                    continue
                buy_sh = int(diff_notional // (p * 1.002))
                if buy_sh > 0 and float(buy_sh) * p >= min_notional:
                    inst_meta = inst_by_id[inst_id]
                    adv = ctx.market.adv_shares.get(inst_id, inst_meta.adv_shares)
                    buy_sh = min(buy_sh, max(1, int(adv * ctx.rules.max_adv_participation)))
                    buys.append(
                        Order(
                            order_id=f"REB-{ctx.client.client_id}-D{ctx.day}-{seq:03d}",
                            client_id=ctx.client.client_id,
                            instrument_id=inst_id,
                            side=OrderSide.BUY,
                            shares=buy_sh,
                            order_type=OrderType.MARKET,
                            intent=intent,
                            day=ctx.day,
                            rationale=f"Rebalance buy {cur_w:.2%} -> {tgt_w:.2%}",
                        )
                    )
                    seq += 1

        return Proposal(
            client_id=ctx.client.client_id,
            day=ctx.day,
            target_weights=target_weights,
            orders=tuple([*sells, *buys]),
            agent_name=self.name,
            rationale=f"Proposed {len(sells)} sells and {len(buys)} buys",
        )

    def propose(self, ctx: AgentContext) -> Proposal:
        """Default protocol method (no-op unless called with target weights)."""
        return self.propose_from_weights(ctx, {})
