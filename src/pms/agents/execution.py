"""ExecutionAgent: the ONLY executor of fills, strictly gated by ApprovedOrder tokens (INV-01)."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal

from pms.clients.profiles import RulesConfig
from pms.compliance.approval import TokenAuthority, compute_state_snapshot_hash
from pms.domain.enums import OrderSide
from pms.domain.models import (
    ApprovedOrder,
    ClientProfile,
    Fill,
    Instrument,
    MarketSnapshot,
    PortfolioSnapshot,
)
from pms.domain.money import ZERO
from pms.portfolio.allocation import allocate_block_orders
from pms.portfolio.costs import FeeSchedule, simulate_execution_price_and_fee


class UnauthorizedExecutionError(PermissionError):
    """Raised if ExecutionAgent receives any unverified, forged, mutated, or stale token."""


class ExecutionAgent:
    """Simulates block execution and pro-rata fill allocation strictly from ApprovedOrder tokens."""

    name = "ExecutionAgent"

    def __init__(
        self,
        instruments: tuple[Instrument, ...],
        token_authority: TokenAuthority,
        rules: RulesConfig,
        fee_schedule: FeeSchedule = FeeSchedule(),
    ) -> None:
        self._instruments_by_id = {inst.instrument_id: inst for inst in instruments}
        self._authority = token_authority
        self._rules = rules
        self._fee_schedule = fee_schedule
        self._fill_seq = 1

    def verify_token(
        self,
        token: object,
        portfolio: PortfolioSnapshot,
        client: ClientProfile,
        market: MarketSnapshot,
    ) -> ApprovedOrder:
        """Verify structural type and HMAC signature bound to exact current state (INV-01)."""
        if not isinstance(token, ApprovedOrder):
            raise UnauthorizedExecutionError(
                f"INV-01 violation: expected ApprovedOrder token, got {type(token).__name__}"
            )
        snap_hash = compute_state_snapshot_hash(portfolio, client, market)
        if not self._authority.verify(
            token,
            expected_snapshot_hash=snap_hash,
            expected_rules_version=self._rules.rules_version,
        ):
            raise UnauthorizedExecutionError(
                f"INV-01 violation: invalid/forged/stale token for order {token.order.order_id}"
            )
        return token

    def execute_approved_batch(
        self,
        tokens: tuple[ApprovedOrder, ...],
        portfolios: dict[str, PortfolioSnapshot],
        clients: dict[str, ClientProfile],
        market: MarketSnapshot,
    ) -> tuple[Fill, ...]:
        """Verify every ApprovedOrder, aggregate by (instrument, side), and allocate pro-rata."""
        if not tokens:
            return ()

        verified: list[ApprovedOrder] = []
        for tok in tokens:
            if not isinstance(tok, ApprovedOrder):
                raise UnauthorizedExecutionError(
                    f"INV-01 violation: raw {type(tok).__name__} passed to ExecutionAgent"
                )
            cid = tok.order.client_id
            verified.append(self.verify_token(tok, portfolios[cid], clients[cid], market))

        # Group into block orders by (instrument_id, side) for fair pro-rata pricing (R15 / INV-08)
        blocks: dict[tuple[str, OrderSide], list[ApprovedOrder]] = defaultdict(list)
        for tok in verified:
            blocks[(tok.order.instrument_id, tok.order.side)].append(tok)

        all_fills: list[Fill] = []
        sorted_blocks = sorted(blocks.items(), key=lambda x: (x[0][0], x[0][1].value))
        for (inst_id, side), block_tokens in sorted_blocks:
            inst = self._instruments_by_id[inst_id]
            ref_price = market.prices.get(inst_id, ZERO)
            if ref_price <= ZERO:
                continue

            total_shares = sum(t.order.shares for t in block_tokens)
            adv = market.adv_shares.get(inst_id, inst.adv_shares)
            spread_bps = market.bid_ask_bps.get(inst_id, inst.bid_ask_bps)

            # Slice if total block exceeds 20% of daily ADV across clients
            max_block_shares = max(1, int(adv * max(self._rules.max_adv_participation, 0.20)))
            exec_shares = min(total_shares, max_block_shares)

            fill_price, total_fee = simulate_execution_price_and_fee(
                ref_price=ref_price,
                side=side,
                shares=exec_shares,
                adv_shares=adv,
                bid_ask_bps=spread_bps,
                schedule=self._fee_schedule,
            )

            # Bound BUY/SELL block fill so pro-rata allocation cannot exceed cash/held limits
            if side == OrderSide.BUY:
                min_cash_ratio = 1.0
                for t in block_tokens:
                    cash_avail = float(portfolios[t.order.client_id].cash)
                    fee_est_per_sh = float(fill_price) * (
                        (self._fee_schedule.brokerage_bps + self._fee_schedule.statutory_bps)
                        / 10_000.0
                    )
                    denom = max(0.01, float(fill_price) + fee_est_per_sh + 0.01)
                    max_sh_c = int(cash_avail // denom)
                    if t.order.shares > 0:
                        min_cash_ratio = min(min_cash_ratio, max_sh_c / float(t.order.shares))
                max_affordable_total = int(total_shares * max(0.0, min_cash_ratio))
                exec_shares = min(exec_shares, max_affordable_total)
            else:
                min_sell_ratio = 1.0
                for t in block_tokens:
                    pos = portfolios[t.order.client_id].positions.get(inst_id)
                    held_c = pos.shares if pos is not None else 0
                    if t.order.shares > 0:
                        min_sell_ratio = min(min_sell_ratio, held_c / float(t.order.shares))
                exec_shares = min(exec_shares, int(total_shares * max(0.0, min_sell_ratio)))

            if exec_shares <= 0:
                continue
            if exec_shares != min(total_shares, max_block_shares):
                fill_price, total_fee = simulate_execution_price_and_fee(
                    ref_price=ref_price,
                    side=side,
                    shares=exec_shares,
                    adv_shares=adv,
                    bid_ask_bps=spread_bps,
                    schedule=self._fee_schedule,
                )

            alloc = allocate_block_orders(
                approved_orders=tuple(block_tokens),
                fill_price=fill_price,
                total_block_fee=Decimal(total_fee),
                day=market.day,
                fill_seq_start=self._fill_seq,
                total_available_shares=exec_shares,
            )
            self._fill_seq += len(alloc.fills)
            all_fills.extend(alloc.fills)

        return tuple(all_fills)
