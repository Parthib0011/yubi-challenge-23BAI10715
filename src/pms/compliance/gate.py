"""Deterministic, LLM-free, fail-closed Compliance Gate (single execution path).

Invariants:
- Pure function of (order, GateState): no I/O, no randomness, no network, no LLM.
- Evaluates the POST-TRADE portfolio across all 16 rules (R01-R16).
- Enforces internal buffered limits (90% of hard limits) to prevent market drift breaches.
- Issues unforgeable ApprovedOrder tokens required by ExecutionAgent (INV-01).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pms.clients.profiles import RulesConfig
from pms.compliance.approval import TokenAuthority, compute_state_snapshot_hash
from pms.compliance.context import build_evaluation_context, precompute_portfolio_base
from pms.compliance.repair import evaluate_all_rules, repair_order
from pms.domain.enums import GateDecisionKind
from pms.domain.models import (
    ClientProfile,
    Decision,
    Instrument,
    MarketSnapshot,
    Order,
    PortfolioSnapshot,
)


@dataclass(frozen=True)
class GateState:
    """Immutable state snapshot passed to ComplianceGate.evaluate."""

    portfolio: PortfolioSnapshot
    client: ClientProfile
    market: MarketSnapshot
    cov_matrix: NDArray[np.float64] | None = None
    seen_order_ids: frozenset[str] = frozenset()
    daily_turnover_used: float = 0.0


class ComplianceGate:
    """Single deterministic compliance entrypoint for all proposed orders."""

    def __init__(
        self,
        instruments: tuple[Instrument, ...],
        rules: RulesConfig,
        token_authority: TokenAuthority | None = None,
    ) -> None:
        self.instruments = instruments
        self.rules = rules
        self._authority = token_authority or TokenAuthority()
        self._inst_list = list(instruments)
        self._instruments_by_id = {inst.instrument_id: inst for inst in instruments}
        self._inst_to_idx = {inst.instrument_id: idx for idx, inst in enumerate(instruments)}
        self._cached_prices_day: int = -1
        self._cached_prices_arr: NDArray[np.float64] | None = None

    def _get_prices_arr(self, market: MarketSnapshot) -> NDArray[np.float64]:
        if self._cached_prices_day != market.day or self._cached_prices_arr is None:
            self._cached_prices_arr = np.array(
                [
                    max(0.0, float(market.prices.get(item.instrument_id, 0)))
                    for item in self._inst_list
                ],
                dtype=np.float64,
            )
            self._cached_prices_day = market.day
        return self._cached_prices_arr

    @property
    def token_authority(self) -> TokenAuthority:
        """Return the TokenAuthority shared with ExecutionAgent."""
        return self._authority

    def evaluate(self, order: Order, state: GateState) -> Decision:
        """Evaluate a proposed order against R01-R16 on the post-trade portfolio."""
        if order.instrument_id not in self._instruments_by_id:
            return Decision(
                kind=GateDecisionKind.REJECT,
                original_order=order,
                rule_ids=("R01",),
                reasons=(f"Unknown instrument {order.instrument_id}",),
            )

        prices_arr = self._get_prices_arr(state.market)
        base = precompute_portfolio_base(
            portfolio=state.portfolio,
            market=state.market,
            inst_list=self._inst_list,
            inst_to_idx=self._inst_to_idx,
            cov_matrix=state.cov_matrix,
            prices_arr=prices_arr,
        )
        ctx = build_evaluation_context(
            order=order,
            portfolio=state.portfolio,
            client=state.client,
            market=state.market,
            rules=self.rules,
            instruments_by_id=self._instruments_by_id,
            inst_list=self._inst_list,
            inst_to_idx=self._inst_to_idx,
            cov_matrix=state.cov_matrix,
            seen_order_ids=state.seen_order_ids,
            daily_turnover_used=state.daily_turnover_used,
            base=base,
        )

        violations = evaluate_all_rules(ctx)
        snap_hash = compute_state_snapshot_hash(state.portfolio, state.client, state.market)

        if not violations:
            token = self._authority.issue(
                order=order,
                snapshot_hash=snap_hash,
                rules_version=self.rules.rules_version,
            )
            return Decision(
                kind=GateDecisionKind.APPROVE,
                original_order=order,
                approved_order=token,
            )

        rule_ids = tuple(v.rule_id for v in violations)
        reasons = tuple(v.reason for v in violations)

        if any(not v.repairable for v in violations):
            return Decision(
                kind=GateDecisionKind.REJECT,
                original_order=order,
                rule_ids=rule_ids,
                reasons=reasons,
            )

        repaired = repair_order(
            order=order,
            portfolio=state.portfolio,
            client=state.client,
            market=state.market,
            rules=self.rules,
            instruments_by_id=self._instruments_by_id,
            inst_list=self._inst_list,
            inst_to_idx=self._inst_to_idx,
            cov_matrix=state.cov_matrix,
            seen_order_ids=state.seen_order_ids,
            daily_turnover_used=state.daily_turnover_used,
            base=base,
        )
        if repaired is None:
            return Decision(
                kind=GateDecisionKind.REJECT,
                original_order=order,
                rule_ids=rule_ids,
                reasons=reasons,
            )

        # Re-verify repaired order through every rule before issuing ApprovedOrder
        repaired_ctx = build_evaluation_context(
            order=repaired,
            portfolio=state.portfolio,
            client=state.client,
            market=state.market,
            rules=self.rules,
            instruments_by_id=self._instruments_by_id,
            inst_list=self._inst_list,
            inst_to_idx=self._inst_to_idx,
            cov_matrix=state.cov_matrix,
            seen_order_ids=state.seen_order_ids,
            daily_turnover_used=state.daily_turnover_used,
            base=base,
        )
        repaired_violations = evaluate_all_rules(repaired_ctx)
        if repaired_violations:
            return Decision(
                kind=GateDecisionKind.REJECT,
                original_order=order,
                rule_ids=tuple(v.rule_id for v in repaired_violations),
                reasons=tuple(v.reason for v in repaired_violations),
            )

        token = self._authority.issue(
            order=repaired,
            snapshot_hash=snap_hash,
            rules_version=self.rules.rules_version,
            repaired_from_order_id=order.order_id,
        )
        return Decision(
            kind=GateDecisionKind.REPAIR,
            original_order=order,
            approved_order=token,
            rule_ids=rule_ids,
            reasons=reasons,
        )
