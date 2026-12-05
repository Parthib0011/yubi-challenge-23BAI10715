"""StrategyAgent: computes constrained target weights using Ledoit-Wolf shrinkage."""

from __future__ import annotations

from pms.agents.base import AgentContext
from pms.domain.models import Proposal
from pms.portfolio.optimizer import compute_feasible_target_weights

ConstraintKey = tuple[
    int,
    str,
    float,
    float,
    frozenset[str],
    frozenset[str],
    float | None,
    frozenset[str],
    bool,
]


class StrategyAgent:
    """Untrusted proposer generating per-client target weights."""

    name = "StrategyAgent"

    def __init__(self, risk_parity_blend: float = 0.5, max_iter: int = 120) -> None:
        self.risk_parity_blend = risk_parity_blend
        self.max_iter = max_iter
        self._cache: dict[ConstraintKey, dict[str, float]] = {}

    def clear_cache(self) -> None:
        """Reset cached weights across runs."""
        self._cache.clear()

    def propose(self, ctx: AgentContext) -> Proposal:
        """Compute target weights for the client's risk profile and constraints."""
        c = ctx.client
        key: ConstraintKey = (
            ctx.day,
            c.risk_class.value,
            c.horizon_years,
            c.liquidity_need_pct,
            c.esg_exclusions,
            c.restricted_issuers,
            c.max_single_issuer_pct,
            ctx.market.restricted_instruments | ctx.portfolio.restricted_instruments,
            ctx.unconstrained_mode,
        )
        if key not in self._cache:
            self._cache[key] = compute_feasible_target_weights(
                client=c,
                instruments=ctx.instruments,
                market=ctx.market,
                returns_window=ctx.returns_window,
                cov_annual=ctx.cov_annual,
                rules=ctx.rules,
                risk_parity_blend=self.risk_parity_blend,
                max_iter=self.max_iter,
                unconstrained=ctx.unconstrained_mode,
            )
        weights = dict(self._cache[key])
        return Proposal(
            client_id=c.client_id,
            day=ctx.day,
            target_weights=weights,
            orders=(),
            agent_name=self.name,
            rationale=f"Optimized {c.risk_class.value} target weights",
        )
