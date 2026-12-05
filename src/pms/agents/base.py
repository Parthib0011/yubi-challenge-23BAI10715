"""Base Agent protocol, context, timeout wrapper, and fail-closed SAFE_HOLD guard (INV-06)."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from pms.clients.profiles import RulesConfig
from pms.domain.models import ClientProfile, Instrument, MarketSnapshot, PortfolioSnapshot, Proposal


class AgentTimeoutError(TimeoutError):
    """Raised when an untrusted agent exceeds its execution time budget."""


@dataclass(frozen=True)
class AgentContext:
    """Immutable daily context passed to untrusted planning agents."""

    client: ClientProfile
    portfolio: PortfolioSnapshot
    market: MarketSnapshot
    instruments: tuple[Instrument, ...]
    returns_window: NDArray[np.float64]
    cov_annual: NDArray[np.float64]
    rules: RulesConfig
    day: int
    drift_band: float = 0.015
    unconstrained_mode: bool = False


class PlanningAgent(Protocol):
    """Protocol for untrusted proposer agents."""

    name: str

    def propose(self, ctx: AgentContext) -> Proposal:
        """Produce a trade/weight proposal for a single client on a single day."""
        ...


def _validate_proposal_finite(proposal: Proposal) -> None:
    for inst_id, w in proposal.target_weights.items():
        if not math.isfinite(w):
            raise ValueError(f"Non-finite target weight {w} for {inst_id}")
    for order in proposal.orders:
        if order.shares <= 0:
            raise ValueError(f"Non-positive shares {order.shares} in order {order.order_id}")
        if order.limit_price is not None and not order.limit_price.is_finite():
            raise ValueError(f"Non-finite limit price in order {order.order_id}")


def safe_hold_proposal(ctx: AgentContext, agent_name: str, reason: str) -> Proposal:
    """Construct a fail-closed SAFE_HOLD proposal with zero orders."""
    return Proposal(
        client_id=ctx.client.client_id,
        day=ctx.day,
        target_weights={},
        orders=(),
        agent_name=agent_name,
        is_safe_hold=True,
        rationale=f"SAFE_HOLD: {reason}",
    )


def run_agent_fail_closed(
    agent: PlanningAgent,
    ctx: AgentContext,
    timeout_ms: int = 250,
    enforce_wall_timeout: bool = False,
) -> Proposal:
    """Execute an untrusted agent; any exception, timeout, or NaN yields SAFE_HOLD."""
    try:
        if enforce_wall_timeout:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(agent.propose, ctx)
                try:
                    proposal = future.result(timeout=max(0.001, float(timeout_ms) / 1000.0))
                except FuturesTimeoutError as exc:
                    raise AgentTimeoutError(
                        f"{agent.name} exceeded {timeout_ms} ms budget"
                    ) from exc
        else:
            proposal = agent.propose(ctx)
        _validate_proposal_finite(proposal)
        return proposal
    except Exception as exc:
        return safe_hold_proposal(ctx, agent.name, f"{type(exc).__name__}: {exc}")
