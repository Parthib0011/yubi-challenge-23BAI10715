"""SuitabilityAgent: validates KYC freshness and mandate alignment."""

from __future__ import annotations

from dataclasses import dataclass

from pms.agents.base import AgentContext
from pms.clients.lifecycle import is_kyc_valid
from pms.domain.models import Proposal


@dataclass(frozen=True)
class SuitabilityStatus:
    """Advisory suitability assessment for a client on a trading day."""

    client_id: str
    day: int
    kyc_valid: bool
    risk_reducing_only: bool
    note: str


class SuitabilityAgent:
    """Checks client KYC freshness and profile constraints (advisory)."""

    name = "SuitabilityAgent"

    def assess(self, ctx: AgentContext) -> SuitabilityStatus:
        """Assess whether client is eligible for full rebalancing or risk-reducing only."""
        valid = is_kyc_valid(ctx.client, ctx.day)
        if not valid:
            return SuitabilityStatus(
                client_id=ctx.client.client_id,
                day=ctx.day,
                kyc_valid=False,
                risk_reducing_only=True,
                note=f"KYC expired on day {ctx.client.kyc_valid_until_day}; risk-reducing only",
            )
        return SuitabilityStatus(
            client_id=ctx.client.client_id,
            day=ctx.day,
            kyc_valid=True,
            risk_reducing_only=False,
            note="Suitability current",
        )

    def propose(self, ctx: AgentContext) -> Proposal:
        """Produce an advisory Proposal carrying suitability status."""
        status = self.assess(ctx)
        return Proposal(
            client_id=ctx.client.client_id,
            day=ctx.day,
            target_weights={},
            orders=(),
            agent_name=self.name,
            rationale=status.note,
        )
