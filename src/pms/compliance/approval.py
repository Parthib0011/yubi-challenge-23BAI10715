"""Cryptographic ApprovedOrder token authority and verification (INV-01)."""

from __future__ import annotations

import hashlib
import hmac
import json
from decimal import Decimal
from typing import Any

from pms.domain.models import ApprovedOrder, ClientProfile, MarketSnapshot, Order, PortfolioSnapshot

DEFAULT_GATE_SECRET = b"pms-compliance-gate-hmac-v1-deterministic-authority"


def _canonical(obj: Any) -> str:
    def _default(x: Any) -> Any:
        if isinstance(x, Decimal):
            return str(x)
        if isinstance(x, set | frozenset):
            return sorted(x)
        raise TypeError(f"Not JSON serializable: {type(x).__name__}")

    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_default)


def compute_state_snapshot_hash(
    portfolio: PortfolioSnapshot,
    client: ClientProfile,
    market: MarketSnapshot,
) -> str:
    """Compute a deterministic SHA-256 hash of the state evaluated by the gate."""
    positions_norm = {
        k: {"shares": v.shares, "cost_basis": str(v.cost_basis)}
        for k, v in sorted(portfolio.positions.items())
    }
    payload = {
        "day": portfolio.day,
        "client_id": client.client_id,
        "risk_class": client.risk_class.value,
        "cash": str(portfolio.cash),
        "positions": positions_norm,
        "restricted_portfolio": sorted(portfolio.restricted_instruments),
        "restricted_market": sorted(market.restricted_instruments),
        "kyc_valid_until_day": client.kyc_valid_until_day,
        "prices": {k: str(v) for k, v in sorted(market.prices.items())},
    }
    return hashlib.sha256(_canonical(payload).encode()).hexdigest()


def compute_order_digest(
    order: Order,
    snapshot_hash: str,
    rules_version: str,
    secret: bytes = DEFAULT_GATE_SECRET,
) -> str:
    """Compute HMAC-SHA256 digest binding order, state snapshot hash, and rules version."""
    order_str = _canonical(order.model_dump(mode="json"))
    msg = f"{order_str}|{snapshot_hash}|{rules_version}".encode()
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


class TokenAuthority:
    """Issues and verifies unforgeable ApprovedOrder tokens."""

    def __init__(self, secret: bytes = DEFAULT_GATE_SECRET) -> None:
        self._secret = secret

    def issue(
        self,
        order: Order,
        snapshot_hash: str,
        rules_version: str,
        repaired_from_order_id: str | None = None,
    ) -> ApprovedOrder:
        """Issue an ApprovedOrder bound to the exact order and state snapshot."""
        digest = compute_order_digest(order, snapshot_hash, rules_version, self._secret)
        return ApprovedOrder(
            order=order,
            snapshot_hash=snapshot_hash,
            rules_version=rules_version,
            token_digest=digest,
            repaired_from_order_id=repaired_from_order_id,
        )

    def verify(
        self,
        token: ApprovedOrder,
        expected_snapshot_hash: str | None = None,
        expected_rules_version: str | None = None,
    ) -> bool:
        """Verify HMAC signature and optional state/version binding."""
        if expected_snapshot_hash is not None and token.snapshot_hash != expected_snapshot_hash:
            return False
        if expected_rules_version is not None and token.rules_version != expected_rules_version:
            return False
        expected = compute_order_digest(
            token.order, token.snapshot_hash, token.rules_version, self._secret
        )
        return hmac.compare_digest(token.token_digest, expected)
