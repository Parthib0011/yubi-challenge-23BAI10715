"""Runtime invariant assertions for the double-entry ledger (INV-02, INV-03, INV-09)."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from pms.domain.money import ZERO, round_cash

if TYPE_CHECKING:
    from pms.ledger.ledger import AccountState


class LedgerInvariantError(RuntimeError):
    """Raised when a ledger accounting or balance invariant is violated."""


def assert_account_invariants(
    account: AccountState,
    prices: dict[str, Decimal] | None = None,
) -> None:
    """Assert INV-02 (no overdraft/short) and INV-03 (exact trial balance / conservation)."""
    if account.cash < ZERO:
        raise LedgerInvariantError(
            f"INV-02 violation for {account.client_id}: negative cash {account.cash}"
        )

    total_cost_basis = ZERO
    for inst_id, pos in account.positions.items():
        if pos.shares < 0:
            raise LedgerInvariantError(
                f"INV-02 violation for {account.client_id}/{inst_id}: negative shares {pos.shares}"
            )
        if pos.cost_basis < ZERO:
            raise LedgerInvariantError(
                f"Cost basis negative for {account.client_id}/{inst_id}: {pos.cost_basis}"
            )
        total_cost_basis = round_cash(total_cost_basis + pos.cost_basis)

    # Trial balance identity:
    # cash + cost_basis == initial_capital + flows + realized_pnl - fees
    lhs = round_cash(account.cash + total_cost_basis)
    rhs = round_cash(
        account.initial_capital
        + account.cumulative_flows
        + account.realized_pnl
        - account.cumulative_fees
    )
    if lhs != rhs:
        raise LedgerInvariantError(
            f"INV-03 trial balance mismatch for {account.client_id}: lhs={lhs} != rhs={rhs}"
        )

    if prices is not None:
        nav = account.cash
        unrealized = ZERO
        for inst_id, pos in account.positions.items():
            if pos.shares == 0:
                continue
            if inst_id not in prices:
                raise LedgerInvariantError(f"Missing mark price for held instrument {inst_id}")
            mkt_val = round_cash(Decimal(pos.shares) * prices[inst_id])
            nav = round_cash(nav + mkt_val)
            unrealized = round_cash(unrealized + (mkt_val - pos.cost_basis))
        expected_nav = round_cash(
            account.initial_capital
            + account.cumulative_flows
            + account.realized_pnl
            + unrealized
            - account.cumulative_fees
        )
        if nav != expected_nav:
            raise LedgerInvariantError(
                f"INV-03 conservation mismatch for {account.client_id}: "
                f"nav={nav} != expected={expected_nav}"
            )
