"""Double-entry Decimal ledger for client portfolios.

Invariants:
- INV-02: Cash >= 0.00 and all share positions >= 0 at every instant.
- INV-03: end_value == start_value + flows + realized_pnl + unrealized_pnl - costs (exact to 0.00).
- INV-09: Every order_id is executed at most once (idempotency guard).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal

from pms.domain.enums import OrderSide
from pms.domain.models import Fill, FrozenModel, PortfolioSnapshot, Position
from pms.domain.money import ZERO, compute_notional, round_cash
from pms.ledger.invariants import LedgerInvariantError, assert_account_invariants


class DuplicateOrderError(LedgerInvariantError):
    """Raised on attempted replay of an already-executed order_id (INV-09)."""


class InsufficientCashError(LedgerInvariantError):
    """Raised when a debit would breach Cash >= 0 (INV-02)."""


class InsufficientSharesError(LedgerInvariantError):
    """Raised when a sell would breach Position >= 0 (INV-02)."""


class Posting(FrozenModel):
    """Single leg of a balanced double-entry journal entry."""

    account: str
    amount: Decimal


class JournalEntry(FrozenModel):
    """Balanced accounting journal entry (sum of postings == 0.00)."""

    entry_id: str
    day: int
    client_id: str
    description: str
    postings: tuple[Posting, ...]


@dataclass
class AccountState:
    """Mutable internal ledger state for a single client account."""

    client_id: str
    initial_capital: Decimal
    cash: Decimal
    positions: dict[str, Position] = field(default_factory=dict)
    cumulative_flows: Decimal = ZERO
    cumulative_fees: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    ytd_costs: Decimal = ZERO
    executed_order_ids: set[str] = field(default_factory=set)
    last_trade_day_by_instrument: dict[str, tuple[int, OrderSide]] = field(default_factory=dict)
    journal: list[JournalEntry] = field(default_factory=list)


class DoubleEntryLedger:
    """Deterministic double-entry ledger managing all client accounts."""

    def __init__(self) -> None:
        self._accounts: dict[str, AccountState] = {}
        self._entry_seq: int = 0

    def _next_entry_id(self) -> str:
        self._entry_seq += 1
        return f"JE-{self._entry_seq:08d}"

    def open_account(self, client_id: str, initial_capital: Decimal, day: int = 0) -> None:
        """Create a new client account funded with initial_capital."""
        if client_id in self._accounts:
            raise ValueError(f"Account already exists: {client_id}")
        cap = round_cash(initial_capital)
        if cap <= ZERO:
            raise ValueError(f"initial_capital must be positive, got {cap}")
        state = AccountState(
            client_id=client_id,
            initial_capital=cap,
            cash=cap,
        )
        state.journal.append(
            JournalEntry(
                entry_id=self._next_entry_id(),
                day=day,
                client_id=client_id,
                description="initial_funding",
                postings=(
                    Posting(account="CASH", amount=cap),
                    Posting(account="EQUITY_CAPITAL", amount=-cap),
                ),
            )
        )
        assert_account_invariants(state)
        self._accounts[client_id] = state

    def get_account(self, client_id: str) -> AccountState:
        """Return internal account state or raise KeyError."""
        return self._accounts[client_id]

    def has_executed_order(self, client_id: str, order_id: str) -> bool:
        """Return True if order_id has already been applied to this account."""
        return order_id in self._accounts[client_id].executed_order_ids

    def record_flow(
        self,
        client_id: str,
        amount: Decimal,
        day: int,
        description: str = "cash_flow",
    ) -> Decimal:
        """Apply an external deposit (>0) or withdrawal (<0) preserving INV-02."""
        acct = self._accounts[client_id]
        flow = round_cash(amount)
        if flow == ZERO:
            return ZERO
        new_cash = round_cash(acct.cash + flow)
        if new_cash < ZERO:
            raise InsufficientCashError(
                f"Withdrawal {flow} exceeds available cash {acct.cash} for {client_id}"
            )
        acct.cash = new_cash
        acct.cumulative_flows = round_cash(acct.cumulative_flows + flow)
        acct.journal.append(
            JournalEntry(
                entry_id=self._next_entry_id(),
                day=day,
                client_id=client_id,
                description=description,
                postings=(
                    Posting(account="CASH", amount=flow),
                    Posting(account="EQUITY_CAPITAL", amount=-flow),
                ),
            )
        )
        assert_account_invariants(acct)
        return flow

    def apply_fill(self, fill: Fill) -> None:
        """Post an executed fill to the ledger, enforcing INV-02, INV-03, and INV-09."""
        acct = self._accounts[fill.client_id]
        if fill.order_id in acct.executed_order_ids:
            raise DuplicateOrderError(
                f"INV-09 violation: duplicate order_id {fill.order_id} for {fill.client_id}"
            )

        expected_notional = compute_notional(fill.shares, fill.fill_price)
        if expected_notional != fill.notional:
            raise LedgerInvariantError(
                f"Fill notional {fill.notional} != shares*price {expected_notional}"
            )

        fee = round_cash(fill.fee)
        notional = fill.notional

        if fill.side == OrderSide.BUY:
            total_debit = round_cash(notional + fee)
            if acct.cash < total_debit:
                raise InsufficientCashError(
                    f"INV-02 violation for {fill.client_id}: cash {acct.cash} < {total_debit}"
                )
            acct.cash = round_cash(acct.cash - total_debit)
            old_pos = acct.positions.get(fill.instrument_id)
            old_shares = old_pos.shares if old_pos else 0
            old_basis = old_pos.cost_basis if old_pos else ZERO
            new_pos = Position(
                instrument_id=fill.instrument_id,
                shares=old_shares + fill.shares,
                cost_basis=round_cash(old_basis + notional),
            )
            acct.positions[fill.instrument_id] = new_pos
            acct.cumulative_fees = round_cash(acct.cumulative_fees + fee)
            acct.ytd_costs = round_cash(acct.ytd_costs + fee)
            acct.journal.append(
                JournalEntry(
                    entry_id=self._next_entry_id(),
                    day=fill.day,
                    client_id=fill.client_id,
                    description=f"buy:{fill.instrument_id}:{fill.order_id}",
                    postings=(
                        Posting(account="CASH", amount=-total_debit),
                        Posting(account="SECURITIES_COST", amount=notional),
                        Posting(account="FEES_EXPENSE", amount=fee),
                    ),
                )
            )
        else:
            old_pos = acct.positions.get(fill.instrument_id)
            old_shares = old_pos.shares if old_pos else 0
            if old_shares < fill.shares:
                raise InsufficientSharesError(
                    f"INV-02 violation for {fill.client_id}/{fill.instrument_id}: "
                    f"held {old_shares} < sell {fill.shares}"
                )
            assert old_pos is not None
            if fill.shares == old_shares:
                cost_removed = old_pos.cost_basis
                del acct.positions[fill.instrument_id]
            else:
                cost_removed = round_cash(
                    old_pos.cost_basis * Decimal(fill.shares) / Decimal(old_shares)
                )
                acct.positions[fill.instrument_id] = Position(
                    instrument_id=fill.instrument_id,
                    shares=old_shares - fill.shares,
                    cost_basis=round_cash(old_pos.cost_basis - cost_removed),
                )
            net_proceeds = round_cash(notional - fee)
            if acct.cash + net_proceeds < ZERO:
                raise InsufficientCashError(
                    f"INV-02 violation for {fill.client_id}: fee {fee} exceeds proceeds + cash"
                )
            realized = round_cash(notional - cost_removed)
            acct.cash = round_cash(acct.cash + net_proceeds)
            acct.realized_pnl = round_cash(acct.realized_pnl + realized)
            acct.cumulative_fees = round_cash(acct.cumulative_fees + fee)
            acct.ytd_costs = round_cash(acct.ytd_costs + fee)
            acct.journal.append(
                JournalEntry(
                    entry_id=self._next_entry_id(),
                    day=fill.day,
                    client_id=fill.client_id,
                    description=f"sell:{fill.instrument_id}:{fill.order_id}",
                    postings=(
                        Posting(account="CASH", amount=net_proceeds),
                        Posting(account="SECURITIES_COST", amount=-cost_removed),
                        Posting(account="FEES_EXPENSE", amount=fee),
                        Posting(account="REALIZED_PNL", amount=-realized),
                    ),
                )
            )

        acct.executed_order_ids.add(fill.order_id)
        acct.last_trade_day_by_instrument[fill.instrument_id] = (fill.day, fill.side)
        assert_account_invariants(acct)

    def reset_ytd_costs(self, client_id: str) -> None:
        """Reset year-to-date cost tracker at calendar year boundary."""
        self._accounts[client_id].ytd_costs = ZERO

    def snapshot(
        self,
        client_id: str,
        day: int,
        restricted_instruments: frozenset[str] = frozenset(),
        upcoming_30d_withdrawals: Decimal = ZERO,
    ) -> PortfolioSnapshot:
        """Build an immutable PortfolioSnapshot for Compliance Gate and agents."""
        acct = self._accounts[client_id]
        return PortfolioSnapshot(
            client_id=client_id,
            day=day,
            cash=acct.cash,
            positions=dict(acct.positions),
            restricted_instruments=restricted_instruments,
            upcoming_30d_withdrawals=round_cash(upcoming_30d_withdrawals),
            ytd_costs=acct.ytd_costs,
            initial_nav=acct.initial_capital,
            last_trade_day_by_instrument=dict(acct.last_trade_day_by_instrument),
        )

    def mark_to_market(self, client_id: str, prices: dict[str, Decimal]) -> Decimal:
        """Compute total account NAV at the provided Decimal mark prices."""
        acct = self._accounts[client_id]
        nav = acct.cash
        for inst_id, pos in acct.positions.items():
            if pos.shares > 0:
                nav = round_cash(nav + compute_notional(pos.shares, prices[inst_id]))
        return nav

    def unrealized_pnl(self, client_id: str, prices: dict[str, Decimal]) -> Decimal:
        """Compute total unrealized PnL across held positions."""
        acct = self._accounts[client_id]
        total = ZERO
        for inst_id, pos in acct.positions.items():
            if pos.shares > 0:
                mkt = compute_notional(pos.shares, prices[inst_id])
                total = round_cash(total + (mkt - pos.cost_basis))
        return total

    def verify_conservation(self, client_id: str, prices: dict[str, Decimal]) -> Decimal:
        """Verify INV-03 and return the conservation residual (must be 0.00)."""
        acct = self._accounts[client_id]
        assert_account_invariants(acct, prices=prices)
        end_val = self.mark_to_market(client_id, prices)
        unrealized = self.unrealized_pnl(client_id, prices)
        expected = round_cash(
            acct.initial_capital
            + acct.cumulative_flows
            + acct.realized_pnl
            + unrealized
            - acct.cumulative_fees
        )
        return round_cash(end_val - expected)
