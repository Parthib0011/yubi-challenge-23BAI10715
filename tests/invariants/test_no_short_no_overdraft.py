"""INV-02: Cash >= 0 and every position >= 0 at every instant for every account."""

from __future__ import annotations

from decimal import Decimal

import pytest

from pms.domain.enums import OrderSide
from pms.domain.models import Fill
from pms.ledger import DoubleEntryLedger, InsufficientCashError, InsufficientSharesError


def test_buy_cannot_overdraft_cash() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("1000.00"), day=0)

    fill = Fill(
        fill_id="F1",
        order_id="O1",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.BUY,
        shares=10,
        fill_price=Decimal("100.00"),
        notional=Decimal("1000.00"),
        fee=Decimal("1.00"),
        day=1,
    )
    with pytest.raises(InsufficientCashError):
        ledger.apply_fill(fill)
    assert ledger.get_account("C001").cash == Decimal("1000.00")


def test_sell_cannot_short_unheld_shares() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("5000.00"), day=0)

    buy = Fill(
        fill_id="F1",
        order_id="O1",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.BUY,
        shares=5,
        fill_price=Decimal("100.00"),
        notional=Decimal("500.00"),
        fee=Decimal("1.00"),
        day=1,
    )
    ledger.apply_fill(buy)

    short_sell = Fill(
        fill_id="F2",
        order_id="O2",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.SELL,
        shares=6,
        fill_price=Decimal("105.00"),
        notional=Decimal("630.00"),
        fee=Decimal("1.00"),
        day=2,
    )
    with pytest.raises(InsufficientSharesError):
        ledger.apply_fill(short_sell)
    assert ledger.get_account("C001").positions["EQ1"].shares == 5


def test_withdrawal_cannot_overdraft_cash() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("1000.00"), day=0)
    with pytest.raises(InsufficientCashError):
        ledger.record_flow("C001", Decimal("-1000.01"), day=1)
    assert ledger.get_account("C001").cash == Decimal("1000.00")
