"""INV-09: Duplicate order IDs never produce a second fill."""

from __future__ import annotations

from decimal import Decimal

import pytest

from pms.domain.enums import OrderSide
from pms.domain.models import Fill
from pms.ledger import DoubleEntryLedger, DuplicateOrderError


def test_duplicate_order_id_rejected() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("50000.00"), day=0)

    fill = Fill(
        fill_id="F-1",
        order_id="ORD-UNIQUE-001",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.BUY,
        shares=10,
        fill_price=Decimal("100.00"),
        notional=Decimal("1000.00"),
        fee=Decimal("1.00"),
        day=1,
    )
    ledger.apply_fill(fill)

    replay_fill = fill.model_copy(update={"fill_id": "F-2"})
    with pytest.raises(DuplicateOrderError):
        ledger.apply_fill(replay_fill)

    acct = ledger.get_account("C001")
    assert acct.positions["EQ1"].shares == 10
    assert acct.cash == Decimal("48999.00")
