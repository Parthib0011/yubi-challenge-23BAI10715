"""INV-03: Ledger conservation exact to 0.00/0.01 INR (Decimal)."""

from __future__ import annotations

from decimal import Decimal

from pms.domain.enums import OrderSide
from pms.domain.models import Fill
from pms.domain.money import ZERO
from pms.ledger import DoubleEntryLedger


def test_conservation_across_buys_partial_sells_and_flows() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("100000.00"), day=0)

    ledger.apply_fill(
        Fill(
            fill_id="F1",
            order_id="O1",
            client_id="C001",
            instrument_id="EQ1",
            side=OrderSide.BUY,
            shares=33,
            fill_price=Decimal("101.25"),
            notional=Decimal("3341.25"),
            fee=Decimal("2.50"),
            day=1,
        )
    )
    ledger.apply_fill(
        Fill(
            fill_id="F2",
            order_id="O2",
            client_id="C001",
            instrument_id="EQ1",
            side=OrderSide.BUY,
            shares=17,
            fill_price=Decimal("104.50"),
            notional=Decimal("1776.50"),
            fee=Decimal("1.80"),
            day=2,
        )
    )
    ledger.record_flow("C001", Decimal("25000.00"), day=3, description="deposit")
    ledger.apply_fill(
        Fill(
            fill_id="F3",
            order_id="O3",
            client_id="C001",
            instrument_id="EQ1",
            side=OrderSide.SELL,
            shares=19,
            fill_price=Decimal("108.75"),
            notional=Decimal("2066.25"),
            fee=Decimal("2.10"),
            day=4,
        )
    )
    ledger.record_flow("C001", Decimal("-10000.00"), day=5, description="withdrawal")

    prices = {"EQ1": Decimal("112.33")}
    residual = ledger.verify_conservation("C001", prices)
    assert residual == ZERO

    # Verify every journal entry sums to exactly zero.
    acct = ledger.get_account("C001")
    for entry in acct.journal:
        assert sum((p.amount for p in entry.postings), ZERO) == ZERO
