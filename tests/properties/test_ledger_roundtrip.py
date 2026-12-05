"""Property-based tests for ledger conservation and double-entry balance."""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from pms.domain.enums import OrderSide
from pms.domain.models import Fill
from pms.domain.money import ZERO, compute_notional, round_cash
from pms.ledger import DoubleEntryLedger


@settings(max_examples=200, derandomize=True)
@given(
    initial_cap=st.integers(min_value=50_000, max_value=1_000_000),
    ops=st.lists(
        st.tuples(
            st.sampled_from(["BUY", "SELL", "DEPOSIT", "WITHDRAW"]),
            st.integers(min_value=1, max_value=3),  # instrument idx
            st.integers(min_value=1, max_value=25),  # shares
            st.integers(min_value=50, max_value=500),  # price whole INR
            st.integers(min_value=0, max_value=99),  # price paise
        ),
        min_size=1,
        max_size=25,
    ),
)
def test_ledger_conservation_property(
    initial_cap: int,
    ops: list[tuple[str, int, int, int, int]],
) -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal(initial_cap), day=0)
    last_prices: dict[str, Decimal] = {}

    for step, (kind, inst_idx, shares, p_int, p_dec) in enumerate(ops, start=1):
        inst_id = f"INST_{inst_idx}"
        price = round_cash(Decimal(p_int) + Decimal(p_dec) / Decimal(100))
        last_prices[inst_id] = price
        acct = ledger.get_account("C001")

        if kind == "DEPOSIT":
            ledger.record_flow("C001", Decimal(shares * 100), day=step)
        elif kind == "WITHDRAW":
            amt = min(acct.cash, Decimal(shares * 50))
            if amt > ZERO:
                ledger.record_flow("C001", -amt, day=step)
        elif kind == "BUY":
            notional = compute_notional(shares, price)
            fee = round_cash(notional * Decimal("0.0005"))
            if acct.cash >= notional + fee:
                ledger.apply_fill(
                    Fill(
                        fill_id=f"F-{step}",
                        order_id=f"O-{step}",
                        client_id="C001",
                        instrument_id=inst_id,
                        side=OrderSide.BUY,
                        shares=shares,
                        fill_price=price,
                        notional=notional,
                        fee=fee,
                        day=step,
                    )
                )
        elif kind == "SELL":
            held = acct.positions.get(inst_id)
            if held and held.shares > 0:
                sell_q = min(held.shares, shares)
                notional = compute_notional(sell_q, price)
                fee = round_cash(notional * Decimal("0.0005"))
                if acct.cash + notional >= fee:
                    ledger.apply_fill(
                        Fill(
                            fill_id=f"F-{step}",
                            order_id=f"O-{step}",
                            client_id="C001",
                            instrument_id=inst_id,
                            side=OrderSide.SELL,
                            shares=sell_q,
                            fill_price=price,
                            notional=notional,
                            fee=fee,
                            day=step,
                        )
                    )

    residual = ledger.verify_conservation("C001", last_prices)
    assert residual == ZERO
