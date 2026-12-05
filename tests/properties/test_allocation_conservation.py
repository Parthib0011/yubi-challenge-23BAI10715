"""Property-based tests for block allocation share & penny conservation."""

from __future__ import annotations

from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from pms.compliance.approval import TokenAuthority
from pms.domain.enums import OrderSide
from pms.domain.models import Order
from pms.domain.money import round_cash
from pms.portfolio.allocation import allocate_block_orders


@settings(max_examples=200, derandomize=True)
@given(
    req_list=st.lists(st.integers(min_value=1, max_value=500), min_size=1, max_size=15),
    avail_ratio=st.floats(min_value=0.0, max_value=1.2),
    fee_paise=st.integers(min_value=0, max_value=10_000),
)
def test_block_allocation_exact_conservation(
    req_list: list[int],
    avail_ratio: float,
    fee_paise: int,
) -> None:
    auth = TokenAuthority()
    tokens = tuple(
        auth.issue(
            Order(
                order_id=f"ORD-{i}",
                client_id=f"C{i:03d}",
                instrument_id="LC_EQ_02",
                side=OrderSide.BUY,
                shares=sh,
                day=1,
            ),
            snapshot_hash="snap",
            rules_version="1.0.0",
        )
        for i, sh in enumerate(req_list)
    )
    total_req = sum(req_list)
    avail = min(total_req, int(total_req * avail_ratio))
    fee = round_cash(Decimal(fee_paise) / Decimal(100))

    res = allocate_block_orders(
        approved_orders=tokens,
        fill_price=Decimal("1000.00"),
        total_block_fee=fee,
        day=1,
        total_available_shares=avail,
    )
    assert res.total_filled_shares == avail
    assert sum(f.shares for f in res.fills) == avail
    if avail > 0:
        assert res.total_fee == fee
    else:
        assert res.fills == ()
