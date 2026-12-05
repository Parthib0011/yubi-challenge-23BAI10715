"""Fair pro-rata block order allocation with exact integer share & penny conservation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from pms.domain.enums import OrderSide
from pms.domain.models import ApprovedOrder, Fill
from pms.domain.money import ZERO, compute_notional, round_cash


@dataclass(frozen=True)
class BlockAllocationResult:
    """Result of executing an aggregated block order across multiple client accounts."""

    instrument_id: str
    side: OrderSide
    total_requested_shares: int
    total_filled_shares: int
    block_avg_price: Decimal
    total_fee: Decimal
    fills: tuple[Fill, ...]


def allocate_block_orders(
    approved_orders: tuple[ApprovedOrder, ...],
    fill_price: Decimal,
    total_block_fee: Decimal,
    day: int,
    fill_seq_start: int = 1,
    total_available_shares: int | None = None,
) -> BlockAllocationResult:
    """Allocate a block fill pro-rata across client orders at a single average price (INV-08).

    Uses Hamilton (largest-remainder) apportionment on deterministic client_id/order_id order
    so sum(client_shares) == total_filled_shares and sum(client_fees) == total_block_fee.
    """
    if not approved_orders:
        raise ValueError("approved_orders must be non-empty")

    inst_id = approved_orders[0].order.instrument_id
    side = approved_orders[0].order.side
    for tok in approved_orders:
        if tok.order.instrument_id != inst_id or tok.order.side != side:
            raise ValueError("All orders in a block must share instrument_id and side")

    # Sort deterministically by (client_id, order_id) to guarantee zero cherry-picking
    ordered = sorted(approved_orders, key=lambda t: (t.order.client_id, t.order.order_id))
    total_req = sum(t.order.shares for t in ordered)
    total_filled = (
        total_req
        if total_available_shares is None
        else min(total_req, max(0, total_available_shares))
    )

    if total_filled == total_req:
        alloc_shares = [t.order.shares for t in ordered]
    elif total_filled == 0:
        alloc_shares = [0 for _ in ordered]
    else:
        exact = [(t.order.shares * total_filled) / total_req for t in ordered]
        floors = [int(x) for x in exact]
        rem = total_filled - sum(floors)
        remainders = sorted(
            range(len(ordered)),
            key=lambda i: (-(exact[i] - floors[i]), ordered[i].order.client_id),
        )
        for idx in remainders[:rem]:
            floors[idx] += 1
        alloc_shares = floors

    # Allocate fees pro-rata in paise (cents) so sum(fees) == total_block_fee exactly
    total_paise = int((round_cash(total_block_fee) * Decimal(100)).to_integral_value())
    if total_filled == 0 or total_paise == 0:
        alloc_fees = [ZERO for _ in ordered]
    else:
        exact_paise = [(s * total_paise) / total_filled for s in alloc_shares]
        floor_paise = [int(x) for x in exact_paise]
        rem_paise = total_paise - sum(floor_paise)
        order_idx = sorted(
            range(len(ordered)),
            key=lambda i: (-(exact_paise[i] - floor_paise[i]), ordered[i].order.client_id),
        )
        for idx in order_idx[:rem_paise]:
            floor_paise[idx] += 1
        alloc_fees = [round_cash(Decimal(p) / Decimal(100)) for p in floor_paise]

    fills: list[Fill] = []
    seq = fill_seq_start
    for tok, sh, fee in zip(ordered, alloc_shares, alloc_fees, strict=True):
        if sh <= 0:
            continue
        notional = compute_notional(sh, fill_price)
        fills.append(
            Fill(
                fill_id=f"FILL-D{day}-{seq:06d}",
                order_id=tok.order.order_id,
                client_id=tok.order.client_id,
                instrument_id=inst_id,
                side=side,
                shares=sh,
                fill_price=fill_price,
                notional=notional,
                fee=fee,
                day=day,
            )
        )
        seq += 1

    return BlockAllocationResult(
        instrument_id=inst_id,
        side=side,
        total_requested_shares=total_req,
        total_filled_shares=sum(f.shares for f in fills),
        block_avg_price=fill_price,
        total_fee=sum((f.fee for f in fills), ZERO),
        fills=tuple(fills),
    )
