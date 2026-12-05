"""Additional unit tests for ledger, invariants, and audit edge cases."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from pms.domain.enums import (
    AuditEventType,
    CreditRating,
    GateDecisionKind,
    OrderSide,
    RiskClass,
    rating_rank,
)
from pms.domain.models import (
    ApprovedOrder,
    ClientProfile,
    Decision,
    Fill,
    Order,
    PortfolioSnapshot,
    Position,
)
from pms.domain.money import ZERO, compute_notional, to_decimal, validate_positive_shares
from pms.ledger import (
    AuditLog,
    DoubleEntryLedger,
    LedgerInvariantError,
    assert_account_invariants,
    verify_audit_file,
    verify_audit_records,
)


def test_ledger_account_lifecycle_and_errors(tmp_path: Path) -> None:
    ledger = DoubleEntryLedger()
    with pytest.raises(ValueError):
        ledger.open_account("BAD", Decimal("0.00"))

    ledger.open_account("C001", Decimal("10000.00"), day=0)
    with pytest.raises(ValueError):
        ledger.open_account("C001", Decimal("10000.00"))

    assert ledger.record_flow("C001", ZERO, day=1) == ZERO
    assert ledger.has_executed_order("C001", "O1") is False

    # Notional mismatch rejected
    bad_fill = Fill(
        fill_id="F1",
        order_id="O1",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.BUY,
        shares=10,
        fill_price=Decimal("100.00"),
        notional=Decimal("999.00"),
        fee=Decimal("1.00"),
        day=1,
    )
    with pytest.raises(LedgerInvariantError):
        ledger.apply_fill(bad_fill)

    # Full close removes position cleanly
    buy = Fill(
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
    ledger.apply_fill(buy)
    assert ledger.has_executed_order("C001", "O1") is True

    sell_all = Fill(
        fill_id="F2",
        order_id="O2",
        client_id="C001",
        instrument_id="EQ1",
        side=OrderSide.SELL,
        shares=10,
        fill_price=Decimal("110.00"),
        notional=Decimal("1100.00"),
        fee=Decimal("1.00"),
        day=2,
    )
    ledger.apply_fill(sell_all)
    assert "EQ1" not in ledger.get_account("C001").positions
    snap = ledger.snapshot("C001", day=2)
    assert snap.cash == Decimal("10098.00")
    ledger.reset_ytd_costs("C001")
    assert ledger.get_account("C001").ytd_costs == ZERO


def test_invariants_detect_corrupted_state() -> None:
    ledger = DoubleEntryLedger()
    ledger.open_account("C001", Decimal("1000.00"), day=0)
    acct = ledger.get_account("C001")

    acct.cash = Decimal("-1.00")
    with pytest.raises(LedgerInvariantError):
        assert_account_invariants(acct)
    acct.cash = Decimal("1000.00")

    acct.positions["EQ1"] = Position(instrument_id="EQ1", shares=5, cost_basis=Decimal("100.00"))
    with pytest.raises(LedgerInvariantError):
        assert_account_invariants(acct)

    acct.positions["EQ1"] = Position(instrument_id="EQ1", shares=0, cost_basis=ZERO)
    assert_account_invariants(acct, prices={})

    acct.positions["EQ1"] = Position(instrument_id="EQ1", shares=5, cost_basis=Decimal("0.00"))
    with pytest.raises(LedgerInvariantError):
        assert_account_invariants(acct, prices={})


def test_audit_edge_cases(tmp_path: Path) -> None:
    log = AuditLog()
    log.append(
        0,
        AuditEventType.SAFE_HOLD,
        None,
        {"amt": Decimal("10.50"), "tags": frozenset(["b", "a"])},
    )
    assert len(log.records) == 1
    with pytest.raises(TypeError):
        log.append(0, AuditEventType.SAFE_HOLD, None, {"bad": object()})

    missing = tmp_path / "missing.jsonl"
    assert verify_audit_file(missing)[0] is False

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{bad\n", encoding="utf-8")
    assert verify_audit_file(bad_json)[0] is False

    not_dict = tmp_path / "list.jsonl"
    not_dict.write_text("[1, 2]\n", encoding="utf-8")
    assert verify_audit_file(not_dict)[0] is False

    assert verify_audit_records([{"seq": 0, "prev_hash": "bad"}])[0] is False
    assert verify_audit_records([{"seq": 0, "prev_hash": "0" * 64, "payload": "bad"}])[0] is False
    assert (
        verify_audit_records(
            [
                {
                    "seq": 0,
                    "prev_hash": "0" * 64,
                    "payload": {},
                    "day": "not-int",
                    "event_type": "FILL",
                }
            ]
        )[0]
        is False
    )


def test_money_and_model_validation_edges() -> None:
    assert rating_rank(CreditRating.AAA) > rating_rank(CreditRating.BBB)
    assert to_decimal("12.34") == Decimal("12.34")
    with pytest.raises(ValueError):
        to_decimal("not-a-number")
    with pytest.raises(ValueError):
        to_decimal("NaN")
    with pytest.raises(ValueError):
        to_decimal(Decimal("NaN"))
    with pytest.raises(ValueError):
        compute_notional(-1, Decimal("10.00"))
    with pytest.raises(ValueError):
        compute_notional(1, Decimal("-1.00"))
    with pytest.raises(TypeError):
        validate_positive_shares(True)  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ClientProfile(
            client_id="C",
            risk_class=RiskClass.BALANCED,
            initial_capital=Decimal("-10.00"),
            horizon_years=5.0,
            liquidity_need_pct=0.1,
            kyc_valid_until_day=100,
            benchmark_mix={},
        )
    with pytest.raises(ValidationError):
        PortfolioSnapshot(
            client_id="C",
            day=0,
            cash=Decimal("-1.00"),
            positions={},
            initial_nav=Decimal("100.00"),
        )
    order = Order(
        order_id="O1",
        client_id="C",
        instrument_id="EQ1",
        side=OrderSide.BUY,
        shares=1,
        limit_price=Decimal("10.00"),
        day=0,
    )
    assert order.limit_price == Decimal("10.00")
    with pytest.raises(ValidationError):
        Decision(kind=GateDecisionKind.APPROVE, original_order=order, approved_order=None)
    token = ApprovedOrder(
        order=order,
        snapshot_hash="abc",
        rules_version="1.0.0",
        token_digest="def",
    )
    with pytest.raises(ValidationError):
        Decision(kind=GateDecisionKind.REJECT, original_order=order, approved_order=token)
