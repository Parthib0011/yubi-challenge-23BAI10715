"""INV-07: Audit log is tamper-evident; altering, removing, or reordering breaks verification."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from pms.cli import app
from pms.domain.enums import AuditEventType
from pms.ledger.audit import AuditLog, verify_audit_file


def test_audit_chain_detects_tampering(tmp_path: Path) -> None:
    log = AuditLog()
    log.append(0, AuditEventType.PROPOSAL, "C001", {"orders": 2})
    log.append(0, AuditEventType.GATE_DECISION, "C001", {"approved": 2})
    log.append(0, AuditEventType.FILL, "C001", {"shares": 10, "price": "100.00"})

    audit_path = tmp_path / "audit.jsonl"
    log.write_jsonl(audit_path)

    ok, head, count = verify_audit_file(audit_path)
    assert ok is True
    assert head == log.head_hash
    assert count == 3

    # CLI verify-audit passes on untampered file
    runner = CliRunner()
    res = runner.invoke(app, ["verify-audit", str(audit_path)])
    assert res.exit_code == 0
    assert "VALID" in res.stdout

    lines = audit_path.read_text(encoding="utf-8").splitlines()

    # 1. Alter payload in middle record
    tampered = list(lines)
    rec1 = json.loads(tampered[1])
    rec1["payload"]["approved"] = 99
    tampered[1] = json.dumps(rec1)
    bad1 = tmp_path / "bad_alter.jsonl"
    bad1.write_text("\n".join(tampered) + "\n", encoding="utf-8")
    assert verify_audit_file(bad1)[0] is False

    # 2. Remove middle record
    bad2 = tmp_path / "bad_delete.jsonl"
    bad2.write_text("\n".join([lines[0], lines[2]]) + "\n", encoding="utf-8")
    assert verify_audit_file(bad2)[0] is False

    # 3. Reorder records
    bad3 = tmp_path / "bad_reorder.jsonl"
    bad3.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n", encoding="utf-8")
    assert verify_audit_file(bad3)[0] is False

    # CLI fails on tampered file
    bad_res = runner.invoke(app, ["verify-audit", str(bad1)])
    assert bad_res.exit_code == 1
