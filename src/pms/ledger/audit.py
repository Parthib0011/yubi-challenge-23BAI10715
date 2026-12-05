"""Tamper-evident SHA-256 hash-chained audit log (INV-07)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from pms.domain.enums import AuditEventType
from pms.domain.models import FrozenModel

GENESIS_HASH = "0" * 64


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, set | frozenset):
        return sorted(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(data: Any) -> str:
    """Serialize data deterministically with sorted keys and compact separators."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), default=_json_default)


def compute_record_hash(
    prev_hash: str,
    seq: int,
    day: int,
    event_type: str,
    client_id: str | None,
    payload: Mapping[str, Any],
) -> str:
    """Compute SHA-256 hash chaining prev_hash to the normalized record fields."""
    body = canonical_json(
        {
            "seq": seq,
            "day": day,
            "event_type": event_type,
            "client_id": client_id,
            "payload": payload,
        }
    )
    digest_input = f"{prev_hash}|{body}".encode()
    return hashlib.sha256(digest_input).hexdigest()


class AuditRecord(FrozenModel):
    """Single immutable record in the hash-chained audit trail."""

    seq: int
    day: int
    event_type: str
    client_id: str | None
    payload: dict[str, Any]
    prev_hash: str
    record_hash: str


class AuditLog:
    """Append-only hash-chained audit logger."""

    def __init__(self) -> None:
        self._records: list[AuditRecord] = []
        self._head_hash: str = GENESIS_HASH

    @property
    def head_hash(self) -> str:
        """Return the SHA-256 hash of the latest record (or genesis hash if empty)."""
        return self._head_hash

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        """Return all recorded audit entries."""
        return tuple(self._records)

    def append(
        self,
        day: int,
        event_type: AuditEventType,
        client_id: str | None,
        payload: Mapping[str, Any],
    ) -> AuditRecord:
        """Append a new event, chaining its hash to the previous head hash."""
        seq = len(self._records)
        # Normalize payload through JSON round-trip so Decimal/sets verify identically on reload.
        normalized_payload: dict[str, Any] = json.loads(canonical_json(dict(payload)))
        rec_hash = compute_record_hash(
            prev_hash=self._head_hash,
            seq=seq,
            day=day,
            event_type=event_type.value,
            client_id=client_id,
            payload=normalized_payload,
        )
        record = AuditRecord(
            seq=seq,
            day=day,
            event_type=event_type.value,
            client_id=client_id,
            payload=normalized_payload,
            prev_hash=self._head_hash,
            record_hash=rec_hash,
        )
        self._records.append(record)
        self._head_hash = rec_hash
        return record

    def write_jsonl(self, path: Path) -> None:
        """Persist the entire audit chain as newline-delimited JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for rec in self._records:
                f.write(canonical_json(rec.model_dump()) + "\n")


def verify_audit_records(records: Sequence[Mapping[str, Any]]) -> tuple[bool, str, int]:
    """Verify hash-chain integrity across an ordered sequence of record dicts.

    Returns (is_valid, head_hash_or_reason, count).
    """
    expected_prev = GENESIS_HASH
    for expected_seq, rec in enumerate(records):
        if rec.get("seq") != expected_seq:
            return (
                False,
                f"Sequence mismatch at index {expected_seq}: got {rec.get('seq')}",
                expected_seq,
            )
        if rec.get("prev_hash") != expected_prev:
            return (
                False,
                f"Broken prev_hash link at seq {expected_seq}",
                expected_seq,
            )
        payload = rec.get("payload")
        if not isinstance(payload, Mapping):
            return False, f"Invalid payload type at seq {expected_seq}", expected_seq
        day = rec.get("day")
        event_type = rec.get("event_type")
        client_id = rec.get("client_id")
        if not isinstance(day, int) or not isinstance(event_type, str):
            return False, f"Invalid header types at seq {expected_seq}", expected_seq
        if client_id is not None and not isinstance(client_id, str):
            return False, f"Invalid client_id at seq {expected_seq}", expected_seq

        expected_hash = compute_record_hash(
            prev_hash=expected_prev,
            seq=expected_seq,
            day=day,
            event_type=event_type,
            client_id=client_id,
            payload=payload,
        )
        if rec.get("record_hash") != expected_hash:
            return False, f"Hash mismatch at seq {expected_seq}", expected_seq
        expected_prev = expected_hash

    return True, expected_prev, len(records)


def verify_audit_file(path: Path) -> tuple[bool, str, int]:
    """Read a JSONL audit file and verify its hash chain from genesis to head."""
    if not path.exists():
        return False, f"File not found: {path}", 0
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return False, f"Malformed JSON on line {line_no}: {exc}", line_no - 1
            if not isinstance(obj, dict):
                return False, f"Expected JSON object on line {line_no}", line_no - 1
            records.append(obj)
    return verify_audit_records(records)
