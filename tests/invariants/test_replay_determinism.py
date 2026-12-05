"""INV-05: Determinism - identical seed and config yield identical audit head hash."""

from __future__ import annotations

from typer.testing import CliRunner

from pms.cli import app
from pms.engine import verify_replay_determinism


def test_replay_determinism_identical_head_hash() -> None:
    rep = verify_replay_determinism(seed=42, num_clients=20, trading_days=84)
    assert rep.identical is True
    assert rep.head_hash_run1 == rep.head_hash_run2
    assert rep.active_hard_breaches == 0
    assert rep.unsuitable_trades == 0


def test_cli_replay_smoke() -> None:
    runner = CliRunner()
    res = runner.invoke(app, ["version"])
    assert res.exit_code == 0
