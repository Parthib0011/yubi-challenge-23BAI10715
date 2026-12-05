"""Deterministic replay verification (INV-05)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pms.engine.simulation import load_sim_config, run_simulation


@dataclass(frozen=True)
class ReplayReport:
    """Result of verifying two independent runs with identical seed and config."""

    seed: int
    head_hash_run1: str
    head_hash_run2: str
    identical: bool
    active_hard_breaches: int
    unsuitable_trades: int


def verify_replay_determinism(
    seed: int,
    config_path: Path = Path("config/default.yaml"),
    num_clients: int | None = None,
    trading_days: int | None = None,
) -> ReplayReport:
    """Execute simulation twice with the same seed and assert identical audit head hashes."""
    cfg = load_sim_config(config_path)
    r1 = run_simulation(
        cfg, seed=seed, num_clients=num_clients, trading_days=trading_days, track_memory=False
    )
    r2 = run_simulation(
        cfg, seed=seed, num_clients=num_clients, trading_days=trading_days, track_memory=False
    )
    return ReplayReport(
        seed=seed,
        head_hash_run1=r1.audit_head_hash,
        head_hash_run2=r2.audit_head_hash,
        identical=(r1.audit_head_hash == r2.audit_head_hash),
        active_hard_breaches=r1.active_hard_breaches,
        unsuitable_trades=r1.unsuitable_trades,
    )
