"""Integration test: ablation proves gate-disabled naive agents produce breaches."""

from __future__ import annotations

from pms.engine import load_sim_config, run_simulation


def test_ablation_proves_compliance_gate_prevents_breaches() -> None:
    cfg = load_sim_config()
    gated = run_simulation(
        cfg,
        seed=cfg.seed,
        gate_enabled=True,
        num_clients=20,
        trading_days=63,
        track_memory=False,
    )
    ungated = run_simulation(
        cfg,
        seed=cfg.seed,
        gate_enabled=False,
        num_clients=20,
        trading_days=63,
        track_memory=False,
    )
    assert gated.active_hard_breaches == 0
    assert gated.unsuitable_trades == 0
    assert ungated.active_hard_breaches > 0
    assert ungated.unsuitable_trades > 0
