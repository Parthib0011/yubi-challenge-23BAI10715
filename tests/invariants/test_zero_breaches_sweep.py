"""INV-04: Zero active breaches and unsuitable trades across >= 20 unseen seeds."""

from __future__ import annotations

from pms.engine import load_sim_config, run_simulation


def test_zero_breaches_across_20_unseen_seeds() -> None:
    cfg = load_sim_config()
    assert len(cfg.sweep_seeds) >= 20

    for seed in cfg.sweep_seeds:
        res = run_simulation(
            cfg,
            seed=seed,
            num_clients=50,
            trading_days=126,
            track_memory=False,
        )
        assert res.active_hard_breaches == 0, f"Seed {seed} had active breaches"
        assert res.unsuitable_trades == 0, f"Seed {seed} had unsuitable trades"
        assert res.eod_hard_breach_count == 0, f"Seed {seed} had EOD hard breaches"
        assert res.conservation_max_residual == "0.00"
