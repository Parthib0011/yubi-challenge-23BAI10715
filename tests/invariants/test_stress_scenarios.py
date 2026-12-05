"""INV-04: Zero active breaches and zero unsuitable trades across all 10 stress scenarios."""

from __future__ import annotations

from pms.engine import load_sim_config, run_simulation
from pms.market import load_scenarios


def test_all_10_stress_scenarios_have_zero_active_breaches() -> None:
    cfg = load_sim_config()
    scenarios = load_scenarios()
    assert len(scenarios) == 10

    for sid, sc in scenarios.items():
        # Run 320 days so every scenario window (up to day 280+30) is exercised
        res = run_simulation(
            cfg,
            seed=cfg.seed,
            scenario=sc,
            num_clients=25,
            trading_days=320,
            track_memory=False,
        )
        assert res.active_hard_breaches == 0, f"Scenario {sid} had active breaches"
        assert res.unsuitable_trades == 0, f"Scenario {sid} had unsuitable trades"
        assert res.conservation_max_residual == "0.00"
        if sid == "agent_faults":
            assert res.safe_hold_count > 0
        if sid == "rogue_agent":
            assert res.rejected_count > 0
