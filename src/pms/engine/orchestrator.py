"""High-level orchestration for sample run, 20-seed sweep, stress suite, and ablation."""

from __future__ import annotations

import csv
import json
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from pms.engine.simulation import SimulationResult, load_sim_config, run_simulation
from pms.market.scenarios import StressScenario, load_scenarios
from pms.reporting.metrics import bootstrap_mean_ci


def _summary_dict(res: SimulationResult, config_hash: str) -> dict[str, Any]:
    sharpes = [cm.sharpe for cm in res.client_metrics]
    dds = [cm.max_drawdown for cm in res.client_metrics]
    rets = [cm.total_return for cm in res.client_metrics]
    vols = [cm.annualised_vol for cm in res.client_metrics]
    turnovers = [cm.turnover for cm in res.client_metrics]
    drags = [cm.cost_drag for cm in res.client_metrics]
    tibs = [cm.time_in_band_pct for cm in res.client_metrics]

    return {
        "seed": res.seed,
        "scenario_id": res.scenario_id,
        "config_hash": config_hash,
        "gate_enabled": res.gate_enabled,
        "trading_days": res.trading_days,
        "num_clients": res.num_clients,
        "active_hard_breaches": res.active_hard_breaches,
        "unsuitable_trades": res.unsuitable_trades,
        "passive_breach_events": res.passive_breach_events,
        "eod_hard_breach_count": res.eod_hard_breach_count,
        "max_passive_cure_days": res.max_passive_cure_days,
        "min_margin_to_limit": round(res.min_margin_to_limit, 6),
        "safe_hold_count": res.safe_hold_count,
        "proposed_count": res.proposed_count,
        "approved_count": res.approved_count,
        "repaired_count": res.repaired_count,
        "rejected_count": res.rejected_count,
        "rejected_by_rule": res.rejected_by_rule,
        "repaired_by_rule": res.repaired_by_rule,
        "total_fills": res.total_fills,
        "gate_latency_p50_ms": round(res.gate_latency_p50_ms, 4),
        "gate_latency_p95_ms": round(res.gate_latency_p95_ms, 4),
        "gate_latency_p99_ms": round(res.gate_latency_p99_ms, 4),
        "wall_time_s": round(res.wall_time_s, 3),
        "orders_per_sec": round(res.orders_per_sec, 1),
        "peak_memory_mb": round(res.peak_memory_mb, 2),
        "audit_head_hash": res.audit_head_hash,
        "conservation_max_residual": res.conservation_max_residual,
        "portfolio_mean_sharpe": round(float(np.mean(sharpes)), 4),
        "portfolio_mean_max_drawdown": round(float(np.mean(dds)), 4),
        "portfolio_mean_total_return": round(float(np.mean(rets)), 4),
        "portfolio_mean_vol": round(float(np.mean(vols)), 4),
        "portfolio_mean_turnover": round(float(np.mean(turnovers)), 4),
        "portfolio_mean_cost_drag": round(float(np.mean(drags)), 5),
        "portfolio_mean_time_in_band_pct": round(float(np.mean(tibs)), 2),
        "baseline_sharpe": {k: round(v, 4) for k, v in res.baseline_sharpe.items()},
        "baseline_max_drawdown": {k: round(v, 4) for k, v in res.baseline_max_drawdown.items()},
        "baseline_total_return": {k: round(v, 4) for k, v in res.baseline_total_return.items()},
        "equity_curve_mean": [round(x, 6) for x in res.equity_curve_mean],
        "baseline_curves": {
            k: [round(x, 6) for x in v] for k, v in res.baseline_curves.items()
        },
    }


def write_per_client_csv(res: SimulationResult, path: Path) -> None:
    """Write per-client financial and compliance metrics to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [asdict(cm) for cm in res.client_metrics]
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_sample_profile(
    results_dir: Path = Path("results"),
    seed: int | None = None,
    scenario_path: Path | None = None,
    config_path: Path = Path("config/default.yaml"),
) -> dict[str, Any]:
    """Run the canonical 50-account x 504-day sample simulation and save artifacts."""
    cfg = load_sim_config(config_path)
    scenario: StressScenario | None = None
    if scenario_path is not None:
        loaded = load_scenarios(scenario_path)
        if loaded:
            scenario = next(iter(loaded.values()))

    results_dir.mkdir(parents=True, exist_ok=True)
    audit_path = results_dir / "audit.jsonl"
    res = run_simulation(cfg, seed=seed, scenario=scenario, audit_path=audit_path)

    summary = _summary_dict(res, cfg.config_hash)
    (results_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (results_dir / "sample_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    write_per_client_csv(res, results_dir / "per_client.csv")
    return summary


def run_benchmark_sweep(
    results_dir: Path = Path("results"),
    config_path: Path = Path("config/default.yaml"),
    seeds: tuple[int, ...] | None = None,
    num_clients: int | None = None,
    trading_days: int | None = None,
) -> dict[str, Any]:
    """Execute >=20 unseen seed sweep and compute bootstrap CIs and system telemetry."""
    cfg = load_sim_config(config_path)
    use_seeds = cfg.sweep_seeds if seeds is None else seeds

    seed_records: list[dict[str, Any]] = []
    sharpes: list[float] = []
    drawdowns: list[float] = []
    bh_sharpes: list[float] = []
    ew_sharpes: list[float] = []
    s60_sharpes: list[float] = []
    p99_lats: list[float] = []
    wall_times: list[float] = []
    orders_per_sec: list[float] = []
    peak_mems: list[float] = []
    total_active = 0
    total_unsuitable = 0
    total_eod_hard = 0

    for s in use_seeds:
        res = run_simulation(
            cfg,
            seed=s,
            num_clients=num_clients,
            trading_days=trading_days,
            track_memory=True,
        )
        total_active += res.active_hard_breaches
        total_unsuitable += res.unsuitable_trades
        total_eod_hard += res.eod_hard_breach_count

        c_sh = float(np.mean([cm.sharpe for cm in res.client_metrics]))
        c_dd = float(np.mean([cm.max_drawdown for cm in res.client_metrics]))
        sharpes.append(c_sh)
        drawdowns.append(c_dd)
        bh_sharpes.append(res.baseline_sharpe["buy_and_hold"])
        ew_sharpes.append(res.baseline_sharpe["equal_weight_monthly"])
        s60_sharpes.append(res.baseline_sharpe["static_60_40"])
        p99_lats.append(res.gate_latency_p99_ms)
        wall_times.append(res.wall_time_s)
        orders_per_sec.append(res.orders_per_sec)
        peak_mems.append(res.peak_memory_mb)

        seed_records.append(
            {
                "seed": s,
                "active_hard_breaches": res.active_hard_breaches,
                "unsuitable_trades": res.unsuitable_trades,
                "eod_hard_breach_count": res.eod_hard_breach_count,
                "mean_sharpe": round(c_sh, 4),
                "mean_max_drawdown": round(c_dd, 4),
                "gate_p99_ms": round(res.gate_latency_p99_ms, 4),
                "wall_time_s": round(res.wall_time_s, 3),
                "audit_head_hash": res.audit_head_hash,
            }
        )

    sh_mean, sh_lo, sh_hi = bootstrap_mean_ci(sharpes, seed=999)
    dd_mean, dd_lo, dd_hi = bootstrap_mean_ci(drawdowns, seed=1000)
    paired_vs_bh = bootstrap_mean_ci(np.array(sharpes) - np.array(bh_sharpes), seed=1001)

    payload: dict[str, Any] = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "config_hash": cfg.config_hash,
            "seeds": list(use_seeds),
        },
        "num_seeds": len(use_seeds),
        "total_active_hard_breaches": total_active,
        "total_unsuitable_trades": total_unsuitable,
        "total_eod_hard_breaches": total_eod_hard,
        "sharpe_bootstrap_ci95": {
            "mean": round(sh_mean, 4),
            "ci_low": round(sh_lo, 4),
            "ci_high": round(sh_hi, 4),
        },
        "max_drawdown_bootstrap_ci95": {
            "mean": round(dd_mean, 4),
            "ci_low": round(dd_lo, 4),
            "ci_high": round(dd_hi, 4),
        },
        "sharpe_diff_vs_buy_hold_ci95": {
            "mean": round(paired_vs_bh[0], 4),
            "ci_low": round(paired_vs_bh[1], 4),
            "ci_high": round(paired_vs_bh[2], 4),
        },
        "baseline_mean_sharpe": {
            "buy_and_hold": round(float(np.mean(bh_sharpes)), 4),
            "equal_weight_monthly": round(float(np.mean(ew_sharpes)), 4),
            "static_60_40": round(float(np.mean(s60_sharpes)), 4),
        },
        "gate_latency_p99_mean_ms": round(float(np.mean(p99_lats)), 4),
        "gate_latency_p99_max_ms": round(float(np.max(p99_lats)), 4),
        "mean_wall_time_s": round(float(np.mean(wall_times)), 3),
        "mean_orders_per_sec": round(float(np.mean(orders_per_sec)), 1),
        "max_peak_memory_mb": round(float(np.max(peak_mems)), 2),
        "per_seed": seed_records,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "benchmarks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_stress_suite(
    results_dir: Path = Path("results"),
    config_path: Path = Path("config/default.yaml"),
    scenarios_path: Path = Path("config/scenarios.yaml"),
    num_clients: int | None = None,
    trading_days: int | None = None,
) -> dict[str, Any]:
    """Run all 10 stress scenarios and record breach counts, cure times, and margins."""
    cfg = load_sim_config(config_path)
    scenarios = load_scenarios(scenarios_path)
    records: list[dict[str, Any]] = []

    for sid, sc in scenarios.items():
        res = run_simulation(
            cfg,
            seed=cfg.seed,
            scenario=sc,
            num_clients=num_clients,
            trading_days=trading_days,
            track_memory=False,
        )
        records.append(
            {
                "scenario_id": sid,
                "name": sc.name,
                "active_hard_breaches": res.active_hard_breaches,
                "unsuitable_trades": res.unsuitable_trades,
                "passive_breach_events": res.passive_breach_events,
                "eod_hard_breach_count": res.eod_hard_breach_count,
                "max_passive_cure_days": res.max_passive_cure_days,
                "min_margin_to_limit": round(res.min_margin_to_limit, 6),
                "safe_hold_count": res.safe_hold_count,
                "rejected_count": res.rejected_count,
                "repaired_count": res.repaired_count,
                "wall_time_s": round(res.wall_time_s, 3),
                "audit_head_hash": res.audit_head_hash,
            }
        )

    payload: dict[str, Any] = {
        "seed": cfg.seed,
        "config_hash": cfg.config_hash,
        "total_active_hard_breaches": sum(r["active_hard_breaches"] for r in records),
        "total_unsuitable_trades": sum(r["unsuitable_trades"] for r in records),
        "scenarios": records,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "stress.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablation_study(
    results_dir: Path = Path("results"),
    config_path: Path = Path("config/default.yaml"),
    num_clients: int | None = None,
    trading_days: int | None = None,
) -> dict[str, Any]:
    """Compare gated simulation vs gate-disabled naive agents (proving gate necessity)."""
    cfg = load_sim_config(config_path)
    gated = run_simulation(
        cfg,
        seed=cfg.seed,
        gate_enabled=True,
        num_clients=num_clients,
        trading_days=trading_days,
        track_memory=False,
    )
    ungated = run_simulation(
        cfg,
        seed=cfg.seed,
        gate_enabled=False,
        num_clients=num_clients,
        trading_days=trading_days,
        track_memory=False,
    )
    payload: dict[str, Any] = {
        "seed": cfg.seed,
        "config_hash": cfg.config_hash,
        "gated": {
            "active_hard_breaches": gated.active_hard_breaches,
            "unsuitable_trades": gated.unsuitable_trades,
            "eod_hard_breach_count": gated.eod_hard_breach_count,
            "total_fills": gated.total_fills,
            "mean_sharpe": round(float(np.mean([c.sharpe for c in gated.client_metrics])), 4),
        },
        "ungated_ablation": {
            "active_hard_breaches": ungated.active_hard_breaches,
            "unsuitable_trades": ungated.unsuitable_trades,
            "eod_hard_breach_count": ungated.eod_hard_breach_count,
            "total_fills": ungated.total_fills,
            "mean_sharpe": round(float(np.mean([c.sharpe for c in ungated.client_metrics])), 4),
        },
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "ablation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
