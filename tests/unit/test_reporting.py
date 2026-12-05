"""Unit tests for reporting metrics, HTML report generation, and submission numbers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typer.testing import CliRunner

from pms.cli import app
from pms.engine import load_sim_config, run_simulation
from pms.engine.orchestrator import _summary_dict, write_per_client_csv
from pms.reporting import (
    bootstrap_mean_ci,
    compute_client_metrics,
    generate_html_report,
    render_submission_markdown,
)


def test_metrics_edge_cases_and_bootstrap() -> None:
    cm = compute_client_metrics(
        client_id="C1",
        risk_class="BALANCED",
        is_edge_profile=False,
        nav_series=np.array([1000.0]),
        flows_series=np.array([0.0]),
        bench_returns=np.array([0.001]),
        var95_forecasts=np.array([]),
        total_traded_notional=0.0,
        total_costs=0.0,
        days_in_band=1,
        total_days=1,
    )
    assert cm.total_return == 0.0
    assert cm.tracking_error == 0.0
    assert cm.var95_exceedance_rate == 0.0

    assert bootstrap_mean_ci([]) == (0.0, 0.0, 0.0)
    assert bootstrap_mean_ci([1.5]) == (1.5, 1.5, 1.5)
    m, lo, hi = bootstrap_mean_ci([1.0, 2.0, 3.0], seed=10, n_boot=200)
    assert lo <= m <= hi


def test_html_report_self_contained_and_submission_render(tmp_path: Path) -> None:
    cfg = load_sim_config()
    audit_p = tmp_path / "audit.jsonl"
    res = run_simulation(cfg, seed=42, num_clients=5, trading_days=25, audit_path=audit_p)
    summary = _summary_dict(res, cfg.config_hash)
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    write_per_client_csv(res, tmp_path / "per_client.csv")

    (tmp_path / "benchmarks.json").write_text(
        json.dumps(
            {
                "num_seeds": 20,
                "total_active_hard_breaches": 0,
                "sharpe_bootstrap_ci95": {"mean": 1.1, "ci_low": 0.9, "ci_high": 1.3},
                "max_drawdown_bootstrap_ci95": {"mean": 0.08, "ci_low": 0.06, "ci_high": 0.10},
                "baseline_mean_sharpe": {"buy_and_hold": 0.8, "static_60_40": 0.9},
                "gate_latency_p99_mean_ms": 0.5,
                "max_peak_memory_mb": 120.0,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "stress.json").write_text(
        json.dumps(
            {
                "total_active_hard_breaches": 0,
                "scenarios": [
                    {
                        "scenario_id": "equity_crash",
                        "name": "Equity crash",
                        "active_hard_breaches": 0,
                        "unsuitable_trades": 0,
                        "eod_hard_breach_count": 0,
                        "max_passive_cure_days": 0,
                        "min_margin_to_limit": 0.02,
                        "safe_hold_count": 0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "ablation.json").write_text(
        json.dumps(
            {
                "gated": {
                    "active_hard_breaches": 0,
                    "unsuitable_trades": 0,
                    "eod_hard_breach_count": 0,
                    "total_fills": 100,
                    "mean_sharpe": 1.1,
                },
                "ungated_ablation": {
                    "active_hard_breaches": 50,
                    "unsuitable_trades": 25,
                    "eod_hard_breach_count": 10,
                    "total_fills": 150,
                    "mean_sharpe": 0.7,
                },
            }
        ),
        encoding="utf-8",
    )

    html_path = generate_html_report(tmp_path)
    content = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in content
    assert "http://" not in content and "https://" not in content
    assert "VERIFIED VALID" in content

    sub_copy = tmp_path / "SUBMISSION.md"
    sub_copy.write_text(Path("SUBMISSION.md").read_text(encoding="utf-8"), encoding="utf-8")
    rendered = render_submission_markdown(tmp_path, sub_copy)
    assert "Mean Sharpe `1.10`" in rendered

    runner = CliRunner()
    r = runner.invoke(app, ["report", "--out-dir", str(tmp_path)])
    assert r.exit_code == 0
