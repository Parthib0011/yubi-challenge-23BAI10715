"""Populates SUBMISSION.md numeric sections directly from results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required results artifact missing: {path}")
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def render_submission_markdown(
    results_dir: Path = Path("results"),
    template_path: Path = Path("SUBMISSION.md"),
) -> str:
    """Populate benchmark metrics section in SUBMISSION.md strictly from results/*.json."""
    summary = _load_json(results_dir / "summary.json")
    bench = _load_json(results_dir / "benchmarks.json")
    stress = _load_json(results_dir / "stress.json")
    ablation = _load_json(results_dir / "ablation.json")

    sh_ci = bench["sharpe_bootstrap_ci95"]
    dd_ci = bench["max_drawdown_bootstrap_ci95"]
    g = ablation["gated"]
    u = ablation["ungated_ablation"]

    n_seeds = bench["num_seeds"]
    n_scen = len(stress["scenarios"])
    metrics_block = (
        f"Across the 50-account, {summary['trading_days']}-day sample run "
        f"(seed {summary['seed']}), {n_seeds} unseen seeds, and {n_scen} stress scenarios:\n"
        f"- **Compliance**: `{summary['active_hard_breaches']}` active breaches, "
        f"`{summary['unsuitable_trades']}` unsuitable trades, `{summary['eod_hard_breach_count']}` "
        f"EOD hard breaches (`{bench['total_active_hard_breaches']}` sweep / "
        f"`{stress['total_active_hard_breaches']}` stress).\n"
        f"- **Ablation**: Ungated run yields `{u['active_hard_breaches']}` breaches and "
        f"`{u['unsuitable_trades']}` unsuitable trades vs `{g['active_hard_breaches']}` / "
        f"`{g['unsuitable_trades']}` gated.\n"
        f"- **Funnel & Ledger**: {summary['proposed_count']} proposed -> "
        f"{summary['approved_count']} approved, {summary['repaired_count']} repaired, "
        f"{summary['rejected_count']} rejected; residual "
        f"`{summary['conservation_max_residual']}` INR.\n"
        f"- **Return ({n_seeds}-seed 95% CI)**: Mean Sharpe `{sh_ci['mean']:.2f}` "
        f"([{sh_ci['ci_low']:.2f}, {sh_ci['ci_high']:.2f}]) vs buy-and-hold "
        f"`{bench['baseline_mean_sharpe']['buy_and_hold']:.2f}` and 60/40 "
        f"`{bench['baseline_mean_sharpe']['static_60_40']:.2f}`; Max DD "
        f"`{dd_ci['mean'] * 100:.1f}%` "
        f"([{dd_ci['ci_low'] * 100:.1f}%, {dd_ci['ci_high'] * 100:.1f}%]).\n"
        f"- **Performance**: Gate p99 `{bench['gate_latency_p99_mean_ms']:.3f} ms`, "
        f"sim `{summary['wall_time_s']:.2f} s` ({summary['orders_per_sec']:.0f} ord/s), "
        f"peak RAM `{bench['max_peak_memory_mb']:.1f} MB`."
    )

    text = template_path.read_text(encoding="utf-8")
    pattern = r"(<!-- BENCHMARK_METRICS_START -->).*?(<!-- BENCHMARK_METRICS_END -->)"
    replacement = f"\\1\n{metrics_block}\n\\2"
    updated, count = re.subn(pattern, replacement, text, flags=re.DOTALL)
    if count != 1:
        raise ValueError("SUBMISSION.md missing BENCHMARK_METRICS_START/END markers")
    template_path.write_text(updated, encoding="utf-8")
    return updated
