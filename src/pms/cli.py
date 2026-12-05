"""Command-line interface for PMS."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from pms.engine import (
    load_sim_config,
    run_ablation_study,
    run_benchmark_sweep,
    run_sample_profile,
    run_simulation,
    run_stress_suite,
    verify_replay_determinism,
)
from pms.ledger.audit import verify_audit_file
from pms.reporting import generate_html_report, render_submission_markdown

app = typer.Typer(name="pms", help="Autonomous Multi-Agent Portfolio Management System.")
console = Console()


@app.command()
def version() -> None:
    """Print package version."""
    typer.echo("pms 1.0.0")


@app.command()
def run(
    profile: str = typer.Option("sample", help="Run profile name."),
    seed: int | None = typer.Option(None, help="Override random seed."),
    scenario: Path | None = typer.Option(None, help="Optional scenario YAML path."),
    out_dir: Path = typer.Option(Path("results"), help="Output results directory."),
) -> None:
    """Run full 50-account x 504-day simulation and save artifacts."""
    summary = run_sample_profile(results_dir=out_dir, seed=seed, scenario_path=scenario)
    generate_html_report(results_dir=out_dir)
    table = Table(title=f"PMS Run Summary (profile={profile}, seed={summary['seed']})")
    table.add_column("Metric")
    table.add_column("Value")
    for key in (
        "active_hard_breaches",
        "unsuitable_trades",
        "eod_hard_breach_count",
        "proposed_count",
        "approved_count",
        "repaired_count",
        "rejected_count",
        "total_fills",
        "gate_latency_p99_ms",
        "wall_time_s",
        "audit_head_hash",
    ):
        table.add_row(key, str(summary[key]))
    console.print(table)


@app.command()
def quick() -> None:
    """Run a fast 10-client x 63-day sanity simulation."""
    cfg = load_sim_config()
    res = run_simulation(cfg, seed=cfg.seed, num_clients=10, trading_days=63)
    typer.echo(
        f"quick: active_breaches={res.active_hard_breaches} unsuitable={res.unsuitable_trades} "
        f"fills={res.total_fills} wall={res.wall_time_s:.2f}s"
    )


@app.command()
def stress(out_dir: Path = typer.Option(Path("results"), help="Output directory.")) -> None:
    """Run all 10 stress scenarios and save results/stress.json."""
    out = run_stress_suite(results_dir=out_dir)
    typer.echo(
        f"stress: scenarios={len(out['scenarios'])} "
        f"active_breaches={out['total_active_hard_breaches']} "
        f"unsuitable={out['total_unsuitable_trades']}"
    )


@app.command()
def ablation(out_dir: Path = typer.Option(Path("results"), help="Output directory.")) -> None:
    """Run gate-on vs gate-off ablation study and save results/ablation.json."""
    out = run_ablation_study(results_dir=out_dir)
    typer.echo(
        f"ablation: gated_breaches={out['gated']['active_hard_breaches']} "
        f"ungated_breaches={out['ungated_ablation']['active_hard_breaches']} "
        f"ungated_unsuitable={out['ungated_ablation']['unsuitable_trades']}"
    )


@app.command()
def bench(out_dir: Path = typer.Option(Path("results"), help="Output directory.")) -> None:
    """Run >=20 unseen seed benchmark sweep and save results/benchmarks.json."""
    out = run_benchmark_sweep(results_dir=out_dir)
    typer.echo(
        f"bench: seeds={out['num_seeds']} active_breaches={out['total_active_hard_breaches']} "
        f"unsuitable={out['total_unsuitable_trades']} p99={out['gate_latency_p99_mean_ms']:.3f}ms"
    )


@app.command()
def report(
    out_dir: Path = typer.Option(Path("results"), help="Results directory."),
    update_submission: bool = typer.Option(
        False, help="Also populate SUBMISSION.md from results/*.json."
    ),
) -> None:
    """Generate self-contained results/report.html (and optionally update SUBMISSION.md)."""
    html_path = generate_html_report(results_dir=out_dir)
    typer.echo(f"Generated {html_path}")
    if update_submission:
        render_submission_markdown(results_dir=out_dir)
        typer.echo("Updated SUBMISSION.md from results/*.json")


@app.command()
def replay(seed: int = typer.Option(42, help="Seed to replay deterministically.")) -> None:
    """Verify deterministic replay yields identical audit head hash (INV-05)."""
    rep = verify_replay_determinism(seed=seed)
    if not rep.identical:
        typer.echo(f"MISMATCH: {rep.head_hash_run1} != {rep.head_hash_run2}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"REPLAY OK: seed={rep.seed} head_hash={rep.head_hash_run1}")


@app.command("verify-audit")
def verify_audit(
    path: Path = typer.Argument(Path("results/audit.jsonl"), help="Path to audit JSONL file."),
) -> None:
    """Verify hash-chain integrity of an audit log file (INV-07)."""
    ok, msg_or_hash, count = verify_audit_file(path)
    if not ok:
        typer.echo(f"INVALID ({count} records checked): {msg_or_hash}", err=True)
        raise typer.Exit(code=1)
    typer.echo(f"VALID ({count} records): head_hash={msg_or_hash}")


if __name__ == "__main__":
    app()
