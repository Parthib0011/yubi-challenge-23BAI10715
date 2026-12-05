"""Self-contained offline HTML benchmark & compliance report generator."""

from __future__ import annotations

import base64
import csv
import html
import io
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from pms.ledger.audit import verify_audit_file


def _fig_to_base64(fig: Figure) -> str:
    matplotlib.use("Agg")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _chart_equity_curves(summary: dict[str, Any]) -> str:
    matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    eq = summary.get("equity_curve_mean", [])
    days = list(range(len(eq)))
    if eq:
        ax.plot(
            days,
            eq,
            label="PMS Gated Portfolio (50-Acct Mean)",
            linewidth=2.2,
            color="#0f766e",
        )
    baselines = summary.get("baseline_curves", {})
    colors = {
        "buy_and_hold": "#1d4ed8",
        "equal_weight_monthly": "#d97706",
        "static_60_40": "#6b7280",
    }
    for name, curve in baselines.items():
        ax.plot(
            list(range(len(curve))),
            curve,
            label=name.replace("_", " ").title(),
            linestyle="--",
            linewidth=1.5,
            color=colors.get(name, "#475569"),
        )
    ax.set_title("Normalized Portfolio Wealth vs Baselines (504 Trading Days)")
    ax.set_xlabel("Trading Day")
    ax.set_ylabel("Normalized Wealth (Start = 1.00)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    return _fig_to_base64(fig)


def _chart_gate_funnel(summary: dict[str, Any]) -> str:
    matplotlib.use("Agg")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.3))
    stages = ["Proposed", "Approved", "Repaired", "Rejected"]
    counts = [
        int(summary.get("proposed_count", 0)),
        int(summary.get("approved_count", 0)),
        int(summary.get("repaired_count", 0)),
        int(summary.get("rejected_count", 0)),
    ]
    ax1.bar(stages, counts, color=["#334155", "#0f766e", "#d97706", "#dc2626"])
    ax1.set_title("Compliance Gate Order Funnel")
    ax1.set_ylabel("Order Count")
    ax1.grid(axis="y", alpha=0.25)

    rej_map: dict[str, int] = summary.get("rejected_by_rule", {})
    if rej_map:
        rules_sorted = sorted(rej_map.items(), key=lambda x: -x[1])[:8]
        ax2.barh(
            [r[0] for r in reversed(rules_sorted)],
            [r[1] for r in reversed(rules_sorted)],
            color="#dc2626",
        )
    else:
        ax2.text(0.5, 0.5, "No Rejections", ha="center", va="center")
    ax2.set_title("Rejections by Rule ID")
    ax2.set_xlabel("Rejected Orders")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _fig_to_base64(fig)


def _chart_stress_margins(stress: dict[str, Any] | None) -> str:
    matplotlib.use("Agg")
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    scenarios = stress.get("scenarios", []) if stress else []
    if scenarios:
        names = [s["scenario_id"] for s in scenarios]
        margins = [float(s["min_margin_to_limit"]) * 100.0 for s in scenarios]
        colors = ["#0f766e" if m >= 0 else "#dc2626" for m in margins]
        ax.barh(names, margins, color=colors)
        ax.axvline(0.0, color="#0f172a", linewidth=1.0, linestyle="--")
        ax.set_xlabel("Minimum Margin to Hard Limit (% pts; >= 0 means compliant)")
        ax.set_title("Stress Scenario Minimum Margin-to-Limit")
        ax.grid(axis="x", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "Run `make stress` to populate stress scenario chart", ha="center")
        ax.set_axis_off()
    return _fig_to_base64(fig)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def _load_per_client_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_client_audit_snippets(
    audit_path: Path, max_per_client: int = 12
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    if not audit_path.exists():
        return out
    with audit_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cid = rec.get("client_id")
            if cid is None:
                continue
            bucket = out.setdefault(str(cid), [])
            if len(bucket) < max_per_client and rec.get("event_type") in (
                "GATE_DECISION",
                "SAFE_HOLD",
                "BREACH_ALERT",
                "FILL",
            ):
                bucket.append(
                    {
                        "day": rec["day"],
                        "event": rec["event_type"],
                        "payload": rec["payload"],
                    }
                )
    return out


def generate_html_report(results_dir: Path = Path("results")) -> Path:
    """Build self-contained results/report.html with embedded charts and sortable drill-down."""
    summary = _load_json_if_exists(results_dir / "summary.json")
    if summary is None:
        raise FileNotFoundError(f"Missing {results_dir / 'summary.json'}; run simulation first.")
    benchmarks = _load_json_if_exists(results_dir / "benchmarks.json")
    stress = _load_json_if_exists(results_dir / "stress.json")
    ablation = _load_json_if_exists(results_dir / "ablation.json")
    clients_rows = _load_per_client_csv(results_dir / "per_client.csv")

    audit_path = results_dir / "audit.jsonl"
    audit_ok, audit_head, audit_count = verify_audit_file(audit_path)
    audit_snippets = _load_client_audit_snippets(audit_path)

    img_equity = _chart_equity_curves(summary)
    img_funnel = _chart_gate_funnel(summary)
    img_stress = _chart_stress_margins(stress)

    seeds_covered = (
        f"Sample seed {summary['seed']} + {benchmarks['num_seeds']} sweep seeds"
        if benchmarks
        else f"Sample seed {summary['seed']}"
    )

    client_table_rows = []
    for r in clients_rows:
        cid = html.escape(r["client_id"])
        prof = "EDGE" if r["is_edge_profile"] == "True" else "STD"
        client_table_rows.append(
            f"<tr onclick=\"showClient('{cid}')\" style='cursor:pointer'>"
            f"<td><strong>{cid}</strong></td>"
            f"<td>{html.escape(r['risk_class'])}</td>"
            f"<td>{prof}</td>"
            f"<td>{float(r['total_return']) * 100:.2f}%</td>"
            f"<td>{float(r['annualised_vol']) * 100:.2f}%</td>"
            f"<td>{float(r['sharpe']):.2f}</td>"
            f"<td>{float(r['max_drawdown']) * 100:.2f}%</td>"
            f"<td>{float(r['turnover']):.2f}x</td>"
            f"<td>{float(r['cost_drag']) * 100:.3f}%</td>"
            f"<td>{float(r['time_in_band_pct']):.1f}%</td>"
            "</tr>"
        )

    stress_rows_html = ""
    if stress:
        for s in stress["scenarios"]:
            stress_rows_html += (
                "<tr>"
                f"<td>{html.escape(s['scenario_id'])}</td>"
                f"<td>{html.escape(s['name'])}</td>"
                f"<td>{s['active_hard_breaches']}</td>"
                f"<td>{s['unsuitable_trades']}</td>"
                f"<td>{s['eod_hard_breach_count']}</td>"
                f"<td>{s['max_passive_cure_days']}d</td>"
                f"<td>{float(s['min_margin_to_limit']) * 100:.2f}%</td>"
                f"<td>{s['safe_hold_count']}</td>"
                "</tr>"
            )
    else:
        stress_rows_html = (
            "<tr><td colspan='8'>Run <code>make stress</code> to generate stress results.</td></tr>"
        )

    ablation_html = ""
    if ablation:
        g = ablation["gated"]
        u = ablation["ungated_ablation"]
        ablation_html = (
            "<table><tr><th>Mode</th><th>Active Hard Breaches</th><th>Unsuitable Trades</th>"
            "<th>EOD Breaches</th><th>Total Fills</th><th>Mean Sharpe</th></tr>"
            f"<tr><td>Gated (Production)</td><td>{g['active_hard_breaches']}</td>"
            f"<td>{g['unsuitable_trades']}</td><td>{g['eod_hard_breach_count']}</td>"
            f"<td>{g['total_fills']}</td><td>{g['mean_sharpe']:.2f}</td></tr>"
            f"<tr><td>Gate Disabled (Ablation)</td><td>{u['active_hard_breaches']}</td>"
            f"<td>{u['unsuitable_trades']}</td><td>{u['eod_hard_breach_count']}</td>"
            f"<td>{u['total_fills']}</td><td>{u['mean_sharpe']:.2f}</td></tr></table>"
        )
    else:
        ablation_html = "<p>Run <code>make ablation</code> to populate ablation comparison.</p>"

    audit_badge = "VERIFIED VALID" if audit_ok else f"INVALID ({html.escape(audit_head)})"
    audit_json_escaped = json.dumps(audit_snippets).replace("</", "<\\/")

    css = (
        "body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; "
        "margin: 24px auto; max-width: 1180px; color: #0f172a; background: #f8fafc; }\n"
        "h1, h2 { color: #0f172a; margin-top: 28px; }\n"
        ".grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); "
        "gap: 12px; margin: 16px 0; }\n"
        ".card { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; "
        "padding: 14px; }\n"
        ".card .lbl { font-size: 12px; color: #475569; text-transform: uppercase; }\n"
        ".card .val { font-size: 24px; font-weight: 700; margin-top: 4px; color: #0f766e; }\n"
        ".panel { background: #fff; border: 1px solid #cbd5e1; border-radius: 8px; "
        "padding: 16px; margin-bottom: 18px; overflow-x: auto; }\n"
        "table { border-collapse: collapse; width: 100%; font-size: 13px; }\n"
        "th, td { border-bottom: 1px solid #e2e8f0; padding: 7px 9px; text-align: left; }\n"
        "th { background: #f1f5f9; cursor: pointer; user-select: none; }\n"
        "tr:hover { background: #f8fafc; }\n"
        "img { max-width: 100%; height: auto; }\n"
        "pre { background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; "
        "font-size: 12px; max-height: 280px; overflow: auto; }\n"
        "code { background: #e2e8f0; padding: 2px 5px; border-radius: 4px; font-size: 12px; }"
    )

    js = (
        f"const AUDIT_DATA = {audit_json_escaped};\n"
        "function showClient(cid) {\n"
        "  document.getElementById('selectedClient').textContent = cid;\n"
        "  const items = AUDIT_DATA[cid] || [];\n"
        "  document.getElementById('drilldown').textContent = items.length\n"
        "    ? JSON.stringify(items, null, 2) : 'No gate/fill alerts recorded.';\n"
        "}\n"
        "let sortDir = {};\n"
        "function sortTable(col) {\n"
        "  const tbl = document.getElementById('clientsTable');\n"
        "  const tbody = tbl.tBodies[0];\n"
        "  const rows = Array.from(tbody.rows);\n"
        "  const asc = !sortDir[col];\n"
        "  sortDir[col] = asc;\n"
        "  rows.sort((a, b) => {\n"
        "    const ta = a.cells[col].innerText.replace(/[%x]/g, '');\n"
        "    const tb = b.cells[col].innerText.replace(/[%x]/g, '');\n"
        "    const na = parseFloat(ta), nb = parseFloat(tb);\n"
        "    if (!isNaN(na) && !isNaN(nb)) return asc ? na - nb : nb - na;\n"
        "    return asc ? ta.localeCompare(tb) : tb.localeCompare(ta);\n"
        "  });\n"
        "  rows.forEach(r => tbody.appendChild(r));\n"
        "}"
    )

    cfg_hash = html.escape(str(summary["config_hash"]))
    res_inr = html.escape(str(summary["conservation_max_residual"]))
    head_hash = html.escape(str(summary["audit_head_hash"]))
    rows_joined = "".join(client_table_rows)

    html_doc = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        "<title>PMS Compliance &amp; Benchmark Report</title>\n"
        f"<style>\n{css}\n</style>\n</head>\n<body>\n"
        "<h1>Autonomous Portfolio Management System &mdash; "
        "Compliance &amp; Benchmark Report</h1>\n"
        f"<p>Coverage: <strong>{html.escape(seeds_covered)}</strong> &bull; "
        f"Horizon: <strong>{summary['trading_days']} trading days</strong> &bull; "
        f"Accounts: <strong>{summary['num_clients']}</strong> &bull; "
        f"Config Hash: <code>{cfg_hash}</code></p>\n"
        "<div class=\"grid\">\n"
        "  <div class=\"card\"><div class=\"lbl\">Active Hard Breaches</div>"
        f"<div class=\"val\">{summary['active_hard_breaches']}</div></div>\n"
        "  <div class=\"card\"><div class=\"lbl\">Unsuitable Trades</div>"
        f"<div class=\"val\">{summary['unsuitable_trades']}</div></div>\n"
        "  <div class=\"card\"><div class=\"lbl\">EOD Hard Breaches</div>"
        f"<div class=\"val\">{summary['eod_hard_breach_count']}</div></div>\n"
        "  <div class=\"card\"><div class=\"lbl\">Gate p99 Latency</div>"
        f"<div class=\"val\">{summary['gate_latency_p99_ms']:.3f} ms</div></div>\n"
        "  <div class=\"card\"><div class=\"lbl\">Sim Wall Time</div>"
        f"<div class=\"val\">{summary['wall_time_s']:.2f} s</div></div>\n"
        "  <div class=\"card\"><div class=\"lbl\">Ledger Residual</div>"
        f"<div class=\"val\">{res_inr} INR</div></div>\n"
        "</div>\n"
        "<h2>1. Equity Curves vs Baselines</h2>\n"
        f"<div class=\"panel\"><img src=\"data:image/png;base64,{img_equity}\" "
        "alt=\"Equity curves\"></div>\n"
        "<h2>2. Compliance Gate Funnel</h2>\n"
        f"<div class=\"panel\"><img src=\"data:image/png;base64,{img_funnel}\" "
        "alt=\"Gate funnel\"></div>\n"
        "<h2>3. Stress Scenario Outcomes &amp; Ablation Proof</h2>\n"
        f"<div class=\"panel\"><img src=\"data:image/png;base64,{img_stress}\" "
        "alt=\"Stress margins\">\n"
        "<table><tr><th>ID</th><th>Scenario</th><th>Active Breaches</th>"
        "<th>Unsuitable</th><th>EOD Breaches</th><th>Max Cure</th>"
        f"<th>Min Margin</th><th>SAFE_HOLDs</th></tr>{stress_rows_html}</table>\n"
        f"<h3>Gate-Off Ablation</h3>{ablation_html}</div>\n"
        "<h2>4. Per-Client Performance &amp; Compliance "
        "(Click Column to Sort, Click Row to Drill Down)</h2>\n"
        "<div class=\"panel\"><table id=\"clientsTable\"><thead><tr>"
        "<th onclick=\"sortTable(0)\">Client</th>"
        "<th onclick=\"sortTable(1)\">Risk Class</th>"
        "<th onclick=\"sortTable(2)\">Profile</th>"
        "<th onclick=\"sortTable(3)\">Return</th>"
        "<th onclick=\"sortTable(4)\">Ann Vol</th>"
        "<th onclick=\"sortTable(5)\">Sharpe</th>"
        "<th onclick=\"sortTable(6)\">Max DD</th>"
        "<th onclick=\"sortTable(7)\">Turnover</th>"
        "<th onclick=\"sortTable(8)\">Cost Drag</th>"
        "<th onclick=\"sortTable(9)\">Time in Band</th>"
        f"</tr></thead><tbody>{rows_joined}</tbody></table>\n"
        "<h3>Client Decision Log Drill-Down "
        "(<span id=\"selectedClient\">Click a client row above</span>)</h3>\n"
        "<pre id=\"drilldown\">No client selected.</pre></div>\n"
        "<h2>5. Tamper-Evident Audit Chain Status</h2>\n"
        f"<div class=\"panel\"><p>Status: <strong>{audit_badge}</strong> &bull; "
        f"Records: <strong>{audit_count}</strong> &bull; "
        f"Head Hash: <code>{head_hash}</code></p></div>\n"
        f"<script>\n{js}\n</script>\n</body>\n</html>\n"
    )
    out_path = results_dir / "report.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path
