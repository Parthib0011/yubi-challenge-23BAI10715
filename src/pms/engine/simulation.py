"""End-to-end 50-account x 504-day simulation engine with baselines and telemetry."""

from __future__ import annotations

import ctypes
import hashlib
import os
import time
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import yaml
from numpy.typing import NDArray

from pms.agents import ExecutionAgent, SupervisorAgent
from pms.clients import downgrade_risk_class, generate_clients, load_rules_config
from pms.compliance import ComplianceGate, ComplianceMonitor
from pms.domain.enums import AssetClass, AuditEventType
from pms.domain.models import ClientProfile, Instrument
from pms.domain.money import ZERO, round_cash
from pms.ledger import AuditLog, DoubleEntryLedger
from pms.market import (
    MarketSimulator,
    SimulatedMarket,
    StressScenario,
    build_instrument_universe,
    is_year_boundary,
)
from pms.portfolio import FeeSchedule, ledoit_wolf_covariance
from pms.reporting.metrics import ClientMetrics, compute_client_metrics


@dataclass(frozen=True)
class SimConfig:
    """Simulation configuration loaded from config/default.yaml."""

    seed: int
    trading_days: int
    num_clients: int
    num_instruments: int
    rebalance_frequency_days: int
    drift_threshold_pct: float
    lookback_days: int
    agent_timeout_ms: int
    initial_market_warmup_days: int
    fee_schedule: FeeSchedule
    risk_parity_blend: float
    optimizer_max_iter: int
    sweep_seeds: tuple[int, ...]
    config_hash: str


def _get_peak_rss_mb() -> float:
    """Read OS process peak working set / RSS in MB with zero runtime hook overhead."""
    if os.name == "nt":
        class _ProcessMemoryCounters(ctypes.Structure):
            _fields_: ClassVar[list[tuple[str, Any]]] = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        handle = kernel32.GetCurrentProcess()
        get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
        if get_mem is None:
            get_mem = ctypes.windll.psapi.GetProcessMemoryInfo
        get_mem.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        get_mem.restype = ctypes.c_int
        if get_mem(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0
    import resource as res_mod

    getrusage_fn = getattr(res_mod, "getrusage", None)
    ru_self = getattr(res_mod, "RUSAGE_SELF", 0)
    if callable(getrusage_fn):
        usage = getrusage_fn(ru_self)
        return float(getattr(usage, "ru_maxrss", 0)) / 1024.0
    return 0.0


def load_sim_config(path: Path = Path("config/default.yaml")) -> SimConfig:
    """Load SimConfig and compute SHA-256 config hash for reproducibility tracking."""
    text = path.read_text(encoding="utf-8")
    raw: dict[str, Any] = yaml.safe_load(text)
    fees = raw["fees"]
    opt = raw["optimizer"]
    return SimConfig(
        seed=int(raw["seed"]),
        trading_days=int(raw["trading_days"]),
        num_clients=int(raw["num_clients"]),
        num_instruments=int(raw["num_instruments"]),
        rebalance_frequency_days=int(raw["rebalance_frequency_days"]),
        drift_threshold_pct=float(raw["drift_threshold_pct"]),
        lookback_days=int(raw["lookback_days"]),
        agent_timeout_ms=int(raw["agent_timeout_ms"]),
        initial_market_warmup_days=int(raw["initial_market_warmup_days"]),
        fee_schedule=FeeSchedule(
            brokerage_bps=float(fees["brokerage_bps"]),
            statutory_bps=float(fees["statutory_bps"]),
            impact_coeff=float(fees["impact_coeff"]),
        ),
        risk_parity_blend=float(opt["risk_parity_blend"]),
        optimizer_max_iter=int(opt["max_iter"]),
        sweep_seeds=tuple(int(s) for s in raw["sweep_seeds"]),
        config_hash=hashlib.sha256(text.encode()).hexdigest()[:16],
    )


@dataclass
class SimulationResult:
    """Full output of a single simulation run."""

    seed: int
    scenario_id: str
    gate_enabled: bool
    trading_days: int
    num_clients: int
    active_hard_breaches: int
    unsuitable_trades: int
    passive_breach_events: int
    eod_hard_breach_count: int
    max_passive_cure_days: int
    min_margin_to_limit: float
    safe_hold_count: int
    proposed_count: int
    approved_count: int
    repaired_count: int
    rejected_count: int
    rejected_by_rule: dict[str, int]
    repaired_by_rule: dict[str, int]
    total_fills: int
    gate_latency_p50_ms: float
    gate_latency_p95_ms: float
    gate_latency_p99_ms: float
    wall_time_s: float
    orders_per_sec: float
    peak_memory_mb: float
    audit_head_hash: str
    conservation_max_residual: str
    client_metrics: tuple[ClientMetrics, ...]
    baseline_sharpe: dict[str, float]
    baseline_max_drawdown: dict[str, float]
    baseline_total_return: dict[str, float]
    equity_curve_mean: tuple[float, ...]
    baseline_curves: dict[str, tuple[float, ...]]
    audit_log: AuditLog


def _compute_baseline_metrics(
    clients: tuple[ClientProfile, ...],
    instruments: tuple[Instrument, ...],
    market_sim: SimulatedMarket,
    trading_days: int,
) -> tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, tuple[float, ...]]]:
    """Compute buy_and_hold, equal_weight_monthly, and static_60_40 baseline portfolios."""
    warmup = market_sim.warmup_days
    rets = market_sim.returns_matrix[warmup : warmup + trading_days]  # shape (T, N)
    n_inst = len(instruments)

    ac_indices: dict[AssetClass, list[int]] = {}
    for idx, inst in enumerate(instruments):
        ac_indices.setdefault(inst.asset_class, []).append(idx)

    # 1. Buy and hold client benchmark_mix from day 0
    bh_sharpes: list[float] = []
    bh_dds: list[float] = []
    bh_rets: list[float] = []
    bh_curves = np.zeros(trading_days + 1, dtype=np.float64)

    # 2. Equal weight across eligible instruments monthly
    ew_w = np.full(n_inst, 1.0 / float(n_inst), dtype=np.float64)
    ew_port_rets = rets @ ew_w

    # 3. Static 60/40 mix
    w60_40 = np.zeros(n_inst, dtype=np.float64)
    lc = ac_indices.get(AssetClass.LARGE_CAP_EQUITY, [])
    gb = ac_indices.get(AssetClass.GOVT_BOND, [])
    for i in lc:
        w60_40[i] = 0.60 / float(max(1, len(lc)))
    for i in gb:
        w60_40[i] = 0.40 / float(max(1, len(gb)))
    s60_rets = rets @ w60_40

    for c in clients:
        w = np.zeros(n_inst, dtype=np.float64)
        for ac, bw in c.benchmark_mix.items():
            idxs = ac_indices.get(ac, [])
            if idxs:
                for i in idxs:
                    w[i] = bw / float(len(idxs))
        if np.sum(w) > 0:
            w = w / np.sum(w)
        # Drift weights without rebalancing for buy-and-hold
        wealth = np.ones(trading_days + 1, dtype=np.float64)
        cur_w = w.copy()
        c_rets = np.zeros(trading_days, dtype=np.float64)
        for t in range(trading_days):
            r_t = float(cur_w @ rets[t])
            c_rets[t] = r_t
            wealth[t + 1] = wealth[t] * (1.0 + r_t)
            cur_w = cur_w * (1.0 + rets[t])
            s = float(np.sum(cur_w))
            if s > 1e-9:
                cur_w = cur_w / s
        bh_curves += wealth
        bh_rets.append(float(wealth[-1] - 1.0))
        std_d = float(np.std(c_rets, ddof=1)) * float(np.sqrt(252.0))
        bh_sharpes.append(((float(np.mean(c_rets)) - 0.05 / 252.0) * 252.0) / max(std_d, 1e-8))
        peaks = np.maximum.accumulate(wealth)
        bh_dds.append(float(-np.min((wealth - peaks) / np.maximum(peaks, 1e-9))))

    bh_curves /= float(max(1, len(clients)))

    def _stats(r_arr: NDArray[np.float64]) -> tuple[float, float, float, tuple[float, ...]]:
        w = np.concatenate([np.array([1.0]), np.cumprod(1.0 + r_arr)])
        tot = float(w[-1] - 1.0)
        vol = float(np.std(r_arr, ddof=1)) * float(np.sqrt(252.0))
        sh = ((float(np.mean(r_arr)) - 0.05 / 252.0) * 252.0) / max(vol, 1e-8)
        pk = np.maximum.accumulate(w)
        dd = float(-np.min((w - pk) / np.maximum(pk, 1e-9)))
        return sh, dd, tot, tuple(float(x) for x in w)

    ew_sh, ew_dd, ew_tot, ew_curve = _stats(ew_port_rets)
    s60_sh, s60_dd, s60_tot, s60_curve = _stats(s60_rets)

    return (
        {
            "buy_and_hold": float(np.mean(bh_sharpes)),
            "equal_weight_monthly": ew_sh,
            "static_60_40": s60_sh,
        },
        {
            "buy_and_hold": float(np.mean(bh_dds)),
            "equal_weight_monthly": ew_dd,
            "static_60_40": s60_dd,
        },
        {
            "buy_and_hold": float(np.mean(bh_rets)),
            "equal_weight_monthly": ew_tot,
            "static_60_40": s60_tot,
        },
        {
            "buy_and_hold": tuple(float(x) for x in bh_curves),
            "equal_weight_monthly": ew_curve,
            "static_60_40": s60_curve,
        },
    )


def run_simulation(
    config: SimConfig,
    seed: int | None = None,
    scenario: StressScenario | None = None,
    gate_enabled: bool = True,
    rogue_mode: bool = False,
    fault_rate: float = 0.0,
    num_clients: int | None = None,
    trading_days: int | None = None,
    audit_path: Path | None = None,
    track_memory: bool = True,
) -> SimulationResult:
    """Run the full multi-agent portfolio simulation and return complete metrics + audit."""
    use_seed = config.seed if seed is None else seed
    n_clients = config.num_clients if num_clients is None else num_clients
    n_days = config.trading_days if trading_days is None else trading_days

    if scenario is not None:
        if scenario.kind == "rogue_agent":
            rogue_mode = True
        elif scenario.kind == "agent_faults":
            fault_rate = float(scenario.params.get("fault_rate", 0.10))

    if track_memory:
        pass
    t_start = time.perf_counter()

    universe = build_instrument_universe(config.num_instruments)
    rules = load_rules_config()
    clients_tuple = generate_clients(seed=use_seed, count=n_clients, trading_days=n_days)
    clients: dict[str, ClientProfile] = {c.client_id: c for c in clients_tuple}

    market_sim = MarketSimulator(seed=use_seed, instruments=universe).simulate(
        trading_days=n_days,
        warmup_days=config.initial_market_warmup_days,
        scenario=scenario,
    )

    gate = ComplianceGate(universe, rules)
    monitor = ComplianceMonitor(universe, rules)
    executor = ExecutionAgent(universe, gate.token_authority, rules, config.fee_schedule)
    ledger = DoubleEntryLedger()
    audit = AuditLog()

    for c in clients_tuple:
        ledger.open_account(c.client_id, c.initial_capital, day=0)

    supervisor = SupervisorAgent(
        instruments=universe,
        rules=rules,
        gate=gate,
        monitor=monitor,
        executor=executor,
        ledger=ledger,
        audit=audit,
        rebalance_freq_days=config.rebalance_frequency_days,
        drift_threshold_pct=config.drift_threshold_pct,
        agent_timeout_ms=config.agent_timeout_ms,
        gate_enabled=gate_enabled,
        rogue_mode=rogue_mode,
        fault_rate=fault_rate,
        seed=use_seed,
    )

    nav_hist: dict[str, list[float]] = {cid: [] for cid in clients}
    flow_hist: dict[str, list[float]] = {cid: [] for cid in clients}
    var_hist: dict[str, list[float]] = {cid: [] for cid in clients}
    days_in_band: dict[str, int] = {cid: 0 for cid in clients}
    passive_streak: dict[str, int] = {cid: 0 for cid in clients}
    max_cure_days = 0
    min_margin = 1.0
    ablation_breach_events = 0

    last_clean_prices: dict[str, Decimal] = dict(market_sim.get_snapshot(0).prices)
    for k, v in list(last_clean_prices.items()):
        if v <= ZERO:
            last_clean_prices[k] = Decimal("100.00")

    for day in range(n_days + 1):
        if is_year_boundary(day):
            for cid in clients:
                ledger.reset_ytd_costs(cid)

        force_review: set[str] = set()
        if scenario is not None and day == scenario.start_day:
            if scenario.kind == "mass_reprofile_withdrawals":
                wd_pct = float(scenario.params.get("withdrawal_pct", 0.25))
                for idx, cid in enumerate(sorted(clients)):
                    if idx % 2 == 0:
                        old_c = clients[cid]
                        downgraded = downgrade_risk_class(old_c)
                        wd_amt = round_cash(-float(old_c.initial_capital) * wd_pct)
                        sched = tuple(
                            sorted([*downgraded.monthly_flow_schedule, (day + 2, wd_amt)])
                        )
                        clients[cid] = downgraded.model_copy(
                            update={"monthly_flow_schedule": sched}
                        )
                        force_review.add(cid)
                        audit.append(
                            day=day,
                            event_type=AuditEventType.REPROFILE,
                            client_id=cid,
                            payload={
                                "old_risk": old_c.risk_class.value,
                                "new_risk": downgraded.risk_class.value,
                            },
                        )
            elif scenario.kind == "restricted_addition":
                force_review.update(clients.keys())
                restricted_list = sorted(
                    market_sim.get_snapshot(day).restricted_instruments
                )
                audit.append(
                    day=day,
                    event_type=AuditEventType.RESTRICTION_CHANGE,
                    client_id=None,
                    payload={"restricted": restricted_list},
                )

        snap_m = market_sim.get_snapshot(day)
        for inst_id, p_dec in snap_m.prices.items():
            raw_p = snap_m.raw_prices.get(inst_id)
            if (
                p_dec > ZERO
                and (raw_p is None or (np.isfinite(raw_p) and raw_p > 0.0))
                and snap_m.stale_days.get(inst_id, 0) <= rules.max_stale_days
            ):
                last_clean_prices[inst_id] = p_dec
        ret_win = market_sim.get_return_window(day, config.lookback_days)
        cov = ledoit_wolf_covariance(ret_win)

        # Track pre-day flows for TWR calculation
        pre_flows = {
            cid: float(ledger.get_account(cid).cumulative_flows) for cid in clients
        }
        reports = supervisor.step_day(
            day=day,
            clients=clients,
            market=snap_m,
            returns_window=ret_win,
            cov_annual=cov,
            force_review_clients=frozenset(force_review),
        )

        # Compute EOD NAV, VaR95 forecast, margins, and cure durations using clean marks
        for cid, rep in reports.items():
            acct = ledger.get_account(cid)
            nav_d = float(ledger.mark_to_market(cid, last_clean_prices))
            nav_hist[cid].append(nav_d)
            flow_d = float(acct.cumulative_flows) - pre_flows[cid]
            flow_hist[cid].append(flow_d)

            # Portfolio daily VaR95 forecast
            w_vec = np.zeros(len(universe), dtype=np.float64)
            if nav_d > 1.0:
                for i, inst in enumerate(universe):
                    pos = acct.positions.get(inst.instrument_id)
                    if pos and pos.shares > 0:
                        w_vec[i] = (
                            float(pos.shares) * float(last_clean_prices[inst.instrument_id])
                        ) / nav_d
            ann_vol = float(np.sqrt(max(0.0, float(w_vec @ cov @ w_vec))))
            var_hist[cid].append(1.64485 * ann_vol / float(np.sqrt(252.0)))

            if rep.margins_to_limit:
                min_margin = min(min_margin, min(rep.margins_to_limit.values()))
            if not rep.passive_breaches:
                days_in_band[cid] += 1
                passive_streak[cid] = 0
            else:
                passive_streak[cid] += 1
                max_cure_days = max(max_cure_days, passive_streak[cid])
                if not gate_enabled:
                    ablation_breach_events += len(rep.passive_breaches)

    # Verify INV-03 conservation on every account at final day
    max_residual = ZERO
    for cid in clients:
        res = abs(ledger.verify_conservation(cid, last_clean_prices))
        if res > max_residual:
            max_residual = res

    if audit_path is not None:
        audit.write_jsonl(audit_path)

    t_end = time.perf_counter()
    peak_mb = _get_peak_rss_mb() if track_memory else 0.0

    # Per-client metrics & benchmark return series
    warmup = market_sim.warmup_days
    rets_mat = market_sim.returns_matrix[warmup : warmup + n_days]
    ac_indices: dict[AssetClass, list[int]] = {}
    for idx, inst in enumerate(universe):
        ac_indices.setdefault(inst.asset_class, []).append(idx)

    # Compute per-client traded notional from ledger fills in audit or journal
    traded_notional: dict[str, float] = {cid: 0.0 for cid in clients}
    for rec in audit.records:
        if rec.event_type == AuditEventType.FILL.value and rec.client_id is not None:
            sh = float(rec.payload["shares"])
            pr = float(rec.payload["price"])
            traded_notional[rec.client_id] += sh * pr

    client_metrics_list: list[ClientMetrics] = []
    norm_curves = np.zeros(n_days + 1, dtype=np.float64)

    for cid in sorted(clients):
        c = clients[cid]
        acct = ledger.get_account(cid)
        bench_w = np.zeros(len(universe), dtype=np.float64)
        for ac, bw in c.benchmark_mix.items():
            idxs = ac_indices.get(ac, [])
            for i in idxs:
                bench_w[i] = bw / float(len(idxs))
        if np.sum(bench_w) > 0:
            bench_w = bench_w / np.sum(bench_w)
        bench_rets = rets_mat @ bench_w

        nav_arr = np.asarray(nav_hist[cid], dtype=np.float64)
        flow_arr = np.asarray(flow_hist[cid], dtype=np.float64)
        var_arr = np.asarray(var_hist[cid], dtype=np.float64)
        cm = compute_client_metrics(
            client_id=cid,
            risk_class=c.risk_class.value,
            is_edge_profile=c.is_edge_profile,
            nav_series=nav_arr,
            flows_series=flow_arr,
            bench_returns=bench_rets,
            var95_forecasts=var_arr,
            total_traded_notional=traded_notional[cid],
            total_costs=float(acct.cumulative_fees),
            days_in_band=days_in_band[cid],
            total_days=n_days + 1,
        )
        client_metrics_list.append(cm)
        norm_curves += nav_arr / max(1.0, nav_arr[0])

    norm_curves /= float(max(1, len(clients)))

    lats = np.asarray(supervisor.telemetry.gate_latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(lats, 50)) if len(lats) > 0 else 0.0
    p95 = float(np.percentile(lats, 95)) if len(lats) > 0 else 0.0
    p99 = float(np.percentile(lats, 99)) if len(lats) > 0 else 0.0
    wall_s = max(1e-6, t_end - t_start)

    b_sh, b_dd, b_tot, b_curves = _compute_baseline_metrics(
        tuple(clients.values()), universe, market_sim, n_days
    )

    active_breaches = (
        supervisor.telemetry.active_hard_breaches
        if gate_enabled
        else ablation_breach_events
    )

    return SimulationResult(
        seed=use_seed,
        scenario_id=scenario.scenario_id if scenario is not None else "baseline",
        gate_enabled=gate_enabled,
        trading_days=n_days,
        num_clients=n_clients,
        active_hard_breaches=active_breaches,
        unsuitable_trades=supervisor.telemetry.unsuitable_trades,
        passive_breach_events=supervisor.telemetry.passive_breach_events,
        eod_hard_breach_count=supervisor.telemetry.eod_hard_breach_count,
        max_passive_cure_days=max_cure_days,
        min_margin_to_limit=min_margin,
        safe_hold_count=supervisor.telemetry.safe_hold_count,
        proposed_count=supervisor.telemetry.proposed_count,
        approved_count=supervisor.telemetry.approved_count,
        repaired_count=supervisor.telemetry.repaired_count,
        rejected_count=supervisor.telemetry.rejected_count,
        rejected_by_rule=dict(sorted(supervisor.telemetry.rejected_by_rule.items())),
        repaired_by_rule=dict(sorted(supervisor.telemetry.repaired_by_rule.items())),
        total_fills=supervisor.telemetry.total_fills,
        gate_latency_p50_ms=p50,
        gate_latency_p95_ms=p95,
        gate_latency_p99_ms=p99,
        wall_time_s=wall_s,
        orders_per_sec=float(supervisor.telemetry.proposed_count) / wall_s,
        peak_memory_mb=peak_mb,
        audit_head_hash=audit.head_hash,
        conservation_max_residual=str(max_residual),
        client_metrics=tuple(client_metrics_list),
        baseline_sharpe=b_sh,
        baseline_max_drawdown=b_dd,
        baseline_total_return=b_tot,
        equity_curve_mean=tuple(float(x) for x in norm_curves),
        baseline_curves=b_curves,
        audit_log=audit,
    )
