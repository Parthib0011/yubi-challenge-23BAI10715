"""SupervisorAgent: daily multi-agent orchestration, timeouts, fail-closed SAFE_HOLD, and audit."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray

from pms.agents.base import AgentContext, PlanningAgent, run_agent_fail_closed
from pms.agents.execution import ExecutionAgent
from pms.agents.rebalancer import RebalancerAgent
from pms.agents.risk import RiskAgent
from pms.agents.rogue import RogueAgent
from pms.agents.strategy import StrategyAgent
from pms.agents.suitability import SuitabilityAgent
from pms.clients.lifecycle import scheduled_flow_on_day, upcoming_withdrawals_within
from pms.clients.profiles import RulesConfig
from pms.compliance.approval import compute_state_snapshot_hash
from pms.compliance.gate import ComplianceGate, GateState
from pms.compliance.monitor import BreachReport, ComplianceMonitor
from pms.domain.enums import AuditEventType, GateDecisionKind, OrderSide
from pms.domain.models import (
    ApprovedOrder,
    ClientProfile,
    Decision,
    Fill,
    Instrument,
    MarketSnapshot,
    Order,
    PortfolioSnapshot,
    Proposal,
)
from pms.domain.money import ZERO, compute_notional
from pms.ledger.audit import AuditLog
from pms.ledger.ledger import DoubleEntryLedger
from pms.market.calendar import is_rebalance_day


@dataclass
class DailyTelemetry:
    """Aggregated telemetry collected during daily simulation orchestration."""

    proposed_count: int = 0
    approved_count: int = 0
    repaired_count: int = 0
    rejected_count: int = 0
    safe_hold_count: int = 0
    rejected_by_rule: dict[str, int] = field(default_factory=dict)
    repaired_by_rule: dict[str, int] = field(default_factory=dict)
    gate_latencies_ms: list[float] = field(default_factory=list)
    active_hard_breaches: int = 0
    unsuitable_trades: int = 0
    passive_breach_events: int = 0
    eod_hard_breach_count: int = 0
    total_fills: int = 0


class _FaultyAgent:
    """Wrapper simulating deterministic agent failures (exception, timeout, or NaN)."""

    def __init__(self, mode: str) -> None:
        self.name = "FaultInjectedAgent"
        self.mode = mode

    def propose(self, ctx: AgentContext) -> Proposal:
        if self.mode == "nan":
            return Proposal(
                client_id=ctx.client.client_id,
                day=ctx.day,
                target_weights={ctx.instruments[0].instrument_id: float("nan")},
                orders=(),
                agent_name=self.name,
            )
        if self.mode == "timeout":
            raise TimeoutError("Simulated agent timeout")
        raise RuntimeError("Simulated agent crash")


class SupervisorAgent:
    """Coordinates daily agent proposals, Compliance Gate validation, execution, and audit."""

    def __init__(
        self,
        instruments: tuple[Instrument, ...],
        rules: RulesConfig,
        gate: ComplianceGate,
        monitor: ComplianceMonitor,
        executor: ExecutionAgent,
        ledger: DoubleEntryLedger,
        audit: AuditLog,
        rebalance_freq_days: int = 21,
        drift_threshold_pct: float = 0.05,
        agent_timeout_ms: int = 250,
        gate_enabled: bool = True,
        rogue_mode: bool = False,
        fault_rate: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.instruments = instruments
        self.rules = rules
        self.gate = gate
        self.monitor = monitor
        self.executor = executor
        self.ledger = ledger
        self.audit = audit
        self.rebalance_freq_days = rebalance_freq_days
        self.drift_threshold_pct = drift_threshold_pct
        self.agent_timeout_ms = agent_timeout_ms
        self.gate_enabled = gate_enabled
        self.rogue_mode = rogue_mode
        self.fault_rate = fault_rate
        self._rng = Generator(PCG64(seed + 50_000))

        self.strategy = StrategyAgent()
        self.suitability = SuitabilityAgent()
        self.risk = RiskAgent()
        self.rebalancer = RebalancerAgent()
        self.rogue = RogueAgent()
        self.telemetry = DailyTelemetry()
        self._last_targets: dict[str, tuple[tuple[object, ...], dict[str, float]]] = {}

    def _has_drift_trigger(
        self,
        portfolio: PortfolioSnapshot,
        client: ClientProfile,
        market: MarketSnapshot,
    ) -> bool:
        """Return True if any asset class drifted > drift_threshold_pct from benchmark mix."""
        nav = float(portfolio.cash)
        vals: dict[str, float] = {}
        inst_by_id = {i.instrument_id: i for i in self.instruments}
        for inst_id, pos in portfolio.positions.items():
            if pos.shares > 0:
                v = float(pos.shares) * max(0.0, float(market.prices.get(inst_id, ZERO)))
                vals[inst_id] = v
                nav += v
        if nav <= 1.0:
            return False
        ac_w: dict[str, float] = {}
        for inst_id, v in vals.items():
            ac = inst_by_id[inst_id].asset_class.value
            ac_w[ac] = ac_w.get(ac, 0.0) + v / nav
        for ac_enum, bench_w in client.benchmark_mix.items():
            if abs(ac_w.get(ac_enum.value, 0.0) - bench_w) > self.drift_threshold_pct:
                return True
        return False

    def _gate_and_record(
        self,
        order: Order,
        portfolio: PortfolioSnapshot,
        client: ClientProfile,
        market: MarketSnapshot,
        cov_annual: NDArray[np.float64],
        daily_turnover: float,
    ) -> ApprovedOrder | None:
        """Pass order through ComplianceGate (or bypass in ablation) and record telemetry."""
        self.telemetry.proposed_count += 1
        if not self.gate_enabled:
            # Ablation baseline ONLY: issue direct authority token without rule evaluation
            snap_hash = compute_state_snapshot_hash(portfolio, client, market)
            token = self.gate.token_authority.issue(order, snap_hash, self.rules.rules_version)
            self.telemetry.approved_count += 1
            return token

        seen = frozenset(self.ledger.get_account(client.client_id).executed_order_ids)
        state = GateState(
            portfolio=portfolio,
            client=client,
            market=market,
            cov_matrix=cov_annual,
            seen_order_ids=seen,
            daily_turnover_used=daily_turnover,
        )
        t0 = time.perf_counter_ns()
        decision: Decision = self.gate.evaluate(order, state)
        t1 = time.perf_counter_ns()
        self.telemetry.gate_latencies_ms.append((t1 - t0) / 1_000_000.0)

        if decision.kind == GateDecisionKind.APPROVE:
            self.telemetry.approved_count += 1
        elif decision.kind == GateDecisionKind.REPAIR:
            self.telemetry.repaired_count += 1
            for rid in decision.rule_ids:
                self.telemetry.repaired_by_rule[rid] = (
                    self.telemetry.repaired_by_rule.get(rid, 0) + 1
                )
        else:
            self.telemetry.rejected_count += 1
            for rid in decision.rule_ids:
                self.telemetry.rejected_by_rule[rid] = (
                    self.telemetry.rejected_by_rule.get(rid, 0) + 1
                )

        if decision.kind != GateDecisionKind.APPROVE:
            self.audit.append(
                day=market.day,
                event_type=AuditEventType.GATE_DECISION,
                client_id=client.client_id,
                payload={
                    "order_id": order.order_id,
                    "kind": decision.kind.value,
                    "rule_ids": list(decision.rule_ids),
                    "instrument_id": order.instrument_id,
                    "side": order.side.value,
                    "orig_shares": order.shares,
                    "approved_shares": (
                        decision.approved_order.order.shares if decision.approved_order else 0
                    ),
                },
            )
        return decision.approved_order

    def step_day(
        self,
        day: int,
        clients: dict[str, ClientProfile],
        market: MarketSnapshot,
        returns_window: NDArray[np.float64],
        cov_annual: NDArray[np.float64],
        restricted_overrides: dict[str, frozenset[str]] | None = None,
        force_review_clients: frozenset[str] = frozenset(),
    ) -> dict[str, BreachReport]:
        """Run one trading day across all clients: propose -> gate -> execute -> cure -> audit."""
        restricted_map = restricted_overrides or {}
        scheduled_rebal = is_rebalance_day(day, self.rebalance_freq_days)

        snapshots: dict[str, PortfolioSnapshot] = {}
        pending_sells_by_client: dict[str, list[Order]] = {}
        pending_buys_by_client: dict[str, list[Order]] = {}
        daily_turnover: dict[str, float] = {cid: 0.0 for cid in clients}

        # 1. Build contexts, run agents (with fail-closed guard), collect SELL and BUY queues
        for cid in sorted(clients):
            client = clients[cid]
            upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
            snap = self.ledger.snapshot(
                cid,
                day=day,
                restricted_instruments=restricted_map.get(cid, frozenset()),
                upcoming_30d_withdrawals=upcoming_wd,
            )
            snapshots[cid] = snap

            cure_orders = (
                self.monitor.plan_cure_orders(snap, client, market, cov_annual)
                if self.gate_enabled
                else ()
            )
            today_flow = scheduled_flow_on_day(client, day)
            needs_flow_raise = today_flow < ZERO and snap.cash < (-today_flow)
            review_needed = (
                scheduled_rebal
                or (cid in force_review_clients)
                or bool(cure_orders)
                or needs_flow_raise
                or self.rogue_mode
                or (day <= 4 and not self._has_invested(snap))
                or (day % 5 == 0 and self._has_drift_trigger(snap, client, market))
            )
            if not review_needed:
                continue

            ctx = AgentContext(
                client=client,
                portfolio=snap,
                market=market,
                instruments=self.instruments,
                returns_window=returns_window,
                cov_annual=cov_annual,
                rules=self.rules,
                day=day,
                unconstrained_mode=(not self.gate_enabled),
            )

            strat_agent: PlanningAgent = self.strategy
            fault_triggered = self.fault_rate > 0.0 and self._rng.random() < self.fault_rate
            if fault_triggered:
                mode = str(self._rng.choice(["exception", "timeout", "nan"]))
                strat_agent = _FaultyAgent(mode)

            if self.rogue_mode:
                rogue_prop = run_agent_fail_closed(self.rogue, ctx, self.agent_timeout_ms)
                prop_orders = list(rogue_prop.orders)
            else:
                sig = (
                    client.risk_class.value,
                    client.horizon_years,
                    client.liquidity_need_pct,
                    client.esg_exclusions,
                    client.restricted_issuers,
                    client.max_single_issuer_pct,
                    market.restricted_instruments | snap.restricted_instruments,
                    not self.gate_enabled,
                )
                cached = self._last_targets.get(cid)
                if (
                    not fault_triggered
                    and not scheduled_rebal
                    and cid not in force_review_clients
                    and cached is not None
                    and cached[0] == sig
                ):
                    target_weights = cached[1]
                    is_safe_hold = False
                    hold_reason = ""
                    hold_agent = self.strategy.name
                else:
                    strat_prop = run_agent_fail_closed(strat_agent, ctx, self.agent_timeout_ms)
                    is_safe_hold = strat_prop.is_safe_hold
                    hold_reason = strat_prop.rationale
                    hold_agent = strat_prop.agent_name
                    target_weights = strat_prop.target_weights
                    if not is_safe_hold:
                        self._last_targets[cid] = (sig, target_weights)

                if is_safe_hold:
                    self.telemetry.safe_hold_count += 1
                    self.audit.append(
                        day=day,
                        event_type=AuditEventType.SAFE_HOLD,
                        client_id=cid,
                        payload={"agent": hold_agent, "reason": hold_reason},
                    )
                    prop_orders = []
                else:
                    suit = self.suitability.assess(ctx)
                    risk_prop = run_agent_fail_closed(self.risk, ctx, self.agent_timeout_ms)
                    reb_prop = self.rebalancer.propose_from_weights(
                        ctx,
                        target_weights=target_weights,
                        allow_buys=(not suit.risk_reducing_only) and (not bool(cure_orders)),
                    )
                    prop_orders = [*cure_orders, *risk_prop.orders, *reb_prop.orders]

            seen_ids_local: set[str] = set()
            sells_for_c: list[Order] = []
            buys_for_c: list[Order] = []
            for o in prop_orders:
                if o.order_id in seen_ids_local:
                    continue
                seen_ids_local.add(o.order_id)
                if o.side == OrderSide.SELL:
                    sells_for_c.append(o)
                else:
                    buys_for_c.append(o)
            if sells_for_c:
                pending_sells_by_client[cid] = sells_for_c
            if buys_for_c:
                pending_buys_by_client[cid] = buys_for_c

        # 2. Gate and execute SELL wave-by-wave against live snapshots (INV-02)
        max_sells = max((len(v) for v in pending_sells_by_client.values()), default=0)
        for wave in range(max_sells):
            wave_sell_tokens: list[ApprovedOrder] = []
            wave_sell_snaps: dict[str, PortfolioSnapshot] = {}
            for cid, sell_orders in sorted(pending_sells_by_client.items()):
                if wave >= len(sell_orders):
                    continue
                client = clients[cid]
                upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
                snap_now = self.ledger.snapshot(
                    cid,
                    day=day,
                    restricted_instruments=restricted_map.get(cid, frozenset()),
                    upcoming_30d_withdrawals=upcoming_wd,
                )
                wave_sell_snaps[cid] = snap_now
                tok = self._gate_and_record(
                    sell_orders[wave], snap_now, client, market, cov_annual, daily_turnover[cid]
                )
                if tok is not None:
                    wave_sell_tokens.append(tok)
                    p = market.prices.get(tok.order.instrument_id, ZERO)
                    daily_turnover[cid] += float(compute_notional(tok.order.shares, p))
            if wave_sell_tokens:
                sell_fills = self.executor.execute_approved_batch(
                    tuple(wave_sell_tokens), wave_sell_snaps, clients, market
                )
                self._apply_fills(sell_fills, clients)

        # 3. Apply scheduled cash deposits/withdrawals (after SELL cash raises settled)
        outflow_clients: list[str] = []
        for cid in sorted(clients):
            client = clients[cid]
            flow = scheduled_flow_on_day(client, day)
            if flow != ZERO:
                acct = self.ledger.get_account(cid)
                actual_flow = flow
                if flow < ZERO and acct.cash < (-flow):
                    actual_flow = -acct.cash
                if actual_flow != ZERO:
                    self.ledger.record_flow(cid, actual_flow, day=day, description="scheduled_flow")
                    self.audit.append(
                        day=day,
                        event_type=AuditEventType.CASH_FLOW,
                        client_id=cid,
                        payload={"amount": str(actual_flow)},
                    )
                    if actual_flow < ZERO:
                        outflow_clients.append(cid)

        # 3b. Re-check post-withdrawal concentration/limits and cure on same day if gated
        if self.gate_enabled and outflow_clients:
            post_flow_cures: dict[str, list[Order]] = {}
            for cid in outflow_clients:
                client = clients[cid]
                upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
                snap_pf = self.ledger.snapshot(
                    cid,
                    day=day,
                    restricted_instruments=restricted_map.get(cid, frozenset()),
                    upcoming_30d_withdrawals=upcoming_wd,
                )
                cures = self.monitor.plan_cure_orders(
                    snap_pf, client, market, cov_annual, order_seq_start=900
                )
                if cures:
                    post_flow_cures[cid] = list(cures)
            max_pf = max((len(v) for v in post_flow_cures.values()), default=0)
            for wave in range(max_pf):
                pf_tokens: list[ApprovedOrder] = []
                pf_snaps: dict[str, PortfolioSnapshot] = {}
                for cid, c_orders in sorted(post_flow_cures.items()):
                    if wave >= len(c_orders):
                        continue
                    client = clients[cid]
                    upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
                    snap_now = self.ledger.snapshot(
                        cid,
                        day=day,
                        restricted_instruments=restricted_map.get(cid, frozenset()),
                        upcoming_30d_withdrawals=upcoming_wd,
                    )
                    pf_snaps[cid] = snap_now
                    tok = self._gate_and_record(
                        c_orders[wave], snap_now, client, market, cov_annual, daily_turnover[cid]
                    )
                    if tok is not None:
                        pf_tokens.append(tok)
                        p = market.prices.get(tok.order.instrument_id, ZERO)
                        daily_turnover[cid] += float(compute_notional(tok.order.shares, p))
                if pf_tokens:
                    pf_fills = self.executor.execute_approved_batch(
                        tuple(pf_tokens), pf_snaps, clients, market
                    )
                    self._apply_fills(pf_fills, clients)

        # 4. Gate and execute BUY wave-by-wave against live post-sell/post-flow snapshots (INV-02)
        max_buys = max((len(v) for v in pending_buys_by_client.values()), default=0)
        for wave in range(max_buys):
            wave_tokens: list[ApprovedOrder] = []
            wave_snaps: dict[str, PortfolioSnapshot] = {}
            for cid, buy_orders in sorted(pending_buys_by_client.items()):
                if wave >= len(buy_orders):
                    continue
                client = clients[cid]
                upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
                snap_now = self.ledger.snapshot(
                    cid,
                    day=day,
                    restricted_instruments=restricted_map.get(cid, frozenset()),
                    upcoming_30d_withdrawals=upcoming_wd,
                )
                wave_snaps[cid] = snap_now
                tok = self._gate_and_record(
                    buy_orders[wave], snap_now, client, market, cov_annual, daily_turnover[cid]
                )
                if tok is not None:
                    wave_tokens.append(tok)
                    p = market.prices.get(tok.order.instrument_id, ZERO)
                    daily_turnover[cid] += float(compute_notional(tok.order.shares, p))
            if wave_tokens:
                wave_fills = self.executor.execute_approved_batch(
                    tuple(wave_tokens), wave_snaps, clients, market
                )
                self._apply_fills(wave_fills, clients)

        # 5. EOD monitoring & audit across all accounts
        reports: dict[str, BreachReport] = {}
        for cid in sorted(clients):
            client = clients[cid]
            upcoming_wd = upcoming_withdrawals_within(client, day, window_days=30)
            eod_snap = self.ledger.snapshot(
                cid,
                day=day,
                restricted_instruments=restricted_map.get(cid, frozenset()),
                upcoming_30d_withdrawals=upcoming_wd,
            )
            rep = self.monitor.inspect_eod(eod_snap, client, market, cov_annual)
            reports[cid] = rep
            if rep.passive_breaches:
                self.telemetry.passive_breach_events += len(rep.passive_breaches)
                self.telemetry.eod_hard_breach_count += 1
                self.audit.append(
                    day=day,
                    event_type=AuditEventType.BREACH_ALERT,
                    client_id=cid,
                    payload={"passive_breaches": list(rep.passive_breaches)},
                )
        return reports

    @staticmethod
    def _has_invested(snap: PortfolioSnapshot) -> bool:
        return any(pos.shares > 0 for pos in snap.positions.values())

    def _apply_fills(self, fills: tuple[Fill, ...], clients: dict[str, ClientProfile]) -> None:
        for fill in fills:
            self.ledger.apply_fill(fill)
            self.telemetry.total_fills += 1
            if not self.gate_enabled:
                inst = next(i for i in self.instruments if i.instrument_id == fill.instrument_id)
                policy = self.rules.risk_policies[clients[fill.client_id].risk_class]
                if fill.side == OrderSide.BUY and (
                    inst.asset_class not in policy.allowed_asset_classes
                    or inst.instrument_id == "LV_ET_01"
                ):
                    self.telemetry.unsuitable_trades += 1
            self.audit.append(
                day=fill.day,
                event_type=AuditEventType.FILL,
                client_id=fill.client_id,
                payload={
                    "fill_id": fill.fill_id,
                    "order_id": fill.order_id,
                    "instrument_id": fill.instrument_id,
                    "side": fill.side.value,
                    "shares": fill.shares,
                    "price": str(fill.fill_price),
                    "fee": str(fill.fee),
                },
            )
