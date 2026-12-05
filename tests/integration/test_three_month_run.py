"""Integration test: end-to-end 3-month (63-day) simulation on 10 clients."""

from __future__ import annotations

from pms.agents import ExecutionAgent, SupervisorAgent
from pms.clients import generate_clients, load_rules_config
from pms.compliance import ComplianceGate, ComplianceMonitor
from pms.domain.money import ZERO
from pms.ledger import AuditLog, DoubleEntryLedger, verify_audit_records
from pms.market import MarketSimulator, build_instrument_universe
from pms.portfolio import ledoit_wolf_covariance


def test_three_month_simulation_zero_breaches_and_exact_conservation() -> None:
    universe = build_instrument_universe(40)
    rules = load_rules_config()
    clients_list = generate_clients(seed=42, count=10, trading_days=63)
    clients = {c.client_id: c for c in clients_list}
    market_sim = MarketSimulator(seed=42, instruments=universe).simulate(
        trading_days=63, warmup_days=63
    )

    gate = ComplianceGate(universe, rules)
    monitor = ComplianceMonitor(universe, rules)
    executor = ExecutionAgent(universe, gate.token_authority, rules)
    ledger = DoubleEntryLedger()
    audit = AuditLog()

    for c in clients_list:
        ledger.open_account(c.client_id, c.initial_capital, day=0)

    supervisor = SupervisorAgent(
        instruments=universe,
        rules=rules,
        gate=gate,
        monitor=monitor,
        executor=executor,
        ledger=ledger,
        audit=audit,
        seed=42,
    )

    eod_passive_breaches = 0
    for day in range(64):
        snap_m = market_sim.get_snapshot(day)
        ret_win = market_sim.get_return_window(day, lookback_days=63)
        cov = ledoit_wolf_covariance(ret_win)
        reports = supervisor.step_day(day, clients, snap_m, ret_win, cov)
        for rep in reports.values():
            if rep.passive_breaches:
                eod_passive_breaches += 1

    final_prices = market_sim.get_snapshot(63).prices
    for cid in clients:
        assert ledger.verify_conservation(cid, final_prices) == ZERO

    assert supervisor.telemetry.active_hard_breaches == 0
    assert supervisor.telemetry.unsuitable_trades == 0
    assert eod_passive_breaches == 0
    assert supervisor.telemetry.total_fills > 0

    ok, _, count = verify_audit_records([r.model_dump() for r in audit.records])
    assert ok is True
    assert count == len(audit.records)
