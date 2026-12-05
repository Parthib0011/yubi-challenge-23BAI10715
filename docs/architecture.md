# System Architecture Reference

## 1. Structural Safety Guarantee (INV-01)
`ComplianceGate.evaluate(order, state)` is the sole producer of `ApprovedOrder` tokens. `TokenAuthority` signs `sha256_hmac(canonical(order) | snapshot_hash | rules_version)` using a non-exported authority secret shared at startup with `ExecutionAgent`. Any attempt to call `ExecutionAgent.execute_approved_batch` with a raw `Order`, a forged token, a mutated share count, or a stale snapshot hash raises `UnauthorizedExecutionError`.

## 2. Active vs Passive Breach Model
- **Active Breach**: A breach caused directly by an executed trade. Structurally impossible (`0` everywhere) because `ComplianceGate` evaluates the **post-trade** portfolio across `R01–R16` before execution.
- **Passive Breach**: A breach caused by exogenous market moves, credit downgrades, restricted-list additions, KYC expiry, or client cash withdrawals. Prevented proactively by 90% internal buffers (`config/rules.yaml`) and cured immediately via `ComplianceMonitor.plan_cure_orders` (`OrderIntent.CURE`) routed through `ComplianceGate`.

## 3. Multi-Wave Daily Execution Order
To prevent intra-day multi-agent race conditions (`AI-02`):
1. Start-of-day `ComplianceMonitor` cures + `RiskAgent` trims + `RebalancerAgent` `FLOW`/`SELL` orders execute wave-by-wave (`wave 0, 1, ...`), refreshing `PortfolioSnapshot` from `DoubleEntryLedger` between waves.
2. Scheduled client deposits and withdrawals (`scheduled_flow_on_day`) post to `DoubleEntryLedger`.
3. If a client experienced a cash outflow, a post-flow `ComplianceMonitor` cure pass runs immediately to prevent NAV-shrink concentration breaches (`AI-04`).
4. `BUY` orders execute wave-by-wave against the updated post-sell/post-flow cash balance.
5. EOD monitoring inspects all accounts using clean marks (`last_clean_prices` fallback on `bad_data`) and appends any alerts to the SHA-256 hash-chained `AuditLog`.
