# Problem 5 — Autonomous Portfolio Management System

Multi-agent portfolio management platform for 50 client accounts over 504 trading days (2 years), where an LLM-free, deterministic, fail-closed **Compliance Gate** makes unsuitable trades and active hard-limit breaches structurally impossible.

## Quickstart (Primary Run Command)

Inside the Python 3.12 virtual environment (`.venv`):

```bash
python -m pms run --profile sample
```

On Windows PowerShell, you can also run the provided launcher (which creates/activates `.venv` if needed and runs the command above):

```powershell
.\run.ps1
```

This executes the full 50-account × 504-day simulation (`--profile sample`), verifies ledger conservation and hash-chained audit integrity, and writes `results/summary.json`, `results/per_client.csv`, `results/audit.jsonl`, and the self-contained `results/report.html`.

### Additional Targets (`Makefile` & `Dockerfile`)

- **Evaluator Docker build/run** (`Dockerfile` pinned to `python:3.12.7-slim-bookworm`, running `python -m pms run --profile sample`):
  ```bash
  make run
  ```
- **Local `Makefile` convenience targets**:
  ```bash
  make venv && make install
  make lint type test
  make run-local stress ablation bench report wordcount
  ```

## Architecture & Execution Flow

Untrusted agents (`StrategyAgent`, `RiskAgent`, `SuitabilityAgent`, `RebalancerAgent`) propose weights and discrete orders, which must pass through `ComplianceGate` (`R01–R16`) before `ExecutionAgent` can execute them. `ExecutionAgent` physically requires a cryptographic `ApprovedOrder` token (HMAC-SHA256 bound to order, state snapshot hash, and rules version) issued solely by `ComplianceGate`.

```mermaid
flowchart LR
    M["Market & Client Lifecycle"] --> S["SupervisorAgent (Timeouts + SAFE_HOLD)"]
    S --> A["Untrusted Proposers (Strategy / Risk / Suitability / Rebalancer)"]
    A --> G["ComplianceGate (R01-R16 + Repair + 90% Buffers)"]
    G -->|Reject| AU["Hash-Chained AuditLog"]
    G -->|ApprovedOrder Token| E["ExecutionAgent (ADV Slice + Pro-Rata Block Fill)"]
    E --> L["DoubleEntryLedger (Decimal, INV-02 / INV-03 / INV-09)"]
    L --> MO["ComplianceMonitor (EOD Check + Cure Planner)"]
    MO -->|CURE Orders| G
    L --> R["Offline HTML Report & Benchmarks"]
```

### Daily Execution Sequence
1. **Lifecycle & Market Update**: Load deterministic `MarketSnapshot` (`PCG64(seed)`), Ledoit-Wolf shrinkage covariance, scheduled flows, and KYC/restriction changes.
2. **Propose (Untrusted)**: `SuitabilityAgent`, `StrategyAgent`, `RiskAgent`, and `RebalancerAgent` run under fail-closed wrappers (`exception / timeout / NaN => SAFE_HOLD`).
3. **SELL / CURE Wave**: `ComplianceMonitor` cures and `SELL`/`FLOW` orders pass `ComplianceGate` (`R01–R16`) -> `ExecutionAgent` (verifies `ApprovedOrder`, executes pro-rata block fills) -> `DoubleEntryLedger`.
4. **Scheduled Flows & Post-Flow Cure**: Deposits/withdrawals apply; any withdrawal-induced drift is cured immediately before EOD.
5. **BUY Wave-by-Wave**: `BUY` orders are gated and executed sequentially by wave against live post-sell/post-flow snapshots so `Cash >= 0` holds at every instant.
6. **Monitor & Audit**: EOD positions are verified against hard limits and logged to the SHA-256 hash-chained `audit.jsonl`.
