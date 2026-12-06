# Problem 5 - Autonomous Portfolio Management System

- **Candidate Name**: `Parthib Datta Muhuri`
- **Institution & Roll Identifier**: `VIT Bhopal University ,23BAI10715`
- **GitHub Repository Link**: `https://github.com/Parthib0011/yubi-challenge-23BAI10715.git`
- **Target Commit Hash**: `11f2a0d73b44a463c87851fa305e1c75775a24a9`

## 1. Problem Definition

Autonomous portfolio management across 50 client mandates over 504 trading days faces a safety risk: proposers can emit unsuitable bait assets (crypto ETPs, leveraged ETFs), oversized orders, or stale-price trades. Prompting alone cannot enforce suitability rules. Our goal is a deterministic multi-agent system where unsuitable trades and active hard breaches are structurally impossible, accounting conserves value to the paisa, and every decision is auditable.

## 2. Solution Approach with usecase

Every planning agent acts as an untrusted proposer separated from execution by a pure, LLM-free, fail-closed **Compliance Gate** (`Propose -> Repair -> Validate -> Approve -> Execute -> Reconcile -> Monitor -> Audit`). For example, across `CONSERVATIVE` accounts alongside `AGGRESSIVE` accounts and edge profiles (`C003` 30% withdrawal, `C002` 100% liquidity need), `StrategyAgent` (Ledoit-Wolf covariance + constrained SLSQP) or an adversarial `RogueAgent` proposes orders; `ComplianceGate` evaluates all 16 rules (`R01–R16`) on the **post-trade portfolio** with 90% internal buffers. Quantitative excesses (cash, ADV, issuer cap, volatility) are projected via binary-search repair to the largest feasible share count, while suitability or data violations (`R01, R06, R08, R10, R11, R13, R16`) are rejected outright.

## 3. User Interface Design

The Typer CLI (`pms run`, `quick`, `stress`, `ablation`, `bench`, `replay`, `verify-audit`, `report`) renders Rich summaries and generates a self-contained offline dashboard (`results/report.html`, zero CDNs): compliance KPIs, base64 charts (wealth vs baselines, Gate funnel, stress margins), ablation proof, sortable 50-client table with audit drill-down, and audit head hash.

## 4. System Architecture & Technical Approach

- **Domain & Ledger (`src/pms/domain`, `src/pms/ledger`)**: Frozen Pydantic models; `Decimal` arithmetic (`ROUND_HALF_EVEN`, 2dp cash, integer shares) in a balanced `DoubleEntryLedger` and SHA-256 hash-chained `AuditLog`. Floats are strictly confined to covariance and SLSQP (`src/pms/portfolio/optimizer.py`).
- **Market & Clients (`src/pms/market`, `src/pms/clients`)**: Isolated `PCG64(seed)` RNGs drive a 3-regime 5-factor Student-t + jump market model (40 instruments, 11 asset classes) and 50 stratified clients (including 8 edge profiles).
- **Compliance Gate (`src/pms/compliance`)**: Pure `R01–R16` functions, 90% internal buffers, `ComplianceMonitor` cure planner, and `TokenAuthority` issuing HMAC-SHA256 `ApprovedOrder` tokens bound to `(order, snapshot_hash, rules_version)`.
- **Agents (`src/pms/agents`)**: `SupervisorAgent` enforces timeouts and converts exceptions/`NaN` into `SAFE_HOLD`. `ExecutionAgent` rejects any order missing a valid `ApprovedOrder` token and allocates block fills pro-rata via Hamilton largest-remainder apportionment (`R15`, `INV-08`).

## 5. Invariants, Concurrency & Edge Conditions

Twelve invariants (`INV-01`..`INV-12`) are enforced at runtime and verified by Hypothesis (`>= 2,000` rogue fuzz examples, monotonicity, allocation and ledger conservation):
- `INV-01`: No fill without a verified `ApprovedOrder` token.
- `INV-02/03`: `Cash >= 0`, `shares >= 0`, and exact `0.00` INR ledger conservation.
- `INV-04/05/06/07/09`: Zero active/unsuitable breaches across 20 unseen seeds and 10 stress scenarios, exact replay hash determinism, fail-closed `SAFE_HOLD`, tamper-evident audit chain, and `order_id` idempotency.
- **Concurrency & Edge Handling**: Wave-by-wave SELL then BUY execution prevents same-day multi-agent overselling or cash overdraft; post-outflow same-day cure prevents withdrawal NAV-shrink concentration; EOD valuation uses clean-mark fallback during `bad_data` shocks.

## 6. Empirical Benchmarks & Performance Metrics

<!-- BENCHMARK_METRICS_START -->
Across the 50-account, 504-day sample run (seed 42), 20 unseen seeds, and 10 stress scenarios:
- **Compliance**: `0` active breaches, `0` unsuitable trades, `0` EOD hard breaches (`0` sweep / `0` stress).
- **Ablation**: Ungated run yields `228852` breaches and `2591` unsuitable trades vs `0` / `0` gated.
- **Funnel & Ledger**: 13608 proposed -> 4890 approved, 677 repaired, 8041 rejected; residual `0.00` INR.
- **Return (20-seed 95% CI)**: Mean Sharpe `-0.20` ([-0.52, 0.11]) vs buy-and-hold `-0.12` and 60/40 `-0.16`; Max DD `4.3%` ([3.5%, 5.2%]).
- **Performance**: Gate p99 `2.150 ms`, sim `20.56 s` (662 ord/s), peak RAM `230.7 MB`.
<!-- BENCHMARK_METRICS_END -->

## 7. Trade-Off Analysis & Scalability Limits

- **Floats vs Decimal**: `float64` inside SLSQP/Ledoit-Wolf gives ~17s full-sim speed while `Decimal` ledger math guarantees zero penny drift.
- **90% Buffers**: 10% headroom trades minor upside for zero EOD hard-limit drift breaches across all 20 unseen seeds and 10 stress scenarios.
- **10x Bottlenecks (500 accounts / 20k instruments / intraday)**: Single-process loop and `O(clients x instruments)` covariance gating become CPU-bound. **Remediation**: shard accounts by client hash across workers, cache shared covariance per risk class, keep incremental `O(1)` portfolio aggregates, stream ledger entries to a partitioned Kafka-style log, and scale `ComplianceGate` as a stateless service.

## 8. AI Assistance Audit Log

Eight real defects logged in `docs/ai_audit_notes.md` (`AI-01`..`AI-08`): (`AI-01`) dead BUY loop exhausting `R09` turnover; (`AI-02`) stale-snapshot `SELL` race (`held 12016 < 15020`), fixed via wave execution; (`AI-03`) negative `bad_data` mark crashing EOD NAV, fixed via clean-mark fallback; (`AI-04`/`AI-05`) 30% withdrawal shrink + single-vs-issuer cure bug; (`AI-06`–`AI-08`) ungated block allocation caps, 64-bit Windows `ctypes` handle truncation, and `R04` non-equity vol cures.
