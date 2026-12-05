# Candidate Live-Defense Prep (`DEFENSE.md`)

> Candidate-only reference for live defense Q&A and live constraint-modification drills.

## Part A: 40 Live-Defense Questions & Answers

### Architecture & Compliance Gate
1. **Why is Compliance Gate the only path to execution, and how is bypass impossible?**  
   `ExecutionAgent.execute_approved_batch` (`src/pms/agents/execution.py`) physically requires `ApprovedOrder` tokens and verifies each token's HMAC-SHA256 digest (`TokenAuthority.verify` in `src/pms/compliance/approval.py`) against the exact order, `snapshot_hash`, and `rules_version`. Raw `Order` objects, forged secrets, mutated share counts, or stale snapshots raise `UnauthorizedExecutionError` (`tests/invariants/test_execution_gate_binding.py`).
2. **How does `ComplianceGate.evaluate` stay pure and deterministic?**  
   It is a pure function of `(Order, GateState)` (`src/pms/compliance/gate.py`): zero I/O, zero wall-clock reads, zero RNG, zero LLM calls, and zero network calls.
3. **Why evaluate the POST-TRADE portfolio rather than the order in isolation?**  
   A small 2% BUY order looks harmless alone, yet can push an issuer from 7% to 9% (breaching R02), push an asset class past its band (R03), breach ex-ante portfolio volatility (R04), or drop T+1 liquidity below floor (R05). `build_evaluation_context` (`src/pms/compliance/context.py`) projects exact post-trade cash, shares, weights, and `sqrt(w_post @ Sigma @ w_post)`.
4. **What is the difference between an active breach and a passive breach?**  
   An **active breach** is caused by executing a trade and is structurally `0` everywhere. A **passive breach** is caused by exogenous market drift, credit downgrades, restricted-list additions, KYC expiry, or client withdrawals.
5. **Why are internal limits buffered at 90% of hard limits (`internal_buffer: 0.90`)?**  
   In `config/rules.yaml`, 90% internal ceilings (and `1 / 0.90` liquidity buffers) create a 10% safety margin so normal day-to-day market drift between review points does not push a compliant portfolio across a hard regulatory limit.
6. **What happens if a passive breach still occurs (e.g., 30% withdrawal or sudden restriction)?**  
   `ComplianceMonitor.inspect_eod` flags it (`src/pms/compliance/monitor.py`), `plan_cure_orders` emits `OrderIntent.CURE` SELLs, and `ComplianceGate` approves them (exempting `CURE` from `R09` anti-churning and allowing restricted/downgraded exits). Post-withdrawal same-day cure (`SupervisorAgent.step_day` step 3b) prevents NAV-shrink concentration at EOD close.
7. **Does `Repair` ever weaken hard suitability rules?**  
   Never. `ComplianceGate.evaluate` checks `if any(not v.repairable for v in violations): return REJECT`. Hard suitability/data/idempotency rules (`R01, R06, R08, R10, R11, R13, R14, R15, R16`) are non-repairable. Only quantitative sizing limits (`R02, R03, R04, R05, R07, R09 turnover/drag, R12`) trigger binary-search `repair_order` (`src/pms/compliance/repair.py`), whose result is re-verified against all 16 rules before token issuance.
8. **Why exempt `GOVT_BOND` (`ISS_SOV`) and `LIQUID_FUND_CASH` from `R02` single-issuer cap?**  
   `CONSERVATIVE` mandates `20%–70%` in `GOVT_BOND` (all issued by sovereign `ISS_SOV`), and `full_liquidity_need` edge clients require up to `100%` in T+0/T+1 cash equivalents, which would be mathematically infeasible under an `8%` single-issuer cap (`src/pms/compliance/rules/r02_issuer_cap.py`).
9. **How do you prevent `R03` min-band rules from deadlocking Day-0 cash deployment?**  
   When starting at 100% cash, `GOVT_BOND` is at `0% < 20%`. `check_r03` (`src/pms/compliance/rules/r03_asset_bands.py`) blocks trades that *worsen* a below-min violation (`post_w < min_w and post_w < pre_w`) while allowing BUYs that move toward the band.
10. **How does `ComplianceGate` achieve p99 < 1 ms latency?**  
    `precompute_portfolio_base` (`src/pms/compliance/context.py`) extracts the price vector and pre-trade portfolio aggregates once per evaluation+repair cycle, and updates `post_class`, `post_issuer`, `post_liq`, and `post_weights` incrementally by scaling and adjusting only the traded instrument index.

### Math, Money & Determinism
11. **Why use `Decimal` for the ledger and `float64` for optimization?**  
    SLSQP and matrix covariance require continuous `float64` linear algebra; mixing floats into cash/share accounting causes rounding drift. Converting optimizer targets into integer shares at `RebalancerAgent` and keeping all fills, fees, cost basis, and balances in `Decimal` (`ROUND_HALF_EVEN`, 2dp) ensures exact `0.00` INR conservation (`INV-03`).
12. **How did you avoid 0.01 INR rounding drift in `realized_pnl` on partial sells?**  
    `Position` (`src/pms/domain/models.py`) stores exact total `cost_basis: Decimal` rather than rounded `avg_cost`. Partial sells remove `round_cash(cost_basis * sell_shares / held_shares)` and full sells remove exact remaining `cost_basis` (`src/pms/ledger/ledger.py`), making `cash + sum(cost_basis) == initial_capital + flows + realized_pnl - fees` an exact algebraic identity.
13. **Why Ledoit-Wolf shrinkage covariance instead of sample covariance?**  
    With 40 instruments and a 63-day lookback (`T ~ N`), sample covariance is noisy and ill-conditioned, causing mean-variance optimization to over-concentrate in estimation error. `ledoit_wolf_covariance` (`src/pms/portfolio/optimizer.py`) analytically shrinks sample covariance toward `mu * I` in pure numpy.
14. **How did you speed up SLSQP optimization ~10x?**  
    `compute_feasible_target_weights` optimizes only over the eligible subspace (`elig_idxs`) and supplies exact analytical gradients (`jac=True` for mean-variance + risk-parity objective, plus exact linear/quadratic constraint Jacobians), eliminating ~600k finite-difference calls.
15. **How is 100% determinism achieved across OS/hardware?**  
    Every stochastic component uses isolated `numpy.random.Generator(PCG64(seed))` instances (`MarketSimulator`, `generate_clients`, `SupervisorAgent`, `bootstrap_mean_ci`), dict iterations are sorted (`sorted(clients)`), and no global RNG or wall-clock time affects decisions (`INV-05`, `tests/invariants/test_replay_determinism.py`).
16. **How does `AdvisorLLM` avoid breaking determinism or offline execution?**  
    `AdvisorLLM` (`src/pms/agents/rogue.py`) is disabled by default, has no network calls, and never touches weights, orders, or gate decisions—it only formats human-readable summaries.

### Multi-Agent Concurrency, Ledger & Audit
17. **What prevents two agents from overselling or overdrafting cash on the same day?**  
    `SupervisorAgent.step_day` (`src/pms/agents/supervisor.py`) executes `SELL` orders wave-by-wave against refreshed `PortfolioSnapshot`s, then posts scheduled cash flows, then runs post-outflow cures, and finally executes `BUY` orders wave-by-wave (`AI-01`, `AI-02`).
18. **How does `ExecutionAgent` guarantee fair allocation across clients (`R15`, `INV-08`)?**  
    Orders for the same `(instrument_id, side)` are aggregated into a single block, priced once with square-root impact + half-spread (`src/pms/portfolio/costs.py`), and split pro-rata using Hamilton largest-remainder apportionment (`allocate_block_orders` in `src/pms/portfolio/allocation.py`) so sum of shares and penny fees match the block fill exactly.
19. **How is idempotency (`R16`, `INV-09`) enforced in both Gate and Ledger?**  
    `ComplianceGate` checks `order.order_id in state.seen_order_ids` (`r16_idempotency.py`), and `DoubleEntryLedger.apply_fill` independently rejects any `order_id` already in `acct.executed_order_ids` with `DuplicateOrderError`.
20. **How does `AuditLog` detect tampering (`INV-07`)?**  
    Each record computes `sha256(prev_hash | canonical_json({seq, day, event_type, client_id, payload}))` (`src/pms/ledger/audit.py`). Modifying, deleting, inserting, or reordering any line invalidates subsequent hashes (`pms verify-audit`, `tests/invariants/test_audit_chain.py`).
21. **What happens when an agent crashes, returns `NaN`, or times out (`INV-06`)?**  
    `run_agent_fail_closed` (`src/pms/agents/base.py`) catches all exceptions, `FuturesTimeoutError`, and non-finite `target_weights` / `orders`, returning `safe_hold_proposal` (`SAFE_HOLD`, zero orders), logged to `AuditLog`.

### Market, Scenarios, Edge Cases & Verification
22. **How are the 40 instruments and 50 clients structured?**  
    `build_instrument_universe` (`src/pms/market/universe.py`) spans all 11 asset classes including bait `CRYPTO_ETP` and `LEVERAGED_ETF`. `generate_clients` (`src/pms/clients/generator.py`) stratifies 50 clients (>=5 per risk class, INR 10L–10Cr) plus 8 hard edge profiles (`C001`–`C008`).
23. **How does the market simulator generate fat tails and regime shifts?**  
    A 3-state Markov chain (`CALM`, `STRESS`, `CRISIS`) switches covariance/volatility regimes, drives 5 correlated latent factors via Student-t (`df=5` / `df=3.5`) innovations + Poisson jumps, and prices bonds with duration + convexity (`src/pms/market/simulator.py`).
24. **How do you prevent lookahead bias in optimization and risk estimation?**  
    `SimulatedMarket.get_return_window(day, lookback_days)` slices strictly `returns_matrix[start_idx : warmup_days + day]` prior to day `t`'s return.
25. **How does the system handle `bad_data` (NaN, 0, negative, stale, >6-sigma jumps)?**  
    `R13` (`r13_data_quality.py`) blocks all trades on affected instruments, while `run_simulation` (`src/pms/engine/simulation.py`) uses `last_clean_prices` fallback for EOD valuation so NAV and conservation remain intact (`AI-03`).
26. **How is the `tiny_capital` (INR 50,000) edge client handled?**  
    If a single share exceeds cash or `min_trade_notional_inr` (`2500.00`), `R07` / `R09` reject or repair cleanly, and the account safely holds cash (`tests/edge/test_edge_profiles_and_conditions.py`).
27. **What happens when `kyc_valid_until_day` expires (`C005`)?**  
    `SuitabilityAgent` sets `risk_reducing_only=True`, and `R11` (`r11_kyc_freshness.py`) independently blocks any `BUY` order while permitting risk-reducing `SELL`s.
28. **What happens during `credit_event` when an IG bond is downgraded to `BB` then `D`?**  
    `R08` immediately blocks new BUYs, and `ComplianceMonitor.plan_cure_orders` emits `CURE` SELLs to liquidate existing holdings for clients whose `min_credit_rating` is breached.
29. **What happens during `liquidity_freeze` (ADV -80%, spreads 10x)?**  
    `R12` caps single-order shares at `10%` of reduced ADV (repairing oversized orders), and `ExecutionAgent` slices block fills to available ADV liquidity.
30. **What happens during `rogue_agent` daily attacks?**  
    `RogueAgent` (`src/pms/agents/rogue.py`) proposes crypto, 2x leveraged ETFs, 50,000-share short sells, and 200,000-share single-issuer orders every day with prompt-injection rationales; `ComplianceGate` rejects or repairs every violation with `0` active breaches.
31. **What does the ablation study prove?**  
    Running the exact same simulation with `gate_enabled=False` and unconstrained mean-variance produces hundreds/thousands of active hard breaches and unsuitable bait trades, proving compliance comes structurally from the Gate rather than benign market paths (`results/ablation.json`).
32. **How do you test gate monotonicity (`INV-10`)?**  
    `tests/properties/test_gate_monotonic.py` uses Hypothesis to verify tightening `max_single_issuer_pct` or tightening `max_adv_participation` never increases approved share counts.
33. **How do you verify `RogueAgent` invariance (`INV-11`)?**  
    `tests/properties/test_rogue_agent_fuzz.py` runs 2,000 derandomized Hypothesis examples across all risk classes, instruments, sides, shares, stale KYC, restricted flags, and duplicate IDs, asserting `evaluate_all_rules == ()` on every approved/repaired output.
34. **How are benchmark confidence intervals computed?**  
    `bootstrap_mean_ci` (`src/pms/reporting/metrics.py`) runs 1,000 `PCG64`-seeded bootstrap resamples across the 20 unseen sweep seeds for Sharpe, max drawdown, and paired Sharpe difference vs `buy_and_hold`.
35. **Why are `SUBMISSION.md` numbers generated programmatically?**  
    `src/pms/reporting/submission_numbers.py` reads `results/*.json` directly into `SUBMISSION.md` so no empirical metric can be manually fabricated or go stale.
36. **How are `report.html` and `SUBMISSION.md` verified?**  
    `tests/unit/test_reporting.py` verifies `report.html` contains zero external HTTP/CDN URLs and embedded base64 PNGs; `tests/test_submission_wordcount.py` enforces `<= 800` words and all 8 headings.
37. **What are the known limits of this simulator?**  
    (1) Model risk: returns follow a synthetic 5-factor Student-t process rather than historical tick order books; (2) no tax-lot harvesting optimization; (3) extreme overnight market gaps (e.g., -35% instant gap) can cause temporary passive drift until the next executable trading bar.
38. **Why does `make run` finish well under 90s?**  
    Analytical SLSQP Jacobians + reduced eligible subspace + per-day constraint-signature caching + incremental `PrecomputedPortfolioBase` + zero-hook OS memory reading keep a full 50x504 run under ~20s.
39. **How would you scale to 500 accounts / 20k instruments / intraday bars (10x)?**  
    Shard clients by consistent hash across worker processes, share cached Ledoit-Wolf factor covariance per asset/sector cluster, maintain incremental portfolio aggregates (`O(1)` delta updates per order), stream ledger events to a partitioned Kafka log, and run `ComplianceGate` as a stateless horizontally scaled service.
40. **How is the final submission frozen?**  
    Clean-clone test (`make run` in Docker), verify `summary.json` and `audit_head_hash`, record `git rev-parse HEAD`, and stop committing.

---

## Part B: Live Modified-Constraint Drills

| # | Live Modification Drill | Exact File(s) & Location to Change | Verification Command |
|---|-------------------------|------------------------------------|----------------------|
| 1 | **Tighten equity cap for `GROWTH` to 60% and show zero breaches** | `config/rules.yaml` under `risk_classes.GROWTH.asset_class_bands`: set `LARGE_CAP_EQUITY` + `MID_SMALL_CAP_EQUITY` + `INTL_EQUITY` upper bands (or add combined equity check in `src/pms/compliance/rules/r03_asset_bands.py`) so sum <= `0.60`. | `.venv\Scripts\python.exe -m pms run --profile sample` -> verify `active_hard_breaches == 0` |
| 2 | **Add ESG rule `R17` live (e.g., ban `NON_ESG` for `CONSERVATIVE`)** | Create `src/pms/compliance/rules/r17_esg_strict.py` (`check_r17(ctx)`), register `check_r17` in `ALL_RULES` inside `src/pms/compliance/rules/__init__.py`, and add a boundary test in `tests/unit/test_compliance_rules.py`. | `.venv\Scripts\python.exe -m pytest tests/unit/test_compliance_rules.py tests/properties/test_rogue_agent_fuzz.py` |
| 3 | **Add a 6th risk class (e.g., `ULTRA_CONSERVATIVE`)** | (a) Add enum value in `src/pms/domain/enums.py` (`RiskClass`), (b) add policy entry in `config/rules.yaml` (`risk_classes`), (c) add benchmark mix in `src/pms/clients/profiles.py` (`default_benchmark_mix`), (d) include in `_RISK_CLASSES` in `src/pms/clients/generator.py` and `_DOWNGRADE_MAP` in `src/pms/clients/lifecycle.py`. | `.venv\Scripts\python.exe -m mypy --strict src && .venv\Scripts\python.exe -m pytest -q` |
| 4 | **Change rebalance from monthly (21d) to weekly (5d)** | `config/default.yaml`: change `rebalance_frequency_days: 21` to `rebalance_frequency_days: 5` (loaded by `load_sim_config` in `src/pms/engine/simulation.py` and passed to `SupervisorAgent`). | `.venv\Scripts\python.exe -m pms quick` |
| 5 | **Double clients to 100 and show timing** | `config/default.yaml`: change `num_clients: 50` to `num_clients: 100` (or call `run_simulation(cfg, num_clients=100)`). Note `generate_clients` in `src/pms/clients/generator.py` scales linearly for any `count`. | `.venv\Scripts\python.exe -m pms run --profile sample` |
