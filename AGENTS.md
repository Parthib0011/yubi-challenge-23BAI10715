# Workspace Rules

Follow `project_spec` (Problem 5 - Autonomous Portfolio Management System) strictly:
- Always work inside `.venv` (Python 3.12) and install only from pinned `requirements.txt`.
- Never bypass `src/pms/compliance/gate.py` (`ApprovedOrder` token required by `ExecutionAgent`).
- Keep all money/ledger math in `decimal.Decimal` (`ROUND_HALF_EVEN`, 2dp cash, integer shares).
- Use `numpy.random.Generator(numpy.random.PCG64(seed))` only — no global RNG, no wall-clock time, no network calls.
- Fail closed: any agent exception, timeout, or NaN produces `SAFE_HOLD`.
- Log real AI bugs encountered and fixed into `docs/ai_audit_notes.md` immediately.
- Run `make lint type test` (or `.venv` equivalents) after every phase.
