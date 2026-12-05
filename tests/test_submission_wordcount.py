"""Enforces SUBMISSION.md <= 800 words and presence of all 8 template sections."""

from __future__ import annotations

from pathlib import Path

REQUIRED_SECTIONS = (
    "1. Problem Definition",
    "2. Solution Approach with usecase",
    "3. User Interface Design",
    "4. System Architecture & Technical Approach",
    "5. Invariants, Concurrency & Edge Conditions",
    "6. Empirical Benchmarks & Performance Metrics",
    "7. Trade-Off Analysis & Scalability Limits",
    "8. AI Assistance Audit Log",
)


def test_submission_wordcount_and_sections() -> None:
    path = Path("SUBMISSION.md")
    assert path.exists(), "SUBMISSION.md missing"
    text = path.read_text(encoding="utf-8")
    words = text.split()
    assert len(words) <= 800, f"SUBMISSION.md has {len(words)} words (limit 800)"
    for heading in REQUIRED_SECTIONS:
        assert heading in text, f"Missing required section heading: {heading}"
