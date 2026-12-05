"""Stress scenario specifications and deterministic shock definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class StressScenario:
    """Configuration for a single deterministic stress scenario."""

    scenario_id: str
    name: str
    kind: str
    start_day: int
    duration_days: int
    params: dict[str, Any]


def load_scenarios(path: Path = Path("config/scenarios.yaml")) -> dict[str, StressScenario]:
    """Load all stress scenario definitions from YAML."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    scenarios_raw: dict[str, dict[str, Any]] = raw.get("scenarios", {})
    out: dict[str, StressScenario] = {}
    for sid, cfg in scenarios_raw.items():
        reserved = {"name", "kind", "start_day", "duration_days"}
        params = {k: v for k, v in cfg.items() if k not in reserved}
        out[sid] = StressScenario(
            scenario_id=sid,
            name=str(cfg["name"]),
            kind=str(cfg["kind"]),
            start_day=int(cfg["start_day"]),
            duration_days=int(cfg["duration_days"]),
            params=params,
        )
    return out
