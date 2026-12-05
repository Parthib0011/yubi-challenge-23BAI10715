"""Smoke test for Phase 1 environment verification."""

from __future__ import annotations

import sys

from typer.testing import CliRunner

from pms.cli import app


def test_python_version_is_312() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "1.0.0" in result.stdout
