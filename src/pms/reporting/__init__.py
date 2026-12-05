"""Reporting, metrics, HTML report, and submission numbers package."""

from pms.reporting.metrics import ClientMetrics, bootstrap_mean_ci, compute_client_metrics
from pms.reporting.report import generate_html_report
from pms.reporting.submission_numbers import render_submission_markdown

__all__ = [
    "ClientMetrics",
    "bootstrap_mean_ci",
    "compute_client_metrics",
    "generate_html_report",
    "render_submission_markdown",
]
