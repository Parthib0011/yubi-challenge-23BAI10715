"""Trading calendar utilities for the 504-day (2-year) simulation."""

from __future__ import annotations


def is_rebalance_day(day: int, frequency_days: int = 21) -> bool:
    """Return True if day is a scheduled monthly rebalance date (including day 0)."""
    if day < 0:
        return False
    return day == 0 or (day % frequency_days == 0)


def is_year_boundary(day: int, trading_days_per_year: int = 252) -> bool:
    """Return True at the start of a new trading year (day 252, 504, ...)."""
    return day > 0 and (day % trading_days_per_year == 0)


def is_within_days(current_day: int, target_day: int, window_days: int = 30) -> bool:
    """Return True if target_day falls in [current_day, current_day + window_days]."""
    return current_day <= target_day <= current_day + window_days
