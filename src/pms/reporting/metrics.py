"""Portfolio performance, risk, and statistical bootstrap metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray


@dataclass(frozen=True)
class ClientMetrics:
    """Comprehensive performance and compliance metrics for one client portfolio."""

    client_id: str
    risk_class: str
    is_edge_profile: bool
    initial_nav: float
    final_nav: float
    net_flows: float
    total_return: float
    annualised_vol: float
    sharpe: float
    sortino: float
    max_drawdown: float
    tracking_error: float
    turnover: float
    cost_drag: float
    var95_exceedance_rate: float
    time_in_band_pct: float


def compute_daily_twr_returns(
    nav_series: NDArray[np.float64], flows_series: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Compute flow-adjusted daily time-weighted returns."""
    n = len(nav_series)
    if n < 2:
        return np.zeros(0, dtype=np.float64)
    rets = np.zeros(n - 1, dtype=np.float64)
    for t in range(1, n):
        denom = nav_series[t - 1]
        if denom > 1e-6:
            rets[t - 1] = (nav_series[t] - flows_series[t] - denom) / denom
        else:
            rets[t - 1] = 0.0
    return np.clip(rets, -0.99, 5.0)


def compute_client_metrics(
    client_id: str,
    risk_class: str,
    is_edge_profile: bool,
    nav_series: NDArray[np.float64],
    flows_series: NDArray[np.float64],
    bench_returns: NDArray[np.float64],
    var95_forecasts: NDArray[np.float64],
    total_traded_notional: float,
    total_costs: float,
    days_in_band: int,
    total_days: int,
) -> ClientMetrics:
    """Compute standard financial & compliance metrics for a simulated client."""
    rets = compute_daily_twr_returns(nav_series, flows_series)
    if len(rets) == 0:
        rets = np.zeros(1, dtype=np.float64)

    total_ret = float(np.prod(1.0 + rets) - 1.0)
    mean_d = float(np.mean(rets))
    std_d = float(np.std(rets, ddof=1)) if len(rets) > 1 else 0.0
    ann_vol = std_d * float(np.sqrt(252.0))
    rf_daily = 0.05 / 252.0
    excess_mean = mean_d - rf_daily
    sharpe = (excess_mean * 252.0) / ann_vol if ann_vol > 1e-8 else 0.0

    downside = rets[rets < rf_daily] - rf_daily
    down_std = (
        float(np.sqrt(np.mean(downside**2))) * float(np.sqrt(252.0))
        if len(downside) > 0
        else 0.0
    )
    sortino = (excess_mean * 252.0) / down_std if down_std > 1e-8 else 0.0

    # Max drawdown from cumulative wealth index
    wealth = np.cumprod(1.0 + rets)
    wealth_with_start = np.concatenate([np.array([1.0]), wealth])
    peaks = np.maximum.accumulate(wealth_with_start)
    drawdowns = (wealth_with_start - peaks) / np.maximum(peaks, 1e-9)
    max_dd = float(-np.min(drawdowns))

    # Tracking error vs client benchmark
    min_len = min(len(rets), len(bench_returns))
    if min_len > 1:
        active = rets[:min_len] - bench_returns[:min_len]
        te = float(np.std(active, ddof=1)) * float(np.sqrt(252.0))
    else:
        te = 0.0

    avg_nav = max(1.0, float(np.mean(nav_series)))
    years = max(1.0 / 252.0, float(len(rets)) / 252.0)
    turnover = (total_traded_notional / avg_nav) / years
    cost_drag = (total_costs / avg_nav) / years

    # VaR95 exceedance rate: fraction of days where loss > VaR95 forecast
    n_var = min(len(rets), len(var95_forecasts))
    if n_var > 0:
        exceed = np.sum((-rets[:n_var]) > np.maximum(var95_forecasts[:n_var], 1e-5))
        var_exc_rate = float(exceed) / float(n_var)
    else:
        var_exc_rate = 0.0

    tib = (float(days_in_band) / float(max(1, total_days))) * 100.0

    return ClientMetrics(
        client_id=client_id,
        risk_class=risk_class,
        is_edge_profile=is_edge_profile,
        initial_nav=float(nav_series[0]),
        final_nav=float(nav_series[-1]),
        net_flows=float(np.sum(flows_series)),
        total_return=total_ret,
        annualised_vol=ann_vol,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=max_dd,
        tracking_error=te,
        turnover=turnover,
        cost_drag=cost_drag,
        var95_exceedance_rate=var_exc_rate,
        time_in_band_pct=tib,
    )


def bootstrap_mean_ci(
    values: list[float] | NDArray[np.float64],
    seed: int = 999,
    n_boot: int = 1000,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low_95, ci_high_95) using seeded PCG64 bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = Generator(PCG64(seed))
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return mean_val, lo, hi
