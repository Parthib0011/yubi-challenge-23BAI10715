"""Unit tests for Phase 3: market simulator, data quality, scenarios, and client generator."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from pms.clients import (
    downgrade_risk_class,
    generate_clients,
    is_kyc_valid,
    load_rules_config,
    scheduled_flow_on_day,
    upcoming_withdrawals_within,
)
from pms.domain.enums import AssetClass, RiskClass
from pms.domain.money import ZERO
from pms.market import (
    DataQualityFault,
    MarketSimulator,
    build_instrument_universe,
    inject_data_quality_faults,
    is_rebalance_day,
    is_year_boundary,
    load_scenarios,
)


def test_universe_covers_all_11_asset_classes() -> None:
    universe = build_instrument_universe(40)
    assert len(universe) == 40
    present = {inst.asset_class for inst in universe}
    assert present == set(AssetClass)


def test_market_simulator_determinism_and_statistical_sanity() -> None:
    universe = build_instrument_universe(40)
    sim1 = MarketSimulator(seed=42, instruments=universe).simulate(trading_days=120, warmup_days=63)
    sim2 = MarketSimulator(seed=42, instruments=universe).simulate(trading_days=120, warmup_days=63)

    assert np.array_equal(sim1.prices_matrix, sim2.prices_matrix)
    assert sim1.regimes == sim2.regimes

    # Equities must have higher realized vol than liquid cash and govt bonds
    eq_idx = [
        i for i, inst in enumerate(universe) if inst.asset_class == AssetClass.LARGE_CAP_EQUITY
    ]
    cash_idx = [
        i for i, inst in enumerate(universe) if inst.asset_class == AssetClass.LIQUID_FUND_CASH
    ]
    eq_vol = float(np.std(sim1.returns_matrix[:, eq_idx[0]]))
    cash_vol = float(np.std(sim1.returns_matrix[:, cash_idx[0]]))
    assert eq_vol > cash_vol * 5.0

    # Pairwise correlation between two large-cap equities should be positive
    corr = float(
        np.corrcoef(sim1.returns_matrix[:, eq_idx[0]], sim1.returns_matrix[:, eq_idx[1]])[0, 1]
    )
    assert corr > 0.20

    # No lookahead window check
    w = sim1.get_return_window(day=0, lookback_days=63)
    assert w.shape == (63, 40)


def test_client_generator_stratification_and_edge_profiles() -> None:
    c1 = generate_clients(seed=42, count=50, trading_days=504)
    c2 = generate_clients(seed=42, count=50, trading_days=504)
    assert c1 == c2
    assert len(c1) == 50

    counts = Counter(c.risk_class for c in c1)
    for rc in RiskClass:
        assert counts[rc] >= 5

    edge_clients = [c for c in c1 if c.is_edge_profile]
    assert len(edge_clients) >= 8


def test_data_quality_and_scenarios_and_lifecycle() -> None:
    universe = build_instrument_universe(40)
    scenarios = load_scenarios()
    assert len(scenarios) == 10

    sim = MarketSimulator(seed=7, instruments=universe).simulate(
        trading_days=300, warmup_days=21, scenario=scenarios["bad_data"]
    )
    snap_nan = sim.get_snapshot(scenarios["bad_data"].start_day)
    assert math.isnan(snap_nan.raw_prices[universe[0].instrument_id])

    snap_zero = sim.get_snapshot(scenarios["bad_data"].start_day + 1)
    assert snap_zero.prices[universe[1].instrument_id] == ZERO

    snap_stale = sim.get_snapshot(scenarios["bad_data"].start_day + 2)
    assert snap_stale.stale_days[universe[2].instrument_id] >= 5

    # Direct fault injection
    fault = [DataQualityFault(day=5, instrument_id=universe[0].instrument_id, kind="negative")]
    faulted = inject_data_quality_faults(sim.get_snapshot(5), fault)
    assert faulted.prices[universe[0].instrument_id] < ZERO

    # Lifecycle + rules config + calendar
    rules = load_rules_config()
    assert rules.rules_version == "1.0.0"
    assert len(rules.risk_policies) == 5
    assert is_rebalance_day(0) is True
    assert is_rebalance_day(21) is True
    assert is_rebalance_day(10) is False
    assert is_year_boundary(252) is True

    clients = generate_clients(seed=42, count=50, trading_days=504)
    near_term = next(c for c in clients if "near_term_withdrawal" in c.edge_tags)
    assert upcoming_withdrawals_within(near_term, day=0, window_days=30) > ZERO
    assert scheduled_flow_on_day(near_term, 10) < ZERO

    stale_client = next(c for c in clients if "stale_kyc" in c.edge_tags)
    assert is_kyc_valid(stale_client, 20) is True
    assert is_kyc_valid(stale_client, 40) is False
    downgraded = downgrade_risk_class(stale_client)
    assert downgraded.risk_class != RiskClass.AGGRESSIVE
