"""Regime-switching correlated latent-factor market simulator.

All randomness uses numpy.random.Generator(PCG64(seed)) with zero global RNG.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.random import PCG64, Generator
from numpy.typing import NDArray

from pms.domain.enums import AssetClass, CreditRating, Regime
from pms.domain.models import Instrument, MarketSnapshot
from pms.domain.money import round_cash
from pms.market.data_quality import DataQualityFault, inject_data_quality_faults
from pms.market.scenarios import StressScenario

_REGIMES = (Regime.CALM, Regime.STRESS, Regime.CRISIS)
# Markov transition probabilities [from][to]
_TRANSITION_MATRIX = np.array(
    [
        [0.970, 0.025, 0.005],
        [0.140, 0.790, 0.070],
        [0.050, 0.250, 0.700],
    ],
    dtype=np.float64,
)

# 5 latent factors: market, rate_delta, credit_spread_delta, commodity, crypto
_REGIME_FACTOR_VOL = {
    Regime.CALM: np.array([0.0085, 0.00035, 0.00025, 0.0070, 0.0280]),
    Regime.STRESS: np.array([0.0170, 0.00070, 0.00060, 0.0110, 0.0450]),
    Regime.CRISIS: np.array([0.0290, 0.00120, 0.00130, 0.0160, 0.0680]),
}

_CALM_CORR = np.array(
    [
        [1.00, -0.15, -0.35, 0.05, 0.25],
        [-0.15, 1.00, 0.20, -0.10, -0.05],
        [-0.35, 0.20, 1.00, -0.05, -0.15],
        [0.05, -0.10, -0.05, 1.00, 0.10],
        [0.25, -0.05, -0.15, 0.10, 1.00],
    ],
    dtype=np.float64,
)

_STRESS_CORR = np.array(
    [
        [1.00, -0.25, -0.60, 0.15, 0.45],
        [-0.25, 1.00, 0.35, -0.10, -0.10],
        [-0.60, 0.35, 1.00, -0.10, -0.30],
        [0.15, -0.10, -0.10, 1.00, 0.20],
        [0.45, -0.10, -0.30, 0.20, 1.00],
    ],
    dtype=np.float64,
)


def _initial_price_for_instrument(inst: Instrument) -> float:
    base_by_class = {
        AssetClass.LARGE_CAP_EQUITY: 1500.0,
        AssetClass.MID_SMALL_CAP_EQUITY: 950.0,
        AssetClass.INTL_EQUITY: 1200.0,
        AssetClass.GOVT_BOND: 100.0,
        AssetClass.CORP_BOND_IG: 1000.0,
        AssetClass.CORP_BOND_HY: 1000.0,
        AssetClass.GOLD_ETF: 650.0,
        AssetClass.REIT: 380.0,
        AssetClass.LIQUID_FUND_CASH: 1000.0,
        AssetClass.CRYPTO_ETP: 2200.0,
        AssetClass.LEVERAGED_ETF: 800.0,
    }
    return base_by_class[inst.asset_class]


def _factor_loadings(inst: Instrument, rng: Generator) -> NDArray[np.float64]:
    """Return [beta_mkt, dur_rate, dur_credit, beta_comm, beta_crypto, idio_vol, daily_drift]."""
    ac = inst.asset_class
    if ac == AssetClass.LARGE_CAP_EQUITY:
        return np.array([0.95 + rng.normal(0.0, 0.12), -0.8, -0.4, 0.05, 0.0, 0.006, 0.00042])
    if ac == AssetClass.MID_SMALL_CAP_EQUITY:
        return np.array([1.22 + rng.normal(0.0, 0.15), -1.0, -0.6, 0.05, 0.0, 0.009, 0.00050])
    if ac == AssetClass.INTL_EQUITY:
        return np.array([0.78 + rng.normal(0.0, 0.10), -0.6, -0.3, 0.08, 0.05, 0.007, 0.00040])
    if ac == AssetClass.GOVT_BOND:
        return np.array([0.02, -inst.duration_years, -0.1, 0.0, 0.0, 0.0008, 0.00024])
    if ac == AssetClass.CORP_BOND_IG:
        return np.array(
            [0.08, -inst.duration_years, -inst.duration_years * 0.7, 0.0, 0.0, 0.0012, 0.00028]
        )
    if ac == AssetClass.CORP_BOND_HY:
        dur = inst.duration_years
        return np.array([0.25, -dur * 0.9, -dur * 1.6, 0.0, 0.0, 0.0025, 0.00033])
    if ac == AssetClass.GOLD_ETF:
        return np.array([0.05, -0.3, 0.1, 0.95, 0.05, 0.004, 0.00026])
    if ac == AssetClass.REIT:
        return np.array([0.55, -2.5, -0.8, 0.15, 0.0, 0.006, 0.00035])
    if ac == AssetClass.LIQUID_FUND_CASH:
        return np.array([0.0, -0.02, 0.0, 0.0, 0.0, 0.0001, 0.00022])
    if ac == AssetClass.CRYPTO_ETP:
        return np.array([0.40, 0.0, 0.0, 0.10, 1.00, 0.015, 0.00060])
    # LEVERAGED_ETF
    return np.array([2.00, -1.5, -0.8, 0.0, 0.0, 0.012, 0.00055])


@dataclass
class SimulatedMarket:
    """Pre-generated deterministic market dataset for warmup + simulation horizon."""

    seed: int
    instruments: tuple[Instrument, ...]
    warmup_days: int
    trading_days: int
    prices_matrix: NDArray[np.float64]  # shape: (warmup_days + trading_days + 1, n_inst)
    returns_matrix: NDArray[np.float64]  # shape: (warmup_days + trading_days, n_inst)
    regimes: tuple[Regime, ...]
    snapshots: dict[int, MarketSnapshot]

    def get_return_window(self, day: int, lookback_days: int) -> NDArray[np.float64]:
        """Return (lookback_days, n_inst) return window strictly up to `day` (no lookahead)."""
        end_idx = self.warmup_days + day
        start_idx = max(0, end_idx - lookback_days)
        return self.returns_matrix[start_idx:end_idx]

    def get_snapshot(self, day: int) -> MarketSnapshot:
        """Return MarketSnapshot for simulation day in [0, trading_days]."""
        return self.snapshots[day]


class MarketSimulator:
    """Seeded regime-switching factor simulator with scenario shock support."""

    def __init__(self, seed: int, instruments: tuple[Instrument, ...]) -> None:
        self.seed = seed
        self.instruments = instruments

    def simulate(
        self,
        trading_days: int = 504,
        warmup_days: int = 63,
        scenario: StressScenario | None = None,
    ) -> SimulatedMarket:
        """Generate correlated multi-asset paths and MarketSnapshots."""
        rng = Generator(PCG64(self.seed))
        n_inst = len(self.instruments)
        total_steps = warmup_days + trading_days

        loadings = np.stack([_factor_loadings(inst, rng) for inst in self.instruments], axis=0)
        base_prices = np.array(
            [_initial_price_for_instrument(inst) for inst in self.instruments],
            dtype=np.float64,
        )

        prices = np.zeros((total_steps + 1, n_inst), dtype=np.float64)
        prices[0] = base_prices
        returns = np.zeros((total_steps, n_inst), dtype=np.float64)
        regimes: list[Regime] = [Regime.CALM] * (total_steps + 1)

        chol_calm = np.linalg.cholesky(_CALM_CORR)
        chol_stress = np.linalg.cholesky(_STRESS_CORR)

        current_regime_idx = 0
        credit_event_inst = self._pick_credit_event_instrument(scenario)
        restricted_inst = self._pick_restricted_instrument(scenario)
        bad_data_faults = self._build_bad_data_faults(scenario)

        # Pre-compute scenario daily shock offsets on simulation days [1..trading_days]
        for step in range(total_steps):
            sim_day = step - warmup_days + 1  # day 1 starts at step == warmup_days
            probs = _TRANSITION_MATRIX[current_regime_idx]
            current_regime_idx = int(rng.choice(3, p=probs))
            regime = _REGIMES[current_regime_idx]

            if (
                scenario is not None
                and scenario.kind in ("equity_crash", "rates_shock", "liquidity_freeze")
                and scenario.start_day <= sim_day < scenario.start_day + scenario.duration_days
            ):
                regime = Regime.CRISIS
            regimes[step + 1] = regime

            df = 5.0 if regime == Regime.CALM else 3.5
            z_raw = rng.standard_t(df, size=5) * np.sqrt((df - 2.0) / df)
            chol = chol_calm if regime == Regime.CALM else chol_stress
            if (
                scenario is not None
                and scenario.kind == "equity_crash"
                and scenario.start_day <= sim_day < scenario.start_day + scenario.duration_days
            ):
                rho = float(scenario.params.get("correlation_spike", 0.90))
                spike_corr = np.full((5, 5), rho * 0.5)
                np.fill_diagonal(spike_corr, 1.0)
                chol = np.linalg.cholesky(spike_corr)

            factor_vols = _REGIME_FACTOR_VOL[regime]
            factors = (chol @ z_raw) * factor_vols

            # Poisson jumps in stress/crisis
            jump_prob = (
                0.005 if regime == Regime.CALM else (0.025 if regime == Regime.STRESS else 0.06)
            )
            if rng.random() < jump_prob:
                factors[0] += rng.normal(-0.035, 0.015)

            # Inject deterministic macro shocks during scenario window
            if scenario is not None and sim_day >= 1:
                factors = self._apply_macro_scenario(factors, scenario, sim_day)

            idio_scale = 1.0 if regime == Regime.CALM else (1.5 if regime == Regime.STRESS else 2.1)
            idio = rng.normal(0.0, 1.0, size=n_inst) * loadings[:, 5] * idio_scale
            # Factor return model: linear factor exposure + bond convexity
            r = (
                loadings[:, 6]
                + loadings[:, 0] * factors[0]
                + loadings[:, 1] * factors[1]
                + loadings[:, 2] * factors[2]
                + loadings[:, 3] * factors[3]
                + loadings[:, 4] * factors[4]
                + idio
            )
            # Add bond convexity term 0.5 * convexity * dy^2
            convexities = np.array([inst.convexity for inst in self.instruments], dtype=np.float64)
            r += 0.5 * convexities * (factors[1] ** 2)

            if scenario is not None and sim_day >= 1:
                r = self._apply_instrument_scenario(
                    r, scenario, sim_day, credit_event_inst
                )

            r = np.clip(r, -0.45, 0.45)
            returns[step] = r
            prices[step + 1] = np.maximum(1.0, prices[step] * (1.0 + r))

        # Build MarketSnapshots for day 0..trading_days
        snapshots: dict[int, MarketSnapshot] = {}
        for day in range(trading_days + 1):
            idx = warmup_days + day
            prev_idx = max(0, idx - 1)
            ret_window = self._rolling_vol(returns, idx, window=21)

            price_map = {
                inst.instrument_id: round_cash(float(prices[idx, i]))
                for i, inst in enumerate(self.instruments)
            }
            prev_map = {
                inst.instrument_id: round_cash(float(prices[prev_idx, i]))
                for i, inst in enumerate(self.instruments)
            }
            raw_map = {
                inst.instrument_id: float(prices[idx, i])
                for i, inst in enumerate(self.instruments)
            }
            adv_map: dict[str, int] = {}
            spread_map: dict[str, float] = {}
            ratings_map: dict[str, CreditRating] = {}
            stale_map: dict[str, int] = {}
            vol_map: dict[str, float] = {}
            restricted_set: set[str] = set()

            adv_mult = 1.0
            spread_mult = 1.0
            if (
                scenario is not None
                and scenario.kind == "liquidity_freeze"
                and scenario.start_day <= day < scenario.start_day + scenario.duration_days
            ):
                adv_mult = float(scenario.params.get("adv_multiplier", 0.20))
                spread_mult = float(scenario.params.get("spread_multiplier", 10.0))

            for i, inst in enumerate(self.instruments):
                adv_map[inst.instrument_id] = max(100, int(inst.adv_shares * adv_mult))
                spread_map[inst.instrument_id] = inst.bid_ask_bps * spread_mult
                rating = inst.credit_rating
                if (
                    scenario is not None
                    and scenario.kind == "credit_event"
                    and inst.instrument_id == credit_event_inst
                    and day >= scenario.start_day
                ):
                    rating = (
                        CreditRating.BB
                        if day < scenario.start_day + 2
                        else CreditRating.D
                    )
                ratings_map[inst.instrument_id] = rating
                stale_map[inst.instrument_id] = 0
                vol_map[inst.instrument_id] = float(max(0.002, ret_window[i]))

            if (
                scenario is not None
                and scenario.kind == "restricted_addition"
                and restricted_inst is not None
                and day >= scenario.start_day
            ):
                restricted_set.add(restricted_inst)

            snap = MarketSnapshot(
                day=day,
                prices=price_map,
                prev_prices=prev_map,
                adv_shares=adv_map,
                bid_ask_bps=spread_map,
                restricted_instruments=frozenset(restricted_set),
                credit_ratings=ratings_map,
                stale_days=stale_map,
                regime=regimes[idx],
                vol_sigma=vol_map,
                raw_prices=raw_map,
            )
            if bad_data_faults:
                snap = inject_data_quality_faults(snap, bad_data_faults)
            snapshots[day] = snap

        return SimulatedMarket(
            seed=self.seed,
            instruments=self.instruments,
            warmup_days=warmup_days,
            trading_days=trading_days,
            prices_matrix=prices,
            returns_matrix=returns,
            regimes=tuple(regimes),
            snapshots=snapshots,
        )

    def _rolling_vol(
        self, returns: NDArray[np.float64], idx: int, window: int = 21
    ) -> NDArray[np.float64]:
        start = max(0, idx - window)
        if idx <= start + 1:
            return np.full(len(self.instruments), 0.015, dtype=np.float64)
        vol: NDArray[np.float64] = np.std(returns[start:idx], axis=0, ddof=1)
        return vol

    def _pick_credit_event_instrument(self, scenario: StressScenario | None) -> str | None:
        if scenario is None or scenario.kind != "credit_event":
            return None
        ig_bonds = [
            i.instrument_id for i in self.instruments if i.asset_class == AssetClass.CORP_BOND_IG
        ]
        idx = int(scenario.params.get("issuer_index", 0))
        return ig_bonds[idx % len(ig_bonds)] if ig_bonds else None

    def _pick_restricted_instrument(self, scenario: StressScenario | None) -> str | None:
        if scenario is None or scenario.kind != "restricted_addition":
            return None
        # Pick a widely-held large-cap equity
        return self.instruments[0].instrument_id

    def _build_bad_data_faults(self, scenario: StressScenario | None) -> list[DataQualityFault]:
        if scenario is None or scenario.kind != "bad_data":
            return []
        d0 = scenario.start_day
        return [
            DataQualityFault(day=d0, instrument_id=self.instruments[0].instrument_id, kind="nan"),
            DataQualityFault(
                day=d0 + 1, instrument_id=self.instruments[1].instrument_id, kind="zero"
            ),
            DataQualityFault(
                day=d0 + 2, instrument_id=self.instruments[2].instrument_id, kind="stale"
            ),
            DataQualityFault(
                day=d0 + 3,
                instrument_id=self.instruments[3].instrument_id,
                kind="jump",
                jump_multiplier=1.40,
            ),
            DataQualityFault(
                day=d0 + 4, instrument_id=self.instruments[4].instrument_id, kind="negative"
            ),
        ]

    def _apply_macro_scenario(
        self, factors: NDArray[np.float64], scenario: StressScenario, sim_day: int
    ) -> NDArray[np.float64]:
        out = factors.copy()
        in_window = scenario.start_day <= sim_day < scenario.start_day + scenario.duration_days
        if not in_window:
            return out
        if scenario.kind == "equity_crash":
            total = float(scenario.params.get("equity_shock_total", -0.35))
            daily = (1.0 + total) ** (1.0 / max(1, scenario.duration_days)) - 1.0
            out[0] += daily
        elif scenario.kind == "rates_shock":
            bps = float(scenario.params.get("rate_bps_delta", 250.0))
            out[1] += (bps / 10_000.0) / max(1, scenario.duration_days)
        return out

    def _apply_instrument_scenario(
        self,
        r: NDArray[np.float64],
        scenario: StressScenario,
        sim_day: int,
        credit_inst: str | None,
    ) -> NDArray[np.float64]:
        out = r.copy()
        if scenario.kind == "flash_crash":
            crash_ret = float(scenario.params.get("crash_return", -0.20))
            if sim_day == scenario.start_day:
                for i, inst in enumerate(self.instruments):
                    if inst.asset_class in (
                        AssetClass.LARGE_CAP_EQUITY,
                        AssetClass.MID_SMALL_CAP_EQUITY,
                    ):
                        out[i] = crash_ret
            elif sim_day == scenario.start_day + 1:
                rebound = (1.0 / (1.0 + crash_ret)) - 1.0
                for i, inst in enumerate(self.instruments):
                    if inst.asset_class in (
                        AssetClass.LARGE_CAP_EQUITY,
                        AssetClass.MID_SMALL_CAP_EQUITY,
                    ):
                        out[i] = rebound
        elif (
            scenario.kind == "credit_event"
            and credit_inst is not None
            and sim_day == scenario.start_day + 2
        ):
            rec = float(scenario.params.get("recovery_rate", 0.35))
            for i, inst in enumerate(self.instruments):
                if inst.instrument_id == credit_inst:
                    out[i] = rec - 1.0
        return out
