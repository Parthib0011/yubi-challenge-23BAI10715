"""Post-trade and EOD compliance monitor plus deterministic cure-order planner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pms.clients.profiles import RulesConfig
from pms.domain.enums import (
    AssetClass,
    CreditRating,
    OrderIntent,
    OrderSide,
    OrderType,
    SettlementType,
    rating_rank,
)
from pms.domain.models import ClientProfile, Instrument, MarketSnapshot, Order, PortfolioSnapshot
from pms.domain.money import ZERO


@dataclass(frozen=True)
class BreachReport:
    """EOD compliance inspection summary for a single client."""

    client_id: str
    day: int
    passive_breaches: tuple[str, ...]
    buffer_warnings: tuple[str, ...]
    margins_to_limit: dict[str, float]


class ComplianceMonitor:
    """Inspects EOD portfolios for passive drift/lifecycle breaches and plans cures."""

    def __init__(self, instruments: tuple[Instrument, ...], rules: RulesConfig) -> None:
        self.instruments = instruments
        self.rules = rules
        self._inst_list = list(instruments)
        self._instruments_by_id = {inst.instrument_id: inst for inst in instruments}
        self._inst_to_idx = {inst.instrument_id: idx for idx, inst in enumerate(instruments)}

    def inspect_eod(
        self,
        portfolio: PortfolioSnapshot,
        client: ClientProfile,
        market: MarketSnapshot,
        cov_matrix: NDArray[np.float64] | None = None,
    ) -> BreachReport:
        """Check all portfolio-level hard limits and 90% internal buffers at EOD."""
        policy = self.rules.risk_policies[client.risk_class]
        n_inst = len(self._inst_list)
        weights = np.zeros(n_inst, dtype=np.float64)
        nav = float(portfolio.cash)
        vals: dict[str, float] = {}

        for inst_id, pos in portfolio.positions.items():
            if pos.shares <= 0:
                continue
            p = max(0.0, float(market.prices.get(inst_id, ZERO)))
            v = float(pos.shares) * p
            vals[inst_id] = v
            nav += v

        safe_nav = max(nav, 1e-9)
        class_w: dict[AssetClass, float] = {
            AssetClass.LIQUID_FUND_CASH: float(portfolio.cash) / safe_nav
        }
        issuer_w: dict[str, float] = {}
        liq_w = float(portfolio.cash) / safe_nav

        passive: list[str] = []
        warnings: list[str] = []
        margins: dict[str, float] = {}

        for inst_id, v in vals.items():
            w = v / safe_nav
            idx = self._inst_to_idx[inst_id]
            weights[idx] = w
            inst = self._instruments_by_id[inst_id]
            class_w[inst.asset_class] = class_w.get(inst.asset_class, 0.0) + w
            if inst.asset_class not in (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH):
                issuer_w[inst.issuer_id] = issuer_w.get(inst.issuer_id, 0.0) + w
            if inst.settlement in (SettlementType.T0, SettlementType.T1):
                liq_w += w

            if inst.asset_class not in policy.allowed_asset_classes:
                passive.append(f"R01:{inst_id}")
            if (
                inst_id in market.restricted_instruments
                or inst_id in portfolio.restricted_instruments
                or inst.issuer_id in client.restricted_issuers
                or inst.sector in client.esg_exclusions
            ):
                passive.append(f"R06:{inst_id}")

            live_rating = market.credit_ratings.get(inst_id, inst.credit_rating)
            if live_rating == CreditRating.D or (
                rating_rank(live_rating) < rating_rank(policy.min_credit_rating)
            ):
                passive.append(f"R08:{inst_id}")

            if inst.maturity_days > 0:
                max_days = client.horizon_years * 365.0 + float(self.rules.horizon_tolerance_days)
                if float(inst.maturity_days) > max_days:
                    passive.append(f"R10:{inst_id}")

        # R02 single issuer margin
        hard_iss = policy.max_single_issuer_pct
        if client.max_single_issuer_pct is not None:
            hard_iss = min(hard_iss, client.max_single_issuer_pct)
        max_iss_w = max(issuer_w.values(), default=0.0)
        margins["R02_issuer"] = hard_iss - max_iss_w
        if max_iss_w > hard_iss + 1e-6:
            passive.append("R02:issuer_cap")
        elif max_iss_w > hard_iss * self.rules.internal_buffer + 1e-6:
            warnings.append("R02:buffer")

        # R03 asset bands margin (upper)
        worst_band_margin = 1.0
        for ac, w_ac in class_w.items():
            band = policy.asset_class_bands.get(ac)
            if band is None:
                continue
            _, hi = band
            m = hi - w_ac
            worst_band_margin = min(worst_band_margin, m)
            if ac != AssetClass.LIQUID_FUND_CASH:
                if w_ac > hi + 1e-6:
                    passive.append(f"R03:{ac.value}")
                elif w_ac > hi * self.rules.internal_buffer + 1e-6:
                    warnings.append(f"R03:{ac.value}_buffer")
        margins["R03_band_upper"] = worst_band_margin

        # R04 ex-ante vol margin
        if cov_matrix is not None:
            vol = float(np.sqrt(max(0.0, float(weights @ cov_matrix @ weights))))
        else:
            vols = np.array(
                [
                    market.vol_sigma.get(inst.instrument_id, 0.015) * np.sqrt(252.0)
                    for inst in self._inst_list
                ],
                dtype=np.float64,
            )
            vol = float(np.sqrt(max(0.0, float(np.sum((weights * vols) ** 2)))))
        margins["R04_vol"] = policy.max_ex_ante_vol - vol
        if vol > policy.max_ex_ante_vol + 1e-6:
            passive.append("R04:vol_ceiling")
        elif vol > policy.max_ex_ante_vol * self.rules.internal_buffer + 1e-6:
            warnings.append("R04:vol_buffer")

        # R05 liquidity floor margin
        req_liq = min(
            1.0, client.liquidity_need_pct + float(portfolio.upcoming_30d_withdrawals) / safe_nav
        )
        margins["R05_liquidity"] = liq_w - req_liq
        if liq_w < req_liq - 1e-6:
            passive.append("R05:liquidity_floor")

        return BreachReport(
            client_id=client.client_id,
            day=market.day,
            passive_breaches=tuple(sorted(set(passive))),
            buffer_warnings=tuple(sorted(set(warnings))),
            margins_to_limit=margins,
        )

    def plan_cure_orders(
        self,
        portfolio: PortfolioSnapshot,
        client: ClientProfile,
        market: MarketSnapshot,
        cov_matrix: NDArray[np.float64] | None = None,
        order_seq_start: int = 1,
    ) -> tuple[Order, ...]:
        """Generate CURE sell orders to remediate any passive hard or buffer breach."""
        report = self.inspect_eod(portfolio, client, market, cov_matrix)
        if not report.passive_breaches and not report.buffer_warnings:
            return ()

        policy = self.rules.risk_policies[client.risk_class]
        orders: list[Order] = []
        seq = order_seq_start

        nav = float(portfolio.cash)
        for inst_id, pos in portfolio.positions.items():
            nav += float(pos.shares) * max(0.0, float(market.prices.get(inst_id, ZERO)))
        safe_nav = max(nav, 1e-9)

        # 1. Full exit of ineligible / restricted / downgraded / over-horizon holdings
        exited: set[str] = set()
        for inst_id, pos in sorted(portfolio.positions.items()):
            if pos.shares <= 0:
                continue
            inst = self._instruments_by_id[inst_id]
            live_rating = market.credit_ratings.get(inst_id, inst.credit_rating)
            bad_eligibility = inst.asset_class not in policy.allowed_asset_classes
            bad_restrict = (
                inst_id in market.restricted_instruments
                or inst_id in portfolio.restricted_instruments
                or inst.issuer_id in client.restricted_issuers
                or inst.sector in client.esg_exclusions
            )
            bad_rating = live_rating == CreditRating.D or (
                rating_rank(live_rating) < rating_rank(policy.min_credit_rating)
            )
            bad_horizon = inst.maturity_days > 0 and (
                float(inst.maturity_days)
                > client.horizon_years * 365.0 + float(self.rules.horizon_tolerance_days)
            )
            if bad_eligibility or bad_restrict or bad_rating or bad_horizon:
                adv = market.adv_shares.get(inst_id, inst.adv_shares)
                max_slice = max(1, int(adv * self.rules.max_adv_participation))
                sell_q = min(pos.shares, max_slice)
                price = market.prices.get(inst_id, ZERO)
                if price > ZERO and sell_q > 0:
                    orders.append(
                        Order(
                            order_id=f"CURE-{client.client_id}-D{market.day}-{seq:03d}",
                            client_id=client.client_id,
                            instrument_id=inst_id,
                            side=OrderSide.SELL,
                            shares=sell_q,
                            order_type=OrderType.MARKET,
                            intent=OrderIntent.CURE,
                            day=market.day,
                            rationale="Compliance cure: exit ineligible or downgraded asset",
                        )
                    )
                    seq += 1
                    exited.add(inst_id)

        # 2. Trim over-limit issuer, asset-class band, vol, or liquidity shortfall
        need_trim = any(
            b.startswith(("R02", "R03", "R04", "R05"))
            for b in (*report.passive_breaches, *report.buffer_warnings)
        )
        if need_trim:
            hard_iss = policy.max_single_issuer_pct
            if client.max_single_issuer_pct is not None:
                hard_iss = min(hard_iss, client.max_single_issuer_pct)
            eff_iss = hard_iss * self.rules.internal_buffer

            issuer_w_map: dict[str, float] = {}
            for iid, p_item in portfolio.positions.items():
                if p_item.shares <= 0:
                    continue
                m_inst = self._instruments_by_id[iid]
                if m_inst.asset_class in (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH):
                    continue
                ip = float(market.prices.get(iid, ZERO))
                if ip > 0.0:
                    w_i = (float(p_item.shares) * ip) / safe_nav
                    issuer_w_map[m_inst.issuer_id] = (
                        issuer_w_map.get(m_inst.issuer_id, 0.0) + w_i
                    )

            for inst_id, pos in sorted(portfolio.positions.items()):
                if pos.shares <= 0 or inst_id in exited:
                    continue
                inst = self._instruments_by_id[inst_id]
                if inst.asset_class == AssetClass.LIQUID_FUND_CASH:
                    continue
                p = float(market.prices.get(inst_id, ZERO))
                if p <= 0.0:
                    continue
                iss_total_w = issuer_w_map.get(inst.issuer_id, 0.0)
                trim_ratio = 0.0
                if (
                    inst.asset_class != AssetClass.GOVT_BOND
                    and iss_total_w > eff_iss
                ):
                    trim_ratio = max(trim_ratio, (iss_total_w - eff_iss * 0.90) / iss_total_w)
                if (
                    "R04:vol_ceiling" in report.passive_breaches
                    or "R04:vol_buffer" in report.buffer_warnings
                ):
                    eff_vol = policy.max_ex_ante_vol * self.rules.internal_buffer
                    cur_vol = policy.max_ex_ante_vol - report.margins_to_limit.get("R04_vol", 0.0)
                    vol_trim = (
                        max(0.25, 1.0 - (eff_vol * 0.90) / cur_vol)
                        if cur_vol > eff_vol and cur_vol > 1e-6
                        else 0.25
                    )
                    trim_ratio = max(trim_ratio, vol_trim)
                if "R05:liquidity_floor" in report.passive_breaches and (
                    inst.settlement == SettlementType.T2
                ):
                    trim_ratio = max(trim_ratio, 0.50)

                band = policy.asset_class_bands.get(inst.asset_class)
                if band is not None:
                    _, max_ac = band
                    if f"R03:{inst.asset_class.value}" in report.passive_breaches or (
                        f"R03:{inst.asset_class.value}_buffer" in report.buffer_warnings
                    ):
                        trim_ratio = max(trim_ratio, 0.20 if max_ac > 0 else 1.0)

                if trim_ratio > 0.0:
                    adv = market.adv_shares.get(inst_id, inst.adv_shares)
                    max_slice = max(1, int(adv * self.rules.max_adv_participation))
                    sell_q = min(pos.shares, max_slice, max(1, math.ceil(pos.shares * trim_ratio)))
                    orders.append(
                        Order(
                            order_id=f"CURE-{client.client_id}-D{market.day}-{seq:03d}",
                            client_id=client.client_id,
                            instrument_id=inst_id,
                            side=OrderSide.SELL,
                            shares=sell_q,
                            order_type=OrderType.MARKET,
                            intent=OrderIntent.CURE,
                            day=market.day,
                            rationale="Compliance cure: trim passive concentration/vol/liquidity breach",  # noqa: E501
                        )
                    )
                    seq += 1

        return tuple(orders)
