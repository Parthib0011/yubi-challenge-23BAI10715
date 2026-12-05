"""Seeded stratified 50-client profile generator including >= 8 hard edge profiles."""

from __future__ import annotations

from decimal import Decimal

from numpy.random import PCG64, Generator

from pms.clients.profiles import default_benchmark_mix
from pms.domain.enums import RiskClass
from pms.domain.models import ClientProfile
from pms.domain.money import round_cash

_RISK_CLASSES = (
    RiskClass.CONSERVATIVE,
    RiskClass.MODERATE_CONSERVATIVE,
    RiskClass.BALANCED,
    RiskClass.GROWTH,
    RiskClass.AGGRESSIVE,
)

_ESG_SECTOR_POOL = ("ENERGY", "TOBACCO", "CRYPTO", "LEVERAGED", "INFRA")


def generate_clients(
    seed: int, count: int = 50, trading_days: int = 504
) -> tuple[ClientProfile, ...]:
    """Generate `count` stratified client profiles with >=5 per risk class and >=8 edge cases."""
    rng = Generator(PCG64(seed + 10_000))
    clients: list[ClientProfile] = []

    edge_templates: dict[int, tuple[str, ...]] = {
        0: ("tiny_capital",),
        1: ("full_liquidity_need",),
        2: ("near_term_withdrawal",),
        3: ("heavy_esg_exclusions",),
        4: ("stale_kyc",),
        5: ("short_horizon",),
        6: ("tight_issuer_cap",),
        7: ("combined_liquidity_esg",),
    }

    for i in range(count):
        rc = _RISK_CLASSES[i % len(_RISK_CLASSES)]
        tags = edge_templates.get(i, ())
        is_edge = len(tags) > 0

        # Log-uniform capital between 10L (1e6) and 10Cr (1e8)
        cap_float = float(10.0 ** rng.uniform(6.0, 8.0))
        capital = round_cash(round(cap_float, -3))

        horizon = float(round(rng.uniform(2.0, 12.0), 1))
        liq_need = float(round(rng.uniform(0.05, 0.25), 2))
        esg_ex: set[str] = set()
        if rng.random() < 0.35:
            esg_ex.add(str(rng.choice(["TOBACCO", "ENERGY"])))
        restricted_iss: set[str] = set()
        if rng.random() < 0.25:
            restricted_iss.add(f"ISS_{int(rng.integers(1, 10)):02d}")
        issuer_override: float | None = None
        if rng.random() < 0.20:
            issuer_override = float(round(rng.uniform(0.05, 0.08), 2))

        kyc_day = trading_days + int(rng.integers(30, 365))
        flows: list[tuple[int, Decimal]] = []
        # Monthly scheduled deposits/withdrawals
        for m in range(1, max(2, trading_days // 21)):
            day_m = m * 21
            if day_m >= trading_days:
                break
            if rng.random() < 0.45:
                sign = 1 if rng.random() < 0.65 else -1
                mag = float(capital) * float(rng.uniform(0.01, 0.03))
                flows.append((day_m, round_cash(sign * mag)))

        # Apply deterministic hard edge overrides for first 8 clients
        if "tiny_capital" in tags:
            capital = Decimal("50000.00")
            flows = []
        if "full_liquidity_need" in tags:
            liq_need = 1.0
            flows = []
        if "near_term_withdrawal" in tags:
            flows = [(10, round_cash(-float(capital) * 0.30)), *flows]
        if "heavy_esg_exclusions" in tags:
            esg_ex = set(_ESG_SECTOR_POOL)
        if "stale_kyc" in tags:
            kyc_day = 25
        if "short_horizon" in tags:
            horizon = 0.4
        if "tight_issuer_cap" in tags:
            issuer_override = 0.04
        if "combined_liquidity_esg" in tags:
            liq_need = 0.90
            horizon = 1.5
            esg_ex = {"TOBACCO", "ENERGY", "CRYPTO", "LEVERAGED"}

        clients.append(
            ClientProfile(
                client_id=f"C{i + 1:03d}",
                risk_class=rc,
                initial_capital=capital,
                horizon_years=horizon,
                liquidity_need_pct=liq_need,
                esg_exclusions=frozenset(esg_ex),
                restricted_issuers=frozenset(restricted_iss),
                max_single_issuer_pct=issuer_override,
                kyc_valid_until_day=kyc_day,
                benchmark_mix=default_benchmark_mix(rc),
                monthly_flow_schedule=tuple(sorted(flows, key=lambda x: x[0])),
                is_edge_profile=is_edge,
                edge_tags=tags,
            )
        )

    return tuple(clients)
