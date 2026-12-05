"""Ledoit-Wolf shrinkage covariance and constrained portfolio optimizer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from pms.clients.profiles import RulesConfig
from pms.domain.enums import AssetClass, CreditRating, SettlementType, rating_rank
from pms.domain.models import ClientProfile, Instrument, MarketSnapshot


def ledoit_wolf_covariance(
    returns: NDArray[np.float64], annualize: int = 252
) -> NDArray[np.float64]:
    """Compute Ledoit-Wolf shrinkage covariance toward scaled identity (pure numpy).

    Shrinks noisy sample covariance toward mu * I to prevent extreme optimizer weights
    and ill-conditioned inversion when T ~ N.
    """
    t_obs, n_assets = returns.shape
    if t_obs < 2:
        return np.eye(n_assets, dtype=np.float64) * (0.015**2) * float(annualize)

    x = returns - np.mean(returns, axis=0, keepdims=True)
    sample = (x.T @ x) / float(t_obs)
    mu = float(np.trace(sample)) / float(n_assets)
    target = mu * np.eye(n_assets, dtype=np.float64)
    delta2 = float(np.sum((sample - target) ** 2))

    if delta2 <= 1e-16:
        cov = target * float(annualize)
        return 0.5 * (cov + cov.T)

    x2 = x**2
    beta_mat = (x2.T @ x2) / float(t_obs) - (sample**2)
    beta_bar2 = float(np.sum(beta_mat)) / float(t_obs)
    beta2 = min(max(0.0, beta_bar2), delta2)
    shrinkage = beta2 / delta2

    shrunk = shrinkage * target + (1.0 - shrinkage) * sample
    cov_annual: NDArray[np.float64] = shrunk * float(annualize)
    cov_annual = 0.5 * (cov_annual + cov_annual.T)
    cov_out: NDArray[np.float64] = cov_annual + np.eye(n_assets, dtype=np.float64) * 1e-8
    return cov_out


def compute_feasible_target_weights(
    client: ClientProfile,
    instruments: tuple[Instrument, ...],
    market: MarketSnapshot,
    returns_window: NDArray[np.float64],
    cov_annual: NDArray[np.float64],
    rules: RulesConfig,
    risk_parity_blend: float = 0.5,
    max_iter: int = 60,
    unconstrained: bool = False,
) -> dict[str, float]:
    """Compute target weights via reduced-subspace SLSQP with analytical gradients.

    When `unconstrained=True` (used ONLY in gate-disabled ablation tests), optimizes
    unconstrained mean-variance without suitability or concentration guards.
    """
    n = len(instruments)
    if returns_window.shape[0] >= 5:
        mu_daily = np.mean(returns_window, axis=0)
        mu_annual = np.clip(mu_daily * 252.0, -0.25, 0.40)
    else:
        mu_annual = np.full(n, 0.06, dtype=np.float64)

    if unconstrained:
        inv_cov = np.linalg.pinv(cov_annual + np.eye(n) * 1e-4)
        raw = np.maximum(inv_cov @ np.maximum(mu_annual, 0.01), 0.0)
        s = float(np.sum(raw))
        w = raw / s if s > 1e-9 else np.full(n, 1.0 / float(n))
        return {inst.instrument_id: float(w[i]) for i, inst in enumerate(instruments)}

    policy = rules.risk_policies[client.risk_class]
    buf = rules.internal_buffer
    eff_issuer = policy.max_single_issuer_pct
    if client.max_single_issuer_pct is not None:
        eff_issuer = min(eff_issuer, client.max_single_issuer_pct)
    eff_issuer_safe = eff_issuer * buf * 0.92

    eligible = np.zeros(n, dtype=bool)
    upper = np.zeros(n, dtype=np.float64)
    max_horizon_days = client.horizon_years * 365.0 + float(rules.horizon_tolerance_days)

    for i, inst in enumerate(instruments):
        if inst.asset_class not in policy.allowed_asset_classes:
            continue
        if inst.is_leveraged and client.risk_class.value != "AGGRESSIVE":
            continue
        if inst.instrument_id in market.restricted_instruments:
            continue
        if inst.issuer_id in client.restricted_issuers:
            continue
        if inst.sector in client.esg_exclusions or (
            "NON_ESG" in client.esg_exclusions and not inst.esg_flag
        ):
            continue
        live_rating = market.credit_ratings.get(inst.instrument_id, inst.credit_rating)
        if live_rating == CreditRating.D or (
            rating_rank(live_rating) < rating_rank(policy.min_credit_rating)
        ):
            continue
        if inst.maturity_days > 0 and float(inst.maturity_days) > max_horizon_days:
            continue
        if client.liquidity_need_pct >= 0.99 and inst.settlement == SettlementType.T2:
            continue

        eligible[i] = True
        if inst.asset_class in (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH):
            upper[i] = 1.0
        else:
            upper[i] = eff_issuer_safe

    elig_idxs = np.where(eligible)[0]
    m = len(elig_idxs)
    if m == 0:
        return {inst.instrument_id: 0.0 for inst in instruments}

    # Build feasible starting weights in full N-space, then project to M-subspace
    w0_full = np.zeros(n, dtype=np.float64)
    for ac, target_ac_w in client.benchmark_mix.items():
        idxs = [i for i in elig_idxs if instruments[i].asset_class == ac]
        if not idxs:
            continue
        per_inst = target_ac_w / float(len(idxs))
        for i in idxs:
            w0_full[i] = min(upper[i], per_inst)

    rem = max(0.0, 1.0 - float(np.sum(w0_full)))
    if rem > 1e-6:
        safe_idxs = [
            int(i)
            for i in elig_idxs
            if instruments[i].asset_class in (AssetClass.LIQUID_FUND_CASH, AssetClass.GOVT_BOND)
        ]
        if safe_idxs:
            add = rem / float(len(safe_idxs))
            for i in safe_idxs:
                w0_full[i] = min(upper[i], w0_full[i] + add)
    s0 = float(np.sum(w0_full))
    if s0 <= 1e-6:
        return {inst.instrument_id: 0.0 for inst in instruments}
    w0_full /= s0

    x0 = w0_full[elig_idxs]
    cov_sub = cov_annual[np.ix_(elig_idxs, elig_idxs)]
    mu_sub = mu_annual[elig_idxs]
    upper_sub = upper[elig_idxs]

    global_to_sub = {int(g): s_idx for s_idx, g in enumerate(elig_idxs)}

    ones = np.ones(m, dtype=np.float64)
    constraints: list[dict[str, object]] = [
        {
            "type": "eq",
            "fun": lambda x: float(np.sum(x) - 1.0),
            "jac": lambda x: ones,
        }
    ]

    # Volatility ceiling constraint with exact analytical Jacobian
    vol_limit = policy.max_ex_ante_vol * buf * 0.92
    vol_limit_sq = vol_limit**2
    constraints.append(
        {
            "type": "ineq",
            "fun": lambda x: float(vol_limit_sq - float(x @ cov_sub @ x)),
            "jac": lambda x: -2.0 * (cov_sub @ x),
        }
    )

    # Liquidity floor linear constraint
    req_liq = min(1.0, client.liquidity_need_pct / buf) if client.liquidity_need_pct < 1.0 else 1.0
    t1_sub = [
        global_to_sub[int(i)]
        for i in elig_idxs
        if instruments[i].settlement in (SettlementType.T0, SettlementType.T1)
    ]
    if t1_sub and req_liq > 0.0:
        liq_vec = np.zeros(m, dtype=np.float64)
        liq_vec[t1_sub] = 1.0
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, v=liq_vec, fl=req_liq: float(np.dot(v, x) - fl),
                "jac": lambda x, v=liq_vec: v,
            }
        )

    # Corporate multi-issue issuer constraints
    exempt_ac = (AssetClass.GOVT_BOND, AssetClass.LIQUID_FUND_CASH)
    iss_groups: dict[str, list[int]] = {}
    ac_groups: dict[AssetClass, list[int]] = {}
    for g_idx in elig_idxs:
        inst = instruments[int(g_idx)]
        s_idx = global_to_sub[int(g_idx)]
        ac_groups.setdefault(inst.asset_class, []).append(s_idx)
        if inst.asset_class not in exempt_ac:
            iss_groups.setdefault(inst.issuer_id, []).append(s_idx)

    for idxs in iss_groups.values():
        if len(idxs) > 1:
            g_vec = np.zeros(m, dtype=np.float64)
            g_vec[idxs] = -1.0
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda x, v=g_vec, cap=eff_issuer_safe: float(cap + np.dot(v, x)),
                    "jac": lambda x, v=g_vec: v,
                }
            )

    for ac, idxs in ac_groups.items():
        band = policy.asset_class_bands.get(ac)
        if band is None:
            continue
        _, max_ac = band
        eff_max = 1.0 if ac == AssetClass.LIQUID_FUND_CASH else max_ac * buf * 0.95
        g_vec = np.zeros(m, dtype=np.float64)
        g_vec[idxs] = -1.0
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, v=g_vec, hi=eff_max: float(hi + np.dot(v, x)),
                "jac": lambda x, v=g_vec: v,
            }
        )

    target_rc = 1.0 / float(m)

    def obj_and_grad(x: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        v = cov_sub @ x
        port_var = float(np.dot(x, v))
        exp_ret = float(np.dot(mu_sub, x))
        mv_val = 2.5 * port_var - exp_ret
        mv_grad = 5.0 * v - mu_sub

        if port_var > 1e-10 and risk_parity_blend > 0.0:
            rc = (x * v) / port_var
            err = rc - target_rc
            rp_val = float(np.sum(err**2)) * 20.0
            e = (2.0 * 20.0) * err
            rp_grad = (e * v + cov_sub @ (e * x)) / port_var - (
                2.0 * float(np.dot(e, rc)) / port_var
            ) * v
        else:
            rp_val = 0.0
            rp_grad = np.zeros(m, dtype=np.float64)

        val = (1.0 - risk_parity_blend) * mv_val + risk_parity_blend * rp_val
        grad = (1.0 - risk_parity_blend) * mv_grad + risk_parity_blend * rp_grad
        return val, grad

    bounds = [(0.0, float(upper_sub[j])) for j in range(m)]
    res = minimize(
        obj_and_grad,
        x0,
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": max_iter, "ftol": 1e-6, "disp": False},
    )

    x_opt = res.x if res.success and np.all(np.isfinite(res.x)) else x0
    x_opt = np.clip(x_opt, 0.0, upper_sub)
    total_x = float(np.sum(x_opt))
    if total_x <= 1e-6 or not np.isfinite(total_x):
        return {inst.instrument_id: 0.0 for inst in instruments}
    x_opt = x_opt / total_x

    w_full = np.zeros(n, dtype=np.float64)
    w_full[elig_idxs] = x_opt

    opt_vol = float(np.sqrt(max(0.0, float(w_full @ cov_annual @ w_full))))
    if opt_vol > vol_limit and opt_vol > 1e-9:
        scale = (vol_limit * 0.95) / opt_vol
        cash_idxs = [
            int(i)
            for i in elig_idxs
            if instruments[i].asset_class == AssetClass.LIQUID_FUND_CASH
        ]
        w_full *= scale
        if cash_idxs:
            w_full[cash_idxs[0]] += 1.0 - float(np.sum(w_full))

    return {inst.instrument_id: float(w_full[i]) for i, inst in enumerate(instruments)}
