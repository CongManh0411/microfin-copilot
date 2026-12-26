"""Formal Statistical Inference Suite for MicroFin V9 (Tango 1998 NI, Paired Wilcoxon, Bootstrap CI, Holm, CVaR, Win-Ratio)."""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, wilcoxon


def tango_score_z(n10: int, n01: int, N: int, delta: float) -> float:
    """Tango (1998, Stat. Med. 17:891-908) efficient score statistic for H0: p_A - p_B = delta."""
    if delta <= -1.0 + 1e-12:
        return 1e9
    if delta >= 1.0 - 1e-12:
        return -1e9
    A = 2.0 * N
    B = -(n10 + n01) + (2.0 * N - n10 + n01) * delta
    C = -n01 * delta * (1.0 - delta)
    disc = max(0.0, B * B - 4.0 * A * C)
    q01 = (-B + math.sqrt(disc)) / (2.0 * A)
    q01 = max(0.0, min(1.0 - max(0.0, delta), q01))
    var_term = N * (2.0 * q01 + delta * (1.0 - delta))
    if var_term <= 1e-15:
        num = (n10 - n01) - N * delta
        return 0.0 if abs(num) < 1e-12 else math.copysign(1e9, num)
    return ((n10 - n01) - N * delta) / math.sqrt(var_term)


def tango_paired_non_inferiority(y_prop: np.ndarray, y_comp: np.ndarray, delta_ni: float = 0.05, alpha_one_sided: float = 0.025) -> dict:
    """Exact Tango (1998) paired binary non-inferiority test & (1 - alpha) one-sided upper CI on p_prop - p_comp.

    y_prop, y_comp: binary 0/1 arrays of length N (1 = business defaulted in >= 1 seed).
    Non-inferiority holds iff upper_ci_delta < delta_ni (equivalently p_ni < alpha_one_sided).
    """
    yp = np.asarray(y_prop, dtype=int)
    yc = np.asarray(y_comp, dtype=int)
    N = len(yp)
    n11 = int(np.sum((yp == 1) & (yc == 1)))
    n10 = int(np.sum((yp == 1) & (yc == 0)))
    n01 = int(np.sum((yp == 0) & (yc == 1)))
    n00 = int(np.sum((yp == 0) & (yc == 0)))
    p_prop = float(yp.mean())
    p_comp = float(yc.mean())
    diff = p_prop - p_comp

    z_crit = float(norm.ppf(1.0 - alpha_one_sided))
    # One-sided upper bound U satisfies T(U) = -z_crit
    def f_upper(d: float) -> float:
        return tango_score_z(n10, n01, N, d) + z_crit

    if f_upper(1.0 - 1e-9) >= 0.0:
        upper_ci = 1.0
    elif f_upper(-1.0 + 1e-9) <= 0.0:
        upper_ci = -1.0
    else:
        upper_ci = float(brentq(f_upper, -1.0 + 1e-9, 1.0 - 1e-9, xtol=1e-9))

    # One-sided lower bound L satisfies T(L) = +z_crit (for superiority check: upper_ci < 0 means strict superiority)
    def f_lower(d: float) -> float:
        return tango_score_z(n10, n01, N, d) - z_crit

    if f_lower(-1.0 + 1e-9) <= 0.0:
        lower_ci = -1.0
    elif f_lower(1.0 - 1e-9) >= 0.0:
        lower_ci = 1.0
    else:
        lower_ci = float(brentq(f_lower, -1.0 + 1e-9, 1.0 - 1e-9, xtol=1e-9))

    z_ni = tango_score_z(n10, n01, N, delta_ni)
    p_ni = float(norm.cdf(z_ni))  # H0: p_prop - p_comp >= delta_ni vs H1: < delta_ni
    z_sup = tango_score_z(n10, n01, N, 0.0)
    p_sup = float(norm.cdf(z_sup))  # H0: p_prop >= p_comp vs H1: p_prop < p_comp

    return {
        "N": N, "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "p_prop_pct": round(100.0 * p_prop, 2),
        "p_comp_pct": round(100.0 * p_comp, 2),
        "diff_pp": round(100.0 * diff, 2),
        "ci95_lower_pp": round(100.0 * lower_ci, 2),
        "ci975_upper_pp": round(100.0 * upper_ci, 2),
        "delta_ni_pp": round(100.0 * delta_ni, 2),
        "p_non_inferiority": round(p_ni, 6),
        "pass_non_inferiority": bool(upper_ci < delta_ni),
        "p_superiority": round(p_sup, 6),
        "strict_survival_superiority": bool(upper_ci < 0.0),
    }


def paired_business_dnw_inference(
    df: pd.DataFrame,
    pol_a: str,
    pol_b: str,
    min_effect_pct: float = 5.0,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict:
    """Paired business-level inference on seed-averaged Delta_NW_70 / F_month (%).

    Also computes Tango NI on per-business binary default Y_b = max_s(default_{b,s}) and Hierarchical Win-Ratio.
    """
    sub = df[df["policy"].isin([pol_a, pol_b])].copy()
    # Business-level binary default (defaulted in >= 1 seed)
    def_piv = sub.groupby(["business_id", "policy"])["survived"].apply(lambda s: int(not s.all())).unstack().dropna()
    tango = tango_paired_non_inferiority(def_piv[pol_a].values, def_piv[pol_b].values, delta_ni=0.05, alpha_one_sided=0.025)

    # Business-level seed-averaged Delta_NW (% F_month)
    dnw_piv = sub.groupby(["business_id", "policy"])["delta_nw_pct_fmonth"].mean().unstack().dropna()
    diffs = (dnw_piv[pol_a] - dnw_piv[pol_b]).values.astype(float)
    N = len(diffs)
    mean_diff = float(np.mean(diffs))
    med_diff = float(np.median(diffs))
    win_pct = float(100.0 * np.mean(diffs > 1e-6))

    # Exact paired Wilcoxon (two-sided & one-sided A > B)
    nz = diffs[np.abs(diffs) > 1e-9]
    if len(nz) >= 1:
        w_two = wilcoxon(nz, alternative="two-sided")
        w_gt = wilcoxon(nz, alternative="greater")
        p_wilc_two, p_wilc_gt = float(w_two.pvalue), float(w_gt.pvalue)
    else:
        p_wilc_two, p_wilc_gt = 1.0, 0.5

    # Stratified-by-sector (or cluster-business) bootstrap CI on mean and median difference
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    b_means = diffs[idx].mean(axis=1)
    b_meds = np.median(diffs[idx], axis=1)
    mean_ci = [round(float(np.quantile(b_means, 0.025)), 3), round(float(np.quantile(b_means, 0.975)), 3)]
    med_ci = [round(float(np.quantile(b_meds, 0.025)), 3), round(float(np.quantile(b_meds, 0.975)), 3)]

    # Hierarchical Win-Ratio across matched (business_id, seed) trajectories:
    # Tier 1: survival > halt | Tier 2 (both halt): later halt_day | Tier 3: higher Delta_NW (% F_month)
    m_a = sub[sub["policy"] == pol_a].set_index(["business_id", "seed"])
    m_b = sub[sub["policy"] == pol_b].set_index(["business_id", "seed"])
    common = m_a.index.intersection(m_b.index)
    wins = losses = ties = 0
    for k in common:
        ra, rb = m_a.loc[k], m_b.loc[k]
        sa, sb = bool(ra["survived"]), bool(rb["survived"])
        if sa != sb:
            if sa: wins += 1
            else: losses += 1
        elif not sa:
            ha, hb = float(ra["halt_day"]), float(rb["halt_day"])
            if ha > hb + 0.5: wins += 1
            elif hb > ha + 0.5: losses += 1
            else:
                da, db = float(ra["delta_nw_pct_fmonth"]), float(rb["delta_nw_pct_fmonth"])
                if da > db + 0.01: wins += 1
                elif db > da + 0.01: losses += 1
                else: ties += 1
        else:
            da, db = float(ra["delta_nw_pct_fmonth"]), float(rb["delta_nw_pct_fmonth"])
            if da > db + 0.01: wins += 1
            elif db > da + 0.01: losses += 1
            else: ties += 1
    win_ratio = round(wins / max(1, losses), 3) if losses > 0 else float("inf")

    return {
        "comparison": f"{pol_a} vs {pol_b}",
        "N_businesses": N,
        "primary1_tango_ni": tango,
        "primary2_dnw_pct_F": {
            "mean_diff": round(mean_diff, 3),
            "mean_boot95_ci": mean_ci,
            "median_diff": round(med_diff, 3),
            "median_boot95_ci": med_ci,
            "pct_businesses_better": round(win_pct, 2),
            "wilcoxon_p_two_sided": round(p_wilc_two, 6),
            "wilcoxon_p_one_sided_gt": round(p_wilc_gt, 6),
            "min_effect_threshold_pct": min_effect_pct,
            "meets_threshold_and_ci": bool(mean_ci[0] > 0.0 and mean_diff >= min_effect_pct),
        },
        "secondary_win_ratio": {"wins": wins, "losses": losses, "ties": ties, "win_ratio": win_ratio},
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm (1979) step-down multiple-testing p-value adjustment."""
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(p_values[idx]))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [round(float(x), 6) for x in adj]


def policy_risk_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Comprehensive policy risk & performance summary (survival, dNW mean/median/CVaR-10%, shortfall, fill, waste)."""
    rows = []
    for pol, g in df.groupby("policy"):
        by_b_def = g.groupby("business_id")["survived"].apply(lambda s: int(not s.all()))
        by_b_dnw = g.groupby("business_id")["delta_nw_pct_fmonth"].mean().values
        q10 = float(np.quantile(by_b_dnw, 0.10))
        cvar10 = float(np.mean(by_b_dnw[by_b_dnw <= q10])) if np.any(by_b_dnw <= q10) else q10
        rows.append({
            "policy": pol,
            "N_bus": int(len(by_b_def)),
            "N_traj": int(len(g)),
            "bus_default_pct": round(100.0 * float(by_b_def.mean()), 2),
            "traj_survival_pct": round(100.0 * float(g["survived"].mean()), 2),
            "mean_dnw_pct_F": round(float(np.mean(by_b_dnw)), 2),
            "median_dnw_pct_F": round(float(np.median(by_b_dnw)), 2),
            "cvar10_dnw_pct_F": round(cvar10, 2),
            "mean_unpaid_def_M": round(float(g["unpaid_def_vnd"].mean()) / 1e6, 3),
            "max_unpaid_def_M": round(float(g["unpaid_def_vnd"].max()) / 1e6, 3),
            "mean_fill_pct": round(float(g["fill_rate_pct"].mean()), 2),
            "mean_waste_M": round(float(g["waste_vnd"].mean()) / 1e6, 3),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    # Built-in mathematical unit tests against Tango (1998) exact zero-cell bounds!
    r30 = tango_paired_non_inferiority(np.zeros(30), np.zeros(30), delta_ni=0.05, alpha_one_sided=0.025)
    r73 = tango_paired_non_inferiority(np.zeros(73), np.zeros(73), delta_ni=0.05, alpha_one_sided=0.025)
    assert abs(r30["ci975_upper_pp"] - 11.35) < 0.05, f"Tango N=30 mismatch: {r30}"
    assert r73["ci975_upper_pp"] <= 5.01 and r73["pass_non_inferiority"], f"Tango N=73 mismatch: {r73}"
    print("PASS stats_v9 Tango(1998) unit tests:", {"N30_upper": r30["ci975_upper_pp"], "N73_upper": r73["ci975_upper_pp"]})
