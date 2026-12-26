"""Step 4B (Dev Mixed-Effects Power Analysis & Monotonicity) & Step 4C (Validation OL vs 2E Lock).

Strictly isolated from Locked Holdout (`allow_holdout=False` everywhere!).
Produces:
  - results/v9_step4bc_dev_val_report.json
  - results/v9_frozen_config.json (frozen hyperparameters + SHA-256 code integrity manifest for Step 5)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import norm

from .baselines import (
    make_basestock_seasonal_policy,
    make_cashcapped_newsvendor_policy,
    make_fair_proportional_cut_policy,
)
from .data_loader import get_business_instance, get_type_a_business_ids, load_v9_tables
from .ledger_70d import run_closed_loop_simulation
from .milp_solver import make_milp_policy

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
ENGINE_DIR = Path(__file__).resolve().parent


def stratified_type_a_sample(n_target: int, rng_seed: int = 42) -> list[str]:
    """Deterministic proportional stratified sample of Type A businesses across all 5 sectors."""
    tbl = load_v9_tables()["viability"]
    ta = tbl[tbl["group_primary_110"] == "Type_A"].copy()
    chosen: list[str] = []
    rng = np.random.default_rng(rng_seed)
    sectors = sorted(ta["business_type"].unique().tolist())
    # Allocate proportionally with minimum 2 per sector (grocery has 6 Type A)
    counts = {s: len(ta[ta["business_type"] == s]) for s in sectors}
    tot = sum(counts.values())
    alloc = {s: max(2, int(round(n_target * counts[s] / tot))) for s in sectors}
    for s in sectors:
        ids = sorted(ta[ta["business_type"] == s]["business_id"].tolist())
        k = min(len(ids), alloc[s])
        pick = sorted(rng.choice(ids, size=k, replace=False).tolist())
        chosen.extend(pick)
    return sorted(chosen)


def _worker_sim(task: tuple) -> dict:
    """ProcessPool worker executing ONE 70-day closed-loop trajectory."""
    bid, split, seed, kappa, pol_name, pol_cfg, credit_mult, bank_rate = task
    data = get_business_instance(bid, split=split, seed=seed, allow_holdout=False)
    f_m = float(data["monthly_fixed_total"])
    c_open = float(kappa) * f_m
    cred_lim = float(credit_mult) * f_m

    kind = pol_cfg["kind"]
    if kind == "milp":
        pfn = make_milp_policy(**pol_cfg["kwargs"])
    elif kind == "bs":
        pfn = make_basestock_seasonal_policy(**pol_cfg["kwargs"])
    elif kind == "pc":
        bs_fn = make_basestock_seasonal_policy(**pol_cfg["bs_kwargs"])
        pfn = make_fair_proportional_cut_policy(bs_fn, **pol_cfg["kwargs"])
    elif kind == "nv":
        pfn = make_cashcapped_newsvendor_policy(**pol_cfg["kwargs"])
    else:
        raise ValueError(f"Unknown policy kind {kind}")

    s, _ = run_closed_loop_simulation(
        data, pfn, pol_name, c_open, T_days=70, credit_limit_vnd=cred_lim, bank_annual_rate=bank_rate
    )
    s["split"] = split
    s["seed"] = seed
    s["kappa_0"] = kappa
    return s


def run_parallel_tasks(tasks: list[tuple], max_workers: int = 4, label: str = "Batch") -> pd.DataFrame:
    t0 = time.perf_counter()
    rows = []
    n_tot = len(tasks)
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_sim, tk) for tk in tasks]
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % max(1, min(20, n_tot // 4)) == 0 or done == n_tot:
                el = time.perf_counter() - t0
                print(f"  [{label}] {done}/{n_tot} trajectories done ({el:.1f}s, {el/done:.2f}s/traj wall)", flush=True)
    return pd.DataFrame(rows)


def mixed_effects_power(df_paired: pd.DataFrame, col_a: str, col_b: str, delta_target: float, N_businesses: int = 94, S_seeds: int = 5, alpha_one_sided: float = 0.025) -> dict:
    """Variance-component power analysis accounting for S seeds nested inside N businesses."""
    piv = df_paired.pivot(index=["business_id", "seed"], columns="policy", values="delta_nw_pct_fmonth").dropna()
    diff = (piv[col_a] - piv[col_b]).reset_index(name="d")
    bus_means = diff.groupby("business_id")["d"].mean()
    bus_vars = diff.groupby("business_id")["d"].var(ddof=1).dropna()

    s2_within = float(bus_vars.mean()) if len(bus_vars) > 0 else 0.0
    S_obs = int(diff.groupby("business_id")["d"].count().median())
    var_of_means = float(bus_means.var(ddof=1)) if len(bus_means) > 1 else 0.0
    s2_between = max(0.0, var_of_means - s2_within / max(1, S_obs))
    icc = s2_between / max(1e-9, s2_between + s2_within)

    # Standard error of the grand mean across N_businesses, each averaged over S_seeds:
    var_bus_mean_target = s2_between + s2_within / S_seeds
    se_grand = math.sqrt(max(1e-9, var_bus_mean_target) / N_businesses)
    z_crit = float(norm.ppf(1.0 - alpha_one_sided))
    power = float(1.0 - norm.cdf(z_crit - delta_target / se_grand))
    n_req_80 = int(math.ceil(((z_crit + float(norm.ppf(0.80))) ** 2) * var_bus_mean_target / (delta_target ** 2)))
    return {
        "comparison": f"{col_a} vs {col_b}",
        "delta_target_pct_F": delta_target,
        "obs_mean_diff_pct_F": round(float(bus_means.mean()), 3),
        "obs_median_diff_pct_F": round(float(bus_means.median()), 3),
        "sigma_between": round(math.sqrt(s2_between), 3),
        "sigma_within": round(math.sqrt(s2_within), 3),
        "icc": round(icc, 4),
        "se_at_N94_S5": round(se_grand, 3),
        "power_at_N94_S5_alpha025": round(power, 4),
        "N_required_80pct_power": n_req_80,
    }


def summarize_by_policy(df: pd.DataFrame) -> list[dict]:
    out = []
    for pol, g in df.groupby("policy"):
        by_b_def = g.groupby("business_id")["survived"].apply(lambda x: int(not x.all()))
        by_b_dnw = g.groupby("business_id")["delta_nw_pct_fmonth"].mean()
        out.append({
            "policy": pol,
            "n_businesses": int(len(by_b_def)),
            "n_trajectories": int(len(g)),
            "bus_default_rate_pct": round(100.0 * float(by_b_def.mean()), 2),
            "traj_survival_pct": round(100.0 * float(g["survived"].mean()), 2),
            "mean_dnw_pct_F": round(float(by_b_dnw.mean()), 2),
            "median_dnw_pct_F": round(float(by_b_dnw.median()), 2),
            "mean_fill_pct": round(float(g["fill_rate_pct"].mean()), 2),
            "mean_wall_s": round(float(g["wall_s"].mean()), 2),
        })
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dev-n", type=int, default=20, help="Stratified Type A businesses for Dev MILP power analysis")
    ap.add_argument("--val-n", type=int, default=25, help="Stratified Type A businesses for Validation OL vs 2E lock")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    with open(RES_DIR / "v9_dev_baseline_tuning.json", "r", encoding="utf-8") as f:
        tuned = json.load(f)

    bs_cfg = {"kind": "bs", "kwargs": tuned["BaseStock_Seasonal_Safety"]["cfg"]}
    pc_cfg = {"kind": "pc", "bs_kwargs": tuned["BaseStock_Seasonal_Safety"]["cfg"], "kwargs": tuned["Fair_Proportional_Cut"]["cfg"]}
    nv_cfg = {"kind": "nv", "kwargs": tuned["CashCapped_Newsvendor"]["cfg"]}
    milp_ol = {"kind": "milp", "kwargs": {"H": 21, "Omega": 18, "mode": "OL", "cash_aware": True, "use_fefo_age": True, "use_stochastic": True, "rho_buffer": 0.0, "time_limit_pass0": 3.0}}
    milp_2e = {"kind": "milp", "kwargs": {"H": 21, "Omega": 18, "mode": "2E", "cash_aware": True, "use_fefo_age": True, "use_stochastic": True, "rho_buffer": 0.0, "time_limit_pass0": 3.0}}
    milp_cb = {"kind": "milp", "kwargs": {"H": 21, "Omega": 18, "mode": "OL", "cash_aware": False, "use_fefo_age": True, "use_stochastic": True, "rho_buffer": 0.0, "time_limit_cashblind": 15.0}}
    milp_dn = {"kind": "milp", "kwargs": {"H": 21, "Omega": 1, "mode": "OL", "cash_aware": True, "use_fefo_age": False, "use_stochastic": False, "rho_buffer": 0.0, "time_limit_pass0": 3.0}}

    report: dict = {}

    # === PART 0: Exact Single-Step MILP r=0% Credit-Line Monotonicity Theorem Check (5 sectors, Dev seed 101, kappa_0 = 0.25) ===
    from .ledger_70d import build_initial_cohorts, compute_initial_accrued_wage_days
    from .milp_solver import solve_v9_milp_step
    print("=== [STEP 4B-0] Exact Single-Step MILP r=0% Credit-Line Monotonicity Check (5 sectors, kappa_0=0.25) ===", flush=True)
    mono_rows = []
    for bid in ["B001", "B025", "B049", "B073", "B097"]:
        d = get_business_instance(bid, split="dev", seed=101, allow_holdout=False)
        coh, _ = build_initial_cohorts(d)
        aw = compute_initial_accrued_wage_days(d, int(d["train_end_idx"]))
        ao = {0: {t for t in range(21) if t % int(d["dry_step"]) == 0}, 1: {t for t in range(21) if t % int(d["per_step"]) == 0}}
        f_m = float(d["monthly_fixed_total"])
        r0 = solve_v9_milp_step(d, int(d["train_end_idx"]), 0.25 * f_m, 0.0, 0.0, 0.0, coh, {}, {}, aw, ao, H=21, Omega=18, mode="OL", cash_aware=True)
        r1 = solve_v9_milp_step(d, int(d["train_end_idx"]), 0.25 * f_m, 0.0, 0.50 * f_m, 0.0, coh, {}, {}, aw, ao, H=21, Omega=18, mode="OL", cash_aware=True)
        ok = float(r1.get("obj_nw", -1e9)) + 0.05 >= float(r0.get("obj_nw", -1e9))
        mono_rows.append({"business_id": bid, "sector": d["business_type"], "L0_path": r0["path"], "L0_obj": round(float(r0.get("obj_nw", 0.0)), 3),
                          "L05_path": r1["path"], "L05_obj": round(float(r1.get("obj_nw", 0.0)), 3), "L0_ms": r0["ms"], "L05_ms": r1["ms"], "pass": bool(ok)})
        assert ok, f"MILP r=0% monotonicity violated on {bid}: {mono_rows[-1]}"
        print("  PASS", mono_rows[-1], flush=True)
    report["milp_r0_monotonicity"] = mono_rows

    # === PART 1: Dev Mixed-Effects Power Analysis (stratified Type A x 3 Dev seeds at kappa_0 = 0.50) ===
    dev_bids = stratified_type_a_sample(args.dev_n, rng_seed=42)
    dev_seeds = [101, 102, 103]
    print(f"\n=== [STEP 4B-1] Dev Power Analysis ({len(dev_bids)} stratified Type A x {len(dev_seeds)} Dev seeds = {len(dev_bids)*len(dev_seeds)} traj/policy, kappa_0=0.50) ===", flush=True)
    dev_pols = [
        ("Liquidity_MILP_OL", milp_ol),
        ("CashBlind_MILP", milp_cb),
        ("MILP_Det_NoFEFO", milp_dn),
        ("BaseStock_Tuned", bs_cfg),
        ("FairPropCut_Tuned", pc_cfg),
        ("CashCappedNV_Tuned", nv_cfg),
    ]
    dev_tasks = [(b, "dev", sd, 0.50, pn, pc, 0.0, 0.12) for b in dev_bids for sd in dev_seeds for pn, pc in dev_pols]
    df_dev = run_parallel_tasks(dev_tasks, max_workers=args.workers, label="DevPower")
    df_dev.to_csv(RES_DIR / "v9_dev_power_trajectories.csv", index=False)

    dev_summary = summarize_by_policy(df_dev)
    print("\n--- Dev Summary (Diagnostic Only; NOT Hypothesis Confirmation!) ---")
    print(pd.DataFrame(dev_summary).to_string(index=False), flush=True)

    pwr_h1 = mixed_effects_power(df_dev, "Liquidity_MILP_OL", "CashBlind_MILP", delta_target=5.0, N_businesses=94, S_seeds=5, alpha_one_sided=0.025)
    pwr_h2 = mixed_effects_power(df_dev, "Liquidity_MILP_OL", "MILP_Det_NoFEFO", delta_target=3.0, N_businesses=94, S_seeds=5, alpha_one_sided=0.025)
    print("\n--- Mixed-Effects Power Analysis (N=94 Type A, S=5 Holdout seeds, Holm alpha=0.025) ---")
    print("  H1:", pwr_h1)
    print("  H2:", pwr_h2, flush=True)
    report["dev_summary"] = dev_summary
    report["power_analysis"] = {"H1": pwr_h1, "H2": pwr_h2}

    # === PART 2: Validation Variant Selection (OL vs 2E on Val seeds 201..202, stratified Type A, kappa_0 = 0.50) ===
    val_bids = stratified_type_a_sample(args.val_n, rng_seed=99)
    val_seeds = [201, 202]
    print(f"\n=== [STEP 4C] Validation Mode Lock: OL vs 2E ({len(val_bids)} stratified Type A x {len(val_seeds)} Val seeds = {len(val_bids)*len(val_seeds)} traj/mode, kappa_0=0.50) ===", flush=True)
    val_tasks = [(b, "val", sd, 0.50, pn, pc, 0.0, 0.12)
                 for b in val_bids for sd in val_seeds for pn, pc in [("Liquidity_MILP_OL", milp_ol), ("Liquidity_MILP_2E", milp_2e)]]
    df_val = run_parallel_tasks(val_tasks, max_workers=args.workers, label="ValSelect")
    df_val.to_csv(RES_DIR / "v9_val_ol_vs_2e_trajectories.csv", index=False)

    val_summary = summarize_by_policy(df_val)
    print("\n--- Validation OL vs 2E Summary ---")
    print(pd.DataFrame(val_summary).to_string(index=False), flush=True)
    report["val_summary"] = val_summary

    s_ol = [r for r in val_summary if r["policy"] == "Liquidity_MILP_OL"][0]
    s_2e = [r for r in val_summary if r["policy"] == "Liquidity_MILP_2E"][0]
    # Pre-registered selection: lower bus_default_rate_pct (> 2pp margin), else higher mean_dnw_pct_F (> 1pp margin), else simpler OL
    if s_2e["bus_default_rate_pct"] + 2.0 < s_ol["bus_default_rate_pct"]:
        selected_mode = "2E"
        reason = "2E reduced Validation business default rate by > 2pp."
    elif s_ol["bus_default_rate_pct"] + 2.0 < s_2e["bus_default_rate_pct"]:
        selected_mode = "OL"
        reason = "OL reduced Validation business default rate by > 2pp."
    elif s_2e["mean_dnw_pct_F"] > s_ol["mean_dnw_pct_F"] + 1.0:
        selected_mode = "2E"
        reason = "Default rates tied within 2pp; 2E improved mean Delta_NW by > 1pp F_month."
    else:
        selected_mode = "OL"
        reason = "Default rates and mean Delta_NW within pre-registered equivalence tolerance; selected simpler/faster OL."

    report["selected_mode"] = {"mode": selected_mode, "reason": reason}
    with open(RES_DIR / "v9_step4bc_dev_val_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Freeze complete Step 5 configuration & SHA-256 code manifest!
    code_hashes = {p.name: sha256_file(p) for p in sorted(ENGINE_DIR.glob("*.py"))}
    frozen = {
        "status": "FROZEN_BEFORE_HOLDOUT",
        "selected_milp_mode": selected_mode,
        "selection_reason": reason,
        "milp_kwargs": {"H": 21, "Omega": 18, "mode": selected_mode, "time_limit_pass0": 3.0, "time_limit_cashblind": 15.0},
        "tuned_simple_baselines": {
            "BaseStock_Seasonal_Safety": tuned["BaseStock_Seasonal_Safety"]["cfg"],
            "Fair_Proportional_Cut": tuned["Fair_Proportional_Cut"]["cfg"],
            "CashCapped_Newsvendor": tuned["CashCapped_Newsvendor"]["cfg"],
        },
        "pre_registered_kappa_grid": [0.25, 0.50, 0.75, 1.00, 1.50],
        "primary_kappa_0": 0.50,
        "h3_rho_grid": [0.0, 0.25, 0.50, 1.00],
        "tango_ni_margin": 0.05,
        "tango_one_sided_alpha": 0.025,
        "code_sha256": code_hashes,
    }
    with open(RES_DIR / "v9_frozen_config.json", "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print(f"\n[STEP 4B/4C COMPLETE] Selected mode={selected_mode} ({reason}). Frozen config saved to results/v9_frozen_config.json")


if __name__ == "__main__":
    main()
