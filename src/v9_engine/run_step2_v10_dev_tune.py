"""Step 2 (V10): Wide Fair Dev Tuning (Pre-Locked Selection Rule) & Mixed-Effects Power Analysis for H1a, H1b, H2.

Strictly uses Dev businesses & Dev seeds (101..105). NEVER touches any Holdout or future cohort!
Pre-Locked Hyperparameter Selection Criterion (identical across ALL tunable families):
  Across all N = 94 Dev Type A businesses x 5 Dev seeds (101..105; 470 trajectories/candidate) at kappa_0 = 0.50:
    1. Let d_min be the minimum business default rate (%) attained within the policy family's grid.
    2. Admissible set = candidates with bus_default_pct <= d_min + 1.5 percentage points (~1 shop out of 94).
    3. Select the admissible candidate maximizing mean_dnw_pct_F (tie-break: lower bus_default_pct, higher med_dnw_pct_F).

Also runs Dev Mixed-Effects Power Analysis under the Step-1 deterministic solver (node_limit=500, mip_rel_gap=1e-3,
threads=1, solver_seed=42, ZERO time_limit) for ALL THREE pre-registered confirmatory hypotheses:
  - H1a: Liquidity_MILP vs CashBlind_MILP (Baseline AP, kappa_0 = 0.50, target +5.0 pp)
  - H1b: Liquidity_MILP vs CashBlind_MILP (All_COD_0d, kappa_0 = 0.25, target +5.0 pp)
  - H2 : Liquidity_MILP vs MILP_Det_FEFO_Safety (Baseline AP, kappa_0 = 0.50, target +3.0 pp)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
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
from .data_loader import get_business_instance, get_type_a_business_ids
from .ledger_70d import run_closed_loop_simulation
from .milp_solver import make_milp_policy
from .run_step4bc_dev_val import stratified_type_a_sample

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"

SELECTION_RULE = {
    "description": "Maximize mean_dnw_pct_F among candidates within +1.5 pp of family min bus_default_pct (tie-break: lower bus_default_pct, higher med_dnw_pct_F).",
    "default_tolerance_pp": 1.5,
    "eval_set": "Dev (94 Type A businesses x 5 Dev seeds 101..105 = 470 trajectories) at kappa_0 = 0.50",
}


def select_best_by_locked_rule(results: list[dict], tol_pp: float = 1.5) -> dict:
    d_min = min(r["bus_default_pct"] for r in results)
    admissible = [r for r in results if r["bus_default_pct"] <= d_min + tol_pp + 1e-9]
    return max(admissible, key=lambda r: (r["mean_dnw_pct_F"], -r["bus_default_pct"], r["med_dnw_pct_F"]))


def _worker_eval_one(task: tuple) -> dict:
    bid, seed, kappa, pol_name, pol_cfg, fact_ov = task
    data = get_business_instance(bid, split="dev", seed=seed, allow_holdout=False, factorial_override=fact_ov)
    c_open = float(kappa) * float(data["monthly_fixed_total"])
    kind = pol_cfg["kind"]
    if kind == "bs":
        pfn = make_basestock_seasonal_policy(**pol_cfg["kwargs"])
    elif kind == "pc":
        bs_fn = make_basestock_seasonal_policy(**pol_cfg["bs_kwargs"])
        pfn = make_fair_proportional_cut_policy(bs_fn, **pol_cfg["kwargs"])
    elif kind == "nv":
        pfn = make_cashcapped_newsvendor_policy(**pol_cfg["kwargs"])
    elif kind == "milp":
        pfn = make_milp_policy(**pol_cfg["kwargs"])
    else:
        raise ValueError(f"Unknown policy kind {kind}")

    s, _ = run_closed_loop_simulation(data, pfn, pol_name, c_open, T_days=70)
    s["seed"] = seed
    s["kappa_0"] = kappa
    s["regime"] = pol_cfg.get("regime", "baseline_k050")
    return s


def _summarize_dev_grid_df(df: pd.DataFrame, type_a_ids: list[str]) -> list[dict]:
    out = []
    for pol, g in df.groupby("policy"):
        by_b_def = g.groupby("business_id")["survived"].apply(lambda x: int(not x.all()))
        by_b_dnw = g.groupby("business_id")["delta_nw_pct_fmonth"].mean()
        out.append({
            "name": pol,
            "bus_default_pct": round(100.0 * float(by_b_def.mean()), 2),
            "n_def_shops": int(by_b_def.sum()),
            "mean_dnw_pct_F": round(float(by_b_dnw.mean()), 2),
            "med_dnw_pct_F": round(float(by_b_dnw.median()), 2),
            "mean_fill_pct": round(float(g["fill_rate_pct"].mean()), 2),
            "mean_waste_M": round(float(g["waste_vnd"].mean()) / 1e6, 3),
            "max_mip_gap_pct": round(float(g["max_mip_gap_pct"].max()), 4),
            "non_opt_calls": int(g["n_milp_non_optimal"].sum()),
        })
    return out


def mixed_effects_power_table(df_reg: pd.DataFrame, col_a: str, col_b: str, delta_target: float, S_seeds: int = 5) -> dict:
    piv = df_reg.pivot(index=["business_id", "seed"], columns="policy", values="delta_nw_pct_fmonth").dropna()
    diff = (piv[col_a] - piv[col_b]).reset_index(name="d")
    bus_means = diff.groupby("business_id")["d"].mean()
    bus_vars = diff.groupby("business_id")["d"].var(ddof=1).dropna()

    s2_w = float(bus_vars.mean()) if len(bus_vars) > 0 else 0.0
    S_obs = int(diff.groupby("business_id")["d"].count().median())
    var_m = float(bus_means.var(ddof=1)) if len(bus_means) > 1 else 0.0
    s2_b = max(0.0, var_m - s2_w / max(1, S_obs))
    icc = s2_b / max(1e-9, s2_b + s2_w)
    var_bus_S = s2_b + s2_w / S_seeds

    # Report power at BOTH nominal one-sided alpha=0.025 and worst-case Holm alpha/3 = 0.008333
    out_n = {}
    for N_cand in (73, 94, 120, 150):
        se = math.sqrt(max(1e-9, var_bus_S) / N_cand)
        p_nom = float(1.0 - norm.cdf(float(norm.ppf(1.0 - 0.025)) - delta_target / se))
        p_holm3 = float(1.0 - norm.cdf(float(norm.ppf(1.0 - 0.025 / 3.0)) - delta_target / se))
        out_n[f"N={N_cand}"] = {"se": round(se, 3), "power_alpha025": round(p_nom, 4), "power_holm3_alpha0083": round(p_holm3, 4)}

    z_h3 = float(norm.ppf(1.0 - 0.025 / 3.0))
    z_80 = float(norm.ppf(0.80))
    n_req_holm3 = int(math.ceil(((z_h3 + z_80) ** 2) * var_bus_S / (delta_target ** 2)))

    # Also record observed survival disagreement counts
    def_piv = df_reg[df_reg["policy"].isin([col_a, col_b])].groupby(["business_id", "policy"])["survived"].apply(lambda s: int(not s.all())).unstack().dropna()
    return {
        "comparison": f"{col_a} vs {col_b}",
        "n_dev_businesses": int(len(bus_means)),
        "delta_target_pct_F": delta_target,
        "obs_dev_mean_diff_pct_F": round(float(bus_means.mean()), 3),
        "obs_dev_median_diff_pct_F": round(float(bus_means.median()), 3),
        "obs_dev_def_A_pct": round(100.0 * float(def_piv[col_a].mean()), 2),
        "obs_dev_def_B_pct": round(100.0 * float(def_piv[col_b].mean()), 2),
        "sigma_between": round(math.sqrt(s2_b), 3),
        "sigma_within": round(math.sqrt(s2_w), 3),
        "icc": round(icc, 4),
        "N_req_80pct_power_holm3": n_req_holm3,
        "power_by_N_at_S5": out_n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--power-n", type=int, default=16, help="Stratified Dev Type A businesses for MILP power analysis")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    type_a_ids = get_type_a_business_ids("group_primary_110")
    dev_seeds = [101, 102, 103, 104, 105]

    print("=== [STEP 2A] Wide Fair Dev Tuning (94 Type A x 5 Dev seeds = 470 traj/candidate, kappa_0 = 0.50) ===", flush=True)
    print("  Locked Selection Rule:", SELECTION_RULE["description"], flush=True)

    # 1. BaseStock_Seasonal_Safety (wide grid: z up to 3.00, days up to 3.5)
    bs_grid = (
        [{"lookback_days": 56, "buffer_mode": "z", "buffer_val": z, "mov_rule": "always_topup"}
         for z in (0.84, 1.28, 1.64, 1.96, 2.33, 2.58, 3.00)]
        + [{"lookback_days": 56, "buffer_mode": "days", "buffer_val": d_v, "mov_rule": "always_topup"}
           for d_v in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)]
    )
    bs_map = {f"BS_{c['buffer_mode']}_{c['buffer_val']}": c for c in bs_grid}
    bs_tasks = [(b, sd, 0.50, nm, {"kind": "bs", "kwargs": cfg}, None) for nm, cfg in bs_map.items() for b in type_a_ids for sd in dev_seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        bs_rows = list(ex.map(_worker_eval_one, bs_tasks, chunksize=40))
    bs_sum = _summarize_dev_grid_df(pd.DataFrame(bs_rows), type_a_ids)
    for r in bs_sum:
        r["cfg"] = bs_map[r["name"]]
    best_bs = select_best_by_locked_rule(bs_sum)
    print(f"\n--- BaseStock_Seasonal_Safety ({len(bs_grid)} candidates, {time.perf_counter()-t0:.1f}s) ---")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in bs_sum]).to_string(index=False))
    print("  SELECTED BaseStock:", best_bs["name"], best_bs["cfg"], flush=True)

    # 2. Newsvendor_Uncapped (use_cash_cap=False, wide fractile grid up to 1.05, clip 0.99)
    nvu_grid = [{"lookback_days": 56, "fractile_scale": fs, "use_cash_cap": False, "lookahead_days": 7}
                for fs in (0.80, 0.85, 0.90, 0.95, 1.00, 1.05)]
    nvu_map = {f"NVU_f{c['fractile_scale']}": c for c in nvu_grid}
    nvu_tasks = [(b, sd, 0.50, nm, {"kind": "nv", "kwargs": cfg}, None) for nm, cfg in nvu_map.items() for b in type_a_ids for sd in dev_seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        nvu_rows = list(ex.map(_worker_eval_one, nvu_tasks, chunksize=40))
    nvu_sum = _summarize_dev_grid_df(pd.DataFrame(nvu_rows), type_a_ids)
    for r in nvu_sum:
        r["cfg"] = nvu_map[r["name"]]
    best_nvu = select_best_by_locked_rule(nvu_sum)
    print(f"\n--- Newsvendor_Uncapped ({len(nvu_grid)} candidates) ---")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in nvu_sum]).to_string(index=False))
    print("  SELECTED Newsvendor_Uncapped:", best_nvu["name"], best_nvu["cfg"], flush=True)

    # 3. CashCappedNV_True (use_cash_cap=True, truly cash-capped!)
    nvc_grid = [{"lookback_days": 56, "fractile_scale": fs, "use_cash_cap": True, "lookahead_days": la}
                for fs in (0.85, 0.90, 0.95, 1.00) for la in (7, 14)]
    nvc_map = {f"NVC_f{c['fractile_scale']}_la{c['lookahead_days']}": c for c in nvc_grid}
    nvc_tasks = [(b, sd, 0.50, nm, {"kind": "nv", "kwargs": cfg}, None) for nm, cfg in nvc_map.items() for b in type_a_ids for sd in dev_seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        nvc_rows = list(ex.map(_worker_eval_one, nvc_tasks, chunksize=40))
    nvc_sum = _summarize_dev_grid_df(pd.DataFrame(nvc_rows), type_a_ids)
    for r in nvc_sum:
        r["cfg"] = nvc_map[r["name"]]
    best_nvc = select_best_by_locked_rule(nvc_sum)
    print(f"\n--- CashCappedNV_True ({len(nvc_grid)} candidates) ---")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in nvc_sum]).to_string(index=False))
    print("  SELECTED CashCappedNV_True:", best_nvc["name"], best_nvc["cfg"], flush=True)

    # 4. FairPropCut_Tuned (on top of the newly tuned strong BaseStock!)
    pc_grid = [{"lookahead_days": la, "margin_conservatism": mc, "protect_cod_min_days": pr}
               for la in (3, 7, 14) for mc in (0.80, 0.90, 1.00) for pr in (0.0, 1.5)]
    pc_map = {f"PC_la{c['lookahead_days']}_m{c['margin_conservatism']}_p{c['protect_cod_min_days']}": c for c in pc_grid}
    pc_tasks = [(b, sd, 0.50, nm, {"kind": "pc", "bs_kwargs": best_bs["cfg"], "kwargs": cfg}, None)
                for nm, cfg in pc_map.items() for b in type_a_ids for sd in dev_seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        pc_rows = list(ex.map(_worker_eval_one, pc_tasks, chunksize=40))
    pc_sum = _summarize_dev_grid_df(pd.DataFrame(pc_rows), type_a_ids)
    for r in pc_sum:
        r["cfg"] = pc_map[r["name"]]
    best_pc = select_best_by_locked_rule(pc_sum)
    print(f"\n--- FairPropCut_Tuned ({len(pc_grid)} candidates) ---")
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in pc_sum]).to_string(index=False))
    print("  SELECTED FairPropCut_Tuned:", best_pc["name"], best_pc["cfg"], flush=True)

    # 5. MILP_Det_FEFO_Safety (Deterministic MILP WITH safety stock for H2; Omega=1, exact FEFO, cash-aware, identical deterministic solver!)
    print("\n--- Tuning MILP_Det_FEFO_Safety (94 Type A x 5 Dev seeds = 470 traj/z, det_safety_z in [0.0..3.0]) ---", flush=True)
    t_ds = time.perf_counter()
    ds_z_grid = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
    ds_map = {
        f"DetFEFO_z{z:.1f}": {
            "H": 21, "Omega": 1, "mode": "OL", "cash_aware": True, "use_fefo_age": True, "use_stochastic": False,
            "rho_buffer": 0.0, "lam_shortfall": 3.0, "det_safety_z": z,
            "mip_rel_gap": 1e-3, "node_limit": 500, "threads": 1, "solver_seed": 42,
        }
        for z in ds_z_grid
    }
    ds_tasks = [(b, sd, 0.50, nm, {"kind": "milp", "kwargs": cfg}, None) for nm, cfg in ds_map.items() for b in type_a_ids for sd in dev_seeds]
    ds_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_eval_one, tk) for tk in ds_tasks]
        done = 0
        for fut in as_completed(futs):
            ds_rows.append(fut.result())
            done += 1
            if done % 470 == 0 or done == len(ds_tasks):
                print(f"  [DetFEFO_Safety] {done}/{len(ds_tasks)} done ({time.perf_counter()-t_ds:.1f}s)", flush=True)
    ds_sum = _summarize_dev_grid_df(pd.DataFrame(ds_rows), type_a_ids)
    for r in ds_sum:
        r["cfg"] = ds_map[r["name"]]
    best_ds = select_best_by_locked_rule(ds_sum)
    print(pd.DataFrame([{k: v for k, v in r.items() if k != "cfg"} for r in ds_sum]).to_string(index=False))
    print("  SELECTED MILP_Det_FEFO_Safety:", best_ds["name"], f"det_safety_z={best_ds['cfg']['det_safety_z']}", flush=True)

    # === STEP 2B: Dev Mixed-Effects Power Analysis for H1a, H1b (All_COD k=0.25), and H2 (vs Det_FEFO_Safety) ===
    dev_bids = stratified_type_a_sample(args.power_n, rng_seed=42)
    pwr_seeds = [101, 102, 103]
    print(f"\n=== [STEP 2B] Dev Mixed-Effects Power Analysis ({len(dev_bids)} stratified Type A x {len(pwr_seeds)} Dev seeds) ===", flush=True)
    kw_liq = {"H": 21, "Omega": 18, "mode": "OL", "cash_aware": True, "use_fefo_age": True, "use_stochastic": True,
              "rho_buffer": 0.0, "lam_shortfall": 3.0, "det_safety_z": 0.0, "mip_rel_gap": 1e-3, "node_limit": 500, "threads": 1, "solver_seed": 42}
    kw_cb = {"H": 21, "Omega": 18, "mode": "OL", "cash_aware": False, "use_fefo_age": True, "use_stochastic": True,
             "rho_buffer": 0.0, "lam_shortfall": 3.0, "det_safety_z": 0.0, "mip_rel_gap": 1e-3, "node_limit": 500, "threads": 1, "solver_seed": 42}
    kw_ds = best_ds["cfg"]

    pwr_tasks = []
    # Regime 1: Baseline AP, kappa_0 = 0.50 (H1a & H2)
    for b in dev_bids:
        for sd in pwr_seeds:
            pwr_tasks.append((b, sd, 0.50, "Liquidity_MILP", {"kind": "milp", "kwargs": kw_liq, "regime": "H1a_H2_k050"}, None))
            pwr_tasks.append((b, sd, 0.50, "CashBlind_MILP", {"kind": "milp", "kwargs": kw_cb, "regime": "H1a_H2_k050"}, None))
            pwr_tasks.append((b, sd, 0.50, "MILP_Det_FEFO_Safety", {"kind": "milp", "kwargs": kw_ds, "regime": "H1a_H2_k050"}, None))
    # Regime 2: All_COD_0d, kappa_0 = 0.25 (H1b)
    all_cod_ov = {"pt_dry": 0, "pt_per": 0}
    for b in dev_bids:
        for sd in pwr_seeds:
            pwr_tasks.append((b, sd, 0.25, "Liquidity_MILP", {"kind": "milp", "kwargs": kw_liq, "regime": "H1b_AllCOD_k025"}, all_cod_ov))
            pwr_tasks.append((b, sd, 0.25, "CashBlind_MILP", {"kind": "milp", "kwargs": kw_cb, "regime": "H1b_AllCOD_k025"}, all_cod_ov))

    t_pw = time.perf_counter()
    pwr_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_eval_one, tk) for tk in pwr_tasks]
        done = 0
        for fut in as_completed(futs):
            pwr_rows.append(fut.result())
            done += 1
            if done % 20 == 0 or done == len(pwr_tasks):
                el = time.perf_counter() - t_pw
                eta = (el / done) * (len(pwr_tasks) - done)
                print(f"  [DevPower] {done}/{len(pwr_tasks)} done ({el:.1f}s, ETA {eta/60:.1f}m)", flush=True)

    df_pwr = pd.DataFrame(pwr_rows)
    df_pwr.to_csv(RES_DIR / "v10_dev_power_trajectories.csv", index=False)

    df_r1 = df_pwr[df_pwr["regime"] == "H1a_H2_k050"]
    df_r2 = df_pwr[df_pwr["regime"] == "H1b_AllCOD_k025"]
    pwr_h1a = mixed_effects_power_table(df_r1, "Liquidity_MILP", "CashBlind_MILP", delta_target=5.0, S_seeds=5)
    pwr_h1b = mixed_effects_power_table(df_r2, "Liquidity_MILP", "CashBlind_MILP", delta_target=5.0, S_seeds=5)
    pwr_h2 = mixed_effects_power_table(df_r1, "Liquidity_MILP", "MILP_Det_FEFO_Safety", delta_target=3.0, S_seeds=5)

    print("\n=== DEV POWER ANALYSIS SUMMARY (N_req at 80% power, Holm-3 alpha=0.00833, S=5 seeds) ===")
    for lbl, p in [("H1a (Baseline AP k=0.50, +5pp)", pwr_h1a), ("H1b (All_COD k=0.25, +5pp)", pwr_h1b), ("H2 (vs Det_FEFO_Safety k=0.50, +3pp)", pwr_h2)]:
        print(f"  {lbl}:", json.dumps(p))

    out_payload = {
        "selection_rule": SELECTION_RULE,
        "dev_tuning_grids": {
            "BaseStock_Seasonal_Safety": bs_sum,
            "Newsvendor_Uncapped": nvu_sum,
            "CashCappedNV_True": nvc_sum,
            "FairPropCut_Tuned": pc_sum,
            "MILP_Det_FEFO_Safety": ds_sum,
        },
        "locked_dev_configs": {
            "BaseStock_Seasonal_Safety": best_bs,
            "Newsvendor_Uncapped": best_nvu,
            "CashCappedNV_True": best_nvc,
            "FairPropCut_Tuned": best_pc,
            "MILP_Det_FEFO_Safety": best_ds,
        },
        "power_analysis_dev": {"H1a": pwr_h1a, "H1b_AllCOD_k025": pwr_h1b, "H2_vs_DetSafety": pwr_h2},
        "solver_diagnostics_dev_power": {
            "total_milp_calls": int(df_pwr["n_milp_calls"].sum()),
            "total_non_optimal": int(df_pwr["n_milp_non_optimal"].sum()),
            "total_node_limit_hits": int(df_pwr["n_node_limit_hits"].sum()),
            "max_mip_gap_pct": round(float(df_pwr["max_mip_gap_pct"].max()), 6),
        },
    }
    with open(RES_DIR / "v10_dev_tuning_and_power.json", "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print("\n[STEP 2 COMPLETE] Saved results/v10_dev_tuning_and_power.json", flush=True)


if __name__ == "__main__":
    main()
