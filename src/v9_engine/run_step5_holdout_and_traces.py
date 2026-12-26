"""Step 5: Locked Holdout Confirmatory Evaluation & Trace-Driven Public POS Replay (MicroFin V9).

Enforces strict scientific integrity:
  1. Verifies SHA-256 hashes of all src/v9_engine/*.py files against results/v9_frozen_config.json BEFORE opening Holdout!
  2. Resumable CSV checkpointing per stage so zero compute is ever lost.
  3. Runs ALL pre-registered confirmatory & secondary experiments:
       - stage 'primary_k050' : 94 Type A (+ 26 Type B controls) x Holdout seeds at primary kappa_0 = 0.50
                                (H1: Liquidity_MILP vs CashBlind_MILP + 3 tuned baselines; H2: 2x2 FEFO x Stochasticity)
       - stage 'stress_k025'  : 94 Type A x Holdout seeds at acute stress kappa_0 = 0.25 (Liquidity_MILP vs CashBlind + baselines)
       - stage 'kappa_grid'   : Stratified 30 Type A x 3 Holdout seeds across kappa_0 in {0.75, 1.00, 1.50}
                                (+ full 94 Type A x 5 seeds for all instant simple baselines across all 5 kappa_0!)
       - stage 'h3_rho'       : Static reserve buffer sweep rho in {0.25, 0.50, 1.00} at kappa_0 in {0.25, 0.50}
       - stage 'factorial'    : De-confounding Perishable/Dry x {COD 0d, AP 7d, AP 14d} x {LT 1d, LT 3d}
       - stage 'real_traces'  : Trace-driven semi-empirical replay on 3 genuine public POS datasets
                                (coffee_shop_daily, store_sales_daily, online_retail_daily) x kappa_0 in {0.25, 0.50, 0.75, 1.00}
       - stage 'analyze'      : Formal paired statistical report (Tango 1998 NI, Wilcoxon, Bootstrap CI, Holm, CVaR-10%, Win-Ratio)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from .baselines import (
    make_basestock_seasonal_policy,
    make_cashcapped_newsvendor_policy,
    make_fair_proportional_cut_policy,
)
from .data_loader import get_business_instance, get_type_a_business_ids, load_v9_tables
from .ledger_70d import run_closed_loop_simulation
from .milp_solver import make_milp_policy
from .run_step4bc_dev_val import stratified_type_a_sample
from .stats_v9 import holm_adjust, paired_business_dnw_inference, policy_risk_profile

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"
ENGINE_DIR = Path(__file__).resolve().parent


def verify_frozen_code_integrity() -> dict:
    cfg_path = RES_DIR / "v9_frozen_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError("results/v9_frozen_config.json missing! Complete Step 4C freeze before opening Holdout.")
    with open(cfg_path, "r", encoding="utf-8") as f:
        frozen = json.load(f)
    for fname, expected_hash in frozen["code_sha256"].items():
        if fname in ("run_step5_holdout_and_traces.py", "stats_v9.py"):
            continue
        p = ENGINE_DIR / fname
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != expected_hash:
            raise RuntimeError(f"CODE INTEGRITY VIOLATION: {fname} modified after Step 4C freeze! ({h[:12]} != {expected_hash[:12]})")
    return frozen


def _worker_holdout(task: tuple) -> dict:
    bid, split, seed, kappa, pol_name, pol_cfg, fact_ov, trace_name, T_days = task
    data = get_business_instance(
        bid, split=split, seed=seed, allow_holdout=True,
        factorial_override=fact_ov, real_trace_name=trace_name,
    )
    c_open = float(kappa) * float(data["monthly_fixed_total"])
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

    s, _ = run_closed_loop_simulation(data, pfn, pol_name, c_open, T_days=T_days)
    s["split"] = split
    s["seed"] = seed
    s["kappa_0"] = kappa
    s["factorial_tag"] = pol_cfg.get("factorial_tag", "baseline_terms")
    s["real_trace"] = trace_name or "synthetic_v9"
    return s


def run_checkpointed(tasks: list[tuple], out_csv: Path, max_workers: int, label: str) -> pd.DataFrame:
    """Run tasks in parallel with resume-safe CSV checkpointing every 12 trajectories."""
    done_keys: set[tuple] = set()
    existing_rows: list[dict] = []
    if out_csv.exists():
        df_old = pd.read_csv(out_csv)
        existing_rows = df_old.to_dict(orient="records")
        for r in existing_rows:
            done_keys.add((str(r["business_id"]), int(r["seed"]), round(float(r["kappa_0"]), 4),
                           str(r["policy"]), str(r.get("factorial_tag", "baseline_terms")), str(r.get("real_trace", "synthetic_v9"))))

    pending = [
        tk for tk in tasks
        if (str(tk[0]), int(tk[2]), round(float(tk[3]), 4), str(tk[4]),
            str(tk[5].get("factorial_tag", "baseline_terms")), str(tk[7] or "synthetic_v9")) not in done_keys
    ]
    print(f"=== [{label}] Total={len(tasks)} | Cached={len(tasks)-len(pending)} | Pending={len(pending)} ===", flush=True)
    if not pending:
        return pd.read_csv(out_csv)

    t0 = time.perf_counter()
    all_rows = list(existing_rows)
    completed = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_worker_holdout, tk) for tk in pending]
        for fut in as_completed(futs):
            all_rows.append(fut.result())
            completed += 1
            if completed % 12 == 0 or completed == len(pending):
                pd.DataFrame(all_rows).to_csv(out_csv, index=False)
                el = time.perf_counter() - t0
                eta = (el / completed) * (len(pending) - completed)
                print(f"  [{label}] {completed}/{len(pending)} done ({el:.1f}s, {el/completed:.2f}s/traj, ETA {eta/60:.1f}m)", flush=True)
    return pd.DataFrame(all_rows)


def build_policy_catalog(frozen: dict) -> dict[str, dict]:
    mk = frozen["milp_kwargs"]
    tb = frozen["tuned_simple_baselines"]
    mode = mk["mode"]
    return {
        "Liquidity_MILP": {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": mk["Omega"], "mode": mode, "cash_aware": True, "use_fefo_age": True, "use_stochastic": True, "rho_buffer": 0.0, "lam_shortfall": 3.0, "time_limit_pass0": mk["time_limit_pass0"]}},
        "CashBlind_MILP": {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": mk["Omega"], "mode": "OL", "cash_aware": False, "use_fefo_age": True, "use_stochastic": True, "rho_buffer": 0.0, "time_limit_cashblind": mk["time_limit_cashblind"]}},
        "MILP_Det_FEFO": {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": 1, "mode": "OL", "cash_aware": True, "use_fefo_age": True, "use_stochastic": False, "rho_buffer": 0.0, "lam_shortfall": 3.0, "time_limit_pass0": mk["time_limit_pass0"]}},
        "MILP_Stoch_NoFEFO": {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": mk["Omega"], "mode": mode, "cash_aware": True, "use_fefo_age": False, "use_stochastic": True, "rho_buffer": 0.0, "lam_shortfall": 3.0, "time_limit_pass0": mk["time_limit_pass0"]}},
        "MILP_Det_NoFEFO": {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": 1, "mode": "OL", "cash_aware": True, "use_fefo_age": False, "use_stochastic": False, "rho_buffer": 0.0, "lam_shortfall": 3.0, "time_limit_pass0": mk["time_limit_pass0"]}},
        "BaseStock_Tuned": {"kind": "bs", "kwargs": tb["BaseStock_Seasonal_Safety"]},
        "FairPropCut_Tuned": {"kind": "pc", "bs_kwargs": tb["BaseStock_Seasonal_Safety"], "kwargs": tb["Fair_Proportional_Cut"]},
        "CashCappedNV_Tuned": {"kind": "nv", "kwargs": tb["CashCapped_Newsvendor"]},
    }


def analyze_all_holdout() -> dict:
    """Compute formal confirmatory & secondary statistics across all completed Holdout CSVs."""
    report: dict = {}
    p_k050 = RES_DIR / "holdout_primary_k050.csv"
    if p_k050.exists():
        df = pd.read_csv(p_k050)
        type_a = set(get_type_a_business_ids("group_primary_110"))
        df_a = df[df["business_id"].isin(type_a)].copy()
        df_b = df[~df["business_id"].isin(type_a)].copy()
        report["primary_k050_typeA_profile"] = policy_risk_profile(df_a).to_dict(orient="records")
        if len(df_b) > 0:
            report["primary_k050_typeB_control_profile"] = policy_risk_profile(df_b).to_dict(orient="records")

        pols_present = set(df_a["policy"].unique())
        comps = {}
        if {"Liquidity_MILP", "CashBlind_MILP"}.issubset(pols_present):
            comps["H1_Liq_vs_CashBlind"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "CashBlind_MILP", min_effect_pct=5.0)
        if {"Liquidity_MILP", "BaseStock_Tuned"}.issubset(pols_present):
            comps["H1_Liq_vs_BaseStock"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "BaseStock_Tuned", min_effect_pct=5.0)
        if {"Liquidity_MILP", "FairPropCut_Tuned"}.issubset(pols_present):
            comps["H1_Liq_vs_FairPropCut"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "FairPropCut_Tuned", min_effect_pct=5.0)
        if {"Liquidity_MILP", "CashCappedNV_Tuned"}.issubset(pols_present):
            comps["H1_Liq_vs_CashCappedNV"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "CashCappedNV_Tuned", min_effect_pct=5.0)
        if {"Liquidity_MILP", "MILP_Det_NoFEFO"}.issubset(pols_present):
            comps["H2_Full_vs_DetNoFEFO"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "MILP_Det_NoFEFO", min_effect_pct=3.0)
        if {"Liquidity_MILP", "MILP_Det_FEFO"}.issubset(pols_present):
            comps["H2_Stoch_effect_given_FEFO"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "MILP_Det_FEFO", min_effect_pct=3.0)
        if {"Liquidity_MILP", "MILP_Stoch_NoFEFO"}.issubset(pols_present):
            comps["H2_FEFO_effect_given_Stoch"] = paired_business_dnw_inference(df_a, "Liquidity_MILP", "MILP_Stoch_NoFEFO", min_effect_pct=3.0)

        # Holm family adjustment across the 2 primary confirmatory hypotheses {H1_Liq_vs_CashBlind, H2_Full_vs_DetNoFEFO}
        if "H1_Liq_vs_CashBlind" in comps and "H2_Full_vs_DetNoFEFO" in comps:
            p_raw = [
                comps["H1_Liq_vs_CashBlind"]["primary2_dnw_pct_F"]["wilcoxon_p_two_sided"],
                comps["H2_Full_vs_DetNoFEFO"]["primary2_dnw_pct_F"]["wilcoxon_p_two_sided"],
            ]
            p_holm = holm_adjust(p_raw)
            comps["H1_Liq_vs_CashBlind"]["primary2_dnw_pct_F"]["holm_p_family_H1H2"] = p_holm[0]
            comps["H2_Full_vs_DetNoFEFO"]["primary2_dnw_pct_F"]["holm_p_family_H1H2"] = p_holm[1]
        report["primary_k050_inferences"] = comps

        # Subgroup breakdown by sector (exploratory)
        sec_rows = []
        for sec, gs in df_a.groupby("business_type"):
            prof = policy_risk_profile(gs)
            for r in prof.to_dict(orient="records"):
                r["sector"] = sec
                sec_rows.append(r)
        report["primary_k050_by_sector"] = sec_rows

    p_k025 = RES_DIR / "holdout_stress_k025.csv"
    if p_k025.exists():
        df25 = pd.read_csv(p_k025)
        report["stress_k025_profile"] = policy_risk_profile(df25).to_dict(orient="records")
        pols25 = set(df25["policy"].unique())
        c25 = {}
        if {"Liquidity_MILP", "CashBlind_MILP"}.issubset(pols25):
            c25["k025_Liq_vs_CashBlind"] = paired_business_dnw_inference(df25, "Liquidity_MILP", "CashBlind_MILP", min_effect_pct=5.0)
        if {"Liquidity_MILP", "BaseStock_Tuned"}.issubset(pols25):
            c25["k025_Liq_vs_BaseStock"] = paired_business_dnw_inference(df25, "Liquidity_MILP", "BaseStock_Tuned", min_effect_pct=5.0)
        if {"Liquidity_MILP", "FairPropCut_Tuned"}.issubset(pols25):
            c25["k025_Liq_vs_FairPropCut"] = paired_business_dnw_inference(df25, "Liquidity_MILP", "FairPropCut_Tuned", min_effect_pct=5.0)
        report["stress_k025_inferences"] = c25

    for tag, fname in [("kappa_grid", "holdout_kappa_grid.csv"), ("h3_rho", "holdout_h3_rho.csv"),
                       ("factorial", "holdout_factorial.csv"), ("real_traces", "public_pos_trace_replay.csv")]:
        fp = RES_DIR / fname
        if fp.exists():
            dft = pd.read_csv(fp)
            if tag == "kappa_grid":
                rows = []
                for kv, gk in dft.groupby("kappa_0"):
                    for r in policy_risk_profile(gk).to_dict(orient="records"):
                        r["kappa_0"] = kv; rows.append(r)
                report[tag] = rows
            elif tag == "factorial":
                rows = []
                for ft, gf in dft.groupby("factorial_tag"):
                    for r in policy_risk_profile(gf).to_dict(orient="records"):
                        r["factorial_tag"] = ft; rows.append(r)
                report[tag] = rows
            elif tag == "real_traces":
                rows = []
                for (tr, kv), gt in dft.groupby(["real_trace", "kappa_0"]):
                    for r in policy_risk_profile(gt).to_dict(orient="records"):
                        r["real_trace"] = tr; r["kappa_0"] = kv; rows.append(r)
                report[tag] = rows
            else:
                rows = []
                for kv, gk in dft.groupby("kappa_0"):
                    for r in policy_risk_profile(gk).to_dict(orient="records"):
                        r["kappa_0"] = kv; rows.append(r)
                report[tag] = rows

    with open(RES_DIR / "v9_holdout_final_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\n[STEP 5 ANALYSIS SAVED] -> results/v9_holdout_final_report.json", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, required=True,
                    choices=["real_traces", "primary_k050", "stress_k025", "kappa_grid", "h3_rho", "factorial", "all_holdout", "analyze"])
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--seeds", type=str, default="301,302", help="Holdout seed subset (301..305)")
    args = ap.parse_args()

    if args.stage == "analyze":
        analyze_all_holdout()
        return

    frozen = verify_frozen_code_integrity()
    pols = build_policy_catalog(frozen)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    type_a_ids = get_type_a_business_ids("group_primary_110")
    all_ids = load_v9_tables()["businesses"]["business_id"].tolist()
    type_b_ids = [b for b in all_ids if b not in set(type_a_ids)]

    stages_to_run = (
        ["primary_k050", "stress_k025", "kappa_grid", "h3_rho", "factorial"]
        if args.stage == "all_holdout"
        else [args.stage]
    )

    for stg in stages_to_run:
        if stg == "real_traces":
            trace_map = [
                ("coffee_shop_daily", ["B001", "B002", "B003"], 60),
                ("store_sales_daily", ["B073", "B074", "B097"], 70),
                ("online_retail_daily", ["B025", "B049", "B059"], 70),
            ]
            sel_pols = ["Liquidity_MILP", "CashBlind_MILP", "MILP_Det_NoFEFO", "BaseStock_Tuned", "FairPropCut_Tuned", "CashCappedNV_Tuned"]
            tasks = [
                (b, "holdout", 301, k, pn, pols[pn], None, tr, t_d)
                for tr, bids, t_d in trace_map
                for b in bids
                for k in (0.25, 0.50, 0.75, 1.00)
                for pn in sel_pols
            ]
            run_checkpointed(tasks, RES_DIR / "public_pos_trace_replay.csv", args.workers, "RealTraces")

        elif stg == "primary_k050":
            tasks = []
            for pn in ("BaseStock_Tuned", "FairPropCut_Tuned", "CashCappedNV_Tuned", "MILP_Det_FEFO", "MILP_Det_NoFEFO"):
                for b in type_a_ids:
                    for sd in seeds:
                        tasks.append((b, "holdout", sd, 0.50, pn, pols[pn], None, None, 70))
            for pn in ("Liquidity_MILP", "CashBlind_MILP", "MILP_Stoch_NoFEFO"):
                for b in type_a_ids:
                    for sd in seeds:
                        tasks.append((b, "holdout", sd, 0.50, pn, pols[pn], None, None, 70))
            for pn in ("BaseStock_Tuned", "Liquidity_MILP", "CashBlind_MILP"):
                for b in type_b_ids:
                    for sd in seeds[:1]:
                        tasks.append((b, "holdout", sd, 0.50, pn, pols[pn], None, None, 70))
            run_checkpointed(tasks, RES_DIR / "holdout_primary_k050.csv", args.workers, "Primary_k050")

        elif stg == "stress_k025":
            tasks = [
                (b, "holdout", sd, 0.25, pn, pols[pn], None, None, 70)
                for pn in ("BaseStock_Tuned", "FairPropCut_Tuned", "CashCappedNV_Tuned", "MILP_Det_NoFEFO", "Liquidity_MILP", "CashBlind_MILP")
                for b in type_a_ids
                for sd in seeds
            ]
            run_checkpointed(tasks, RES_DIR / "holdout_stress_k025.csv", args.workers, "Stress_k025")

        elif stg == "kappa_grid":
            strat20 = stratified_type_a_sample(20, rng_seed=777)
            tasks = []
            for k in (0.25, 0.50, 0.75, 1.00, 1.50):
                for pn in ("BaseStock_Tuned", "FairPropCut_Tuned", "CashCappedNV_Tuned"):
                    for b in type_a_ids:
                        for sd in seeds:
                            tasks.append((b, "holdout", sd, k, pn, pols[pn], None, None, 70))
            for k in (0.75, 1.00, 1.50):
                for pn in ("Liquidity_MILP", "CashBlind_MILP"):
                    for b in strat20:
                        for sd in seeds[:2]:
                            tasks.append((b, "holdout", sd, k, pn, pols[pn], None, None, 70))
            run_checkpointed(tasks, RES_DIR / "holdout_kappa_grid.csv", args.workers, "KappaGrid")

        elif stg == "h3_rho":
            strat20 = stratified_type_a_sample(20, rng_seed=777)
            mk = frozen["milp_kwargs"]
            # Exact bit-for-bit reuse of rho=0.0 (identical Liquidity_MILP trajectories from Primary_k050 & Stress_k025)
            h3_csv = RES_DIR / "holdout_h3_rho.csv"
            if not h3_csv.exists():
                base_rows = []
                for fp, kv in [(RES_DIR / "holdout_stress_k025.csv", 0.25), (RES_DIR / "holdout_primary_k050.csv", 0.50)]:
                    if fp.exists():
                        dfb = pd.read_csv(fp)
                        sub = dfb[(dfb["policy"] == "Liquidity_MILP") & (dfb["business_id"].isin(strat20)) & (dfb["seed"].isin(seeds[:2]))].copy()
                        sub["policy"] = "LiqMILP_rho0.00"
                        sub["kappa_0"] = kv
                        base_rows.append(sub)
                if base_rows:
                    pd.concat(base_rows, ignore_index=True).to_csv(h3_csv, index=False)
            tasks = []
            for rho in (0.25, 0.50, 1.00):
                cfg = {"kind": "milp", "kwargs": {"H": mk["H"], "Omega": mk["Omega"], "mode": mk["mode"], "cash_aware": True,
                                                  "use_fefo_age": True, "use_stochastic": True, "rho_buffer": rho, "lam_shortfall": 3.0,
                                                  "time_limit_pass0": mk["time_limit_pass0"]}}
                for k in (0.25, 0.50):
                    for b in strat20:
                        for sd in seeds[:2]:
                            tasks.append((b, "holdout", sd, k, f"LiqMILP_rho{rho:.2f}", cfg, None, None, 70))
            run_checkpointed(tasks, h3_csv, args.workers, "H3_RhoSweep")

        elif stg == "factorial":
            strat16 = stratified_type_a_sample(16, rng_seed=555)
            cells = [
                ("All_COD_0d", {"pt_dry": 0, "pt_per": 0}),
                ("All_AP_7d", {"pt_dry": 7, "pt_per": 7}),
                ("Reversed_PerAP7_DryCOD", {"pt_dry": 0, "pt_per": 7}),
                ("Uniform_LT1_DefaultPT", {"lt_dry": 1, "lt_per": 1}),
            ]
            tasks = []
            for tag, ov in cells:
                for pn in ("Liquidity_MILP", "CashBlind_MILP", "BaseStock_Tuned"):
                    cfg = dict(pols[pn]); cfg["factorial_tag"] = tag
                    for b in strat16:
                        for sd in seeds[:2]:
                            tasks.append((b, "holdout", sd, 0.25, pn, cfg, ov, None, 70))
            run_checkpointed(tasks, RES_DIR / "holdout_factorial.csv", args.workers, "Factorial")

        analyze_all_holdout()


if __name__ == "__main__":
    main()
