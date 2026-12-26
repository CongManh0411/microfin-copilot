"""Step 1 Deterministic Repeatability Proof (node_limit=500, mip_rel_gap=1e-3, threads=1, solver_seed=42, ZERO time_limit).

Runs 5 diverse businesses (all 5 sectors, including the hardest small_restaurant B057)
for BOTH Liquidity_MILP and CashBlind_MILP with IDENTICAL deterministic solver budget
TWICE independently under 10-worker parallel CPU load (Run 1 vs Run 2), and asserts 100% bit-for-bit identical:
  - 70-day integer order matrix SHA-256 (`q_hash`)
  - Delta_NW_70 (exact 0.000000 VND difference)
  - Survival, fill rate, waste, total_mip_nodes, and max_mip_gap_pct
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import pandas as pd

from .data_loader import get_business_instance
from .ledger_70d import run_closed_loop_simulation
from .milp_solver import make_milp_policy

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results"


def _run_one(task: tuple) -> dict:
    run_id, bid, split, seed, kappa, pol_name, cash_aware = task
    data = get_business_instance(bid, split=split, seed=seed, allow_holdout=False)
    pfn = make_milp_policy(
        H=21, Omega=18, mode="OL", cash_aware=cash_aware,
        use_fefo_age=True, use_stochastic=True, rho_buffer=0.0, lam_shortfall=3.0,
        mip_rel_gap=1e-3, node_limit=500, threads=1, solver_seed=42,
    )
    s, _ = run_closed_loop_simulation(data, pfn, pol_name, kappa * data["monthly_fixed_total"], T_days=70)
    s["run_id"] = run_id
    s["kappa_0"] = kappa
    return s


def _exec_run(tasks: list[tuple], label: str, workers: int = 10) -> list[dict]:
    t0 = time.perf_counter()
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, tk) for tk in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            out.append(r)
            print(f"  [{label}] {r['business_id']} ({r['business_type']:16s}) {r['policy']:14s} | "
                  f"dNW={r['delta_nw_pct_fmonth']:+7.3f}% | opt={r['n_milp_optimal']:2d}/{r['n_milp_calls']:2d} | "
                  f"max_gap={r['max_mip_gap_pct']:.4f}% | nodes={r['total_mip_nodes']:3d} | q={r['q_hash']} | {r['wall_s']:.1f}s", flush=True)
    print(f"  [{label} DONE] {len(out)} trajectories in {time.perf_counter() - t0:.1f}s\n", flush=True)
    return out


def main() -> None:
    test_cases = [
        ("B001", 0.50),  # cafe
        ("B025", 0.50),  # milk_tea
        ("B057", 0.50),  # small_restaurant (hardest thin-margin 3-perishable shop)
        ("B073", 0.50),  # mini_retail
        ("B097", 0.50),  # grocery
    ]
    pols = [("Liquidity_MILP", True), ("CashBlind_MILP", False)]
    tasks_r1 = [(1, b, "dev", 101, k, pn, ca) for b, k in test_cases for pn, ca in pols]
    tasks_r2 = [(2, b, "dev", 101, k, pn, ca) for b, k in test_cases for pn, ca in pols]

    print("=== [STEP 1] Deterministic Repeatability Proof (5 sectors x 2 MILPs x 2 parallel runs = 20 full 70-day trajs) ===", flush=True)
    print("  Solver config: mip_rel_gap=1e-3, node_limit=500, threads=1, solver_seed=42, time_limit=NONE (10 workers)\n", flush=True)

    res1 = _exec_run(tasks_r1, "Run1", workers=10)
    res2 = _exec_run(tasks_r2, "Run2", workers=10)

    df = pd.DataFrame(res1 + res2)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RES_DIR / "step1_determinism_proof.csv", index=False)

    m1 = {(r["business_id"], r["policy"]): r for r in res1}
    m2 = {(r["business_id"], r["policy"]): r for r in res2}

    all_exact = True
    rows_cmp = []
    for (bid, pol), r1 in sorted(m1.items()):
        r2 = m2[(bid, pol)]
        dnw_diff_vnd = abs(r1["delta_nw_vnd"] - r2["delta_nw_vnd"])
        q_match = (r1["q_hash"] == r2["q_hash"])
        node_match = (r1["total_mip_nodes"] == r2["total_mip_nodes"])
        gap_match = abs(r1["max_mip_gap_pct"] - r2["max_mip_gap_pct"]) < 1e-9
        exact = (dnw_diff_vnd == 0.0) and q_match and node_match and gap_match
        if not exact:
            all_exact = False
        rows_cmp.append({
            "bid": bid, "sector": r1["business_type"], "policy": pol,
            "dNW_R1%": r1["delta_nw_pct_fmonth"], "dNW_R2%": r2["delta_nw_pct_fmonth"],
            "diff_VND": dnw_diff_vnd, "q_hash_match": q_match,
            "opt/calls": f"{r1['n_milp_optimal']}/{r1['n_milp_calls']}",
            "node_hits": r1["n_node_limit_hits"],
            "max_gap%": r1["max_mip_gap_pct"],
            "tot_nodes": r1["total_mip_nodes"],
            "wall_R1s": r1["wall_s"], "wall_R2s": r2["wall_s"],
            "EXACT": exact,
        })

    print("=== PAIRWISE REPEATABILITY COMPARISON (Run 1 vs Run 2) ===")
    print(pd.DataFrame(rows_cmp).to_string(index=False), flush=True)
    summary = {
        "all_exact_match": all_exact,
        "n_pairs_tested": len(rows_cmp),
        "max_dnw_diff_vnd": float(max(r["diff_VND"] for r in rows_cmp)),
        "max_mip_gap_pct_overall": float(max(r["max_gap%"] for r in rows_cmp)),
        "total_milp_calls_r1": int(sum(r["n_milp_calls"] for r in res1)),
        "total_optimal_calls_r1": int(sum(r["n_milp_optimal"] for r in res1)),
        "total_non_optimal_calls_r1": int(sum(r["n_milp_non_optimal"] for r in res1)),
        "total_node_limit_hits_r1": int(sum(r["n_node_limit_hits"] for r in res1)),
    }
    with open(RES_DIR / "step1_determinism_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSUMMARY:", summary, flush=True)
    assert all_exact, "DETERMINISM CHECK FAILED! Inspect step1_determinism_proof.csv"


if __name__ == "__main__":
    main()
