# MicroFin — Step 1 Deterministic Repeatability Verification Package

## What Was Changed in Step 1
1. **Removed all wall-clock `time_limit` termination** in `src/v9_engine/milp_solver.py` and enforced an **identical deterministic stopping budget** across ALL MILP variants (`Liquidity_MILP`, `CashBlind_MILP`, ablations):
   - `mip_rel_gap = 1e-3`
   - `node_limit = 500`
   - `threads = 1`
   - `random_seed = 42`
2. **Added mandatory per-call and per-trajectory solver diagnostics** in `src/v9_engine/milp_solver.py` and `src/v9_engine/ledger_70d.py`:
   - `n_milp_calls`, `n_milp_optimal`, `n_milp_non_optimal`, `n_node_limit_hits`, `max_mip_gap_pct`, `mean_mip_gap_pct`, `total_mip_nodes`, `max_mip_nodes`, and 70-day order matrix SHA-256 (`q_hash`).
3. **Pinned exact environment versions** in `requirements_pinned.txt` (`Python 3.13.15`, `scipy==1.18.1`, `numpy==2.5.3`, `pandas==3.0.6`, `scikit-learn==1.9.1`).

## Verified Step 1 Proof Output (`results/step1_determinism_proof.csv` & `step1_determinism_summary.json`)
- **Scope:** 5 diverse Dev businesses spanning all 5 sectors (`B001` cafe, `B025` milk_tea, `B057` small_restaurant, `B073` mini_retail, `B097` grocery) × 2 MILPs (`Liquidity_MILP`, `CashBlind_MILP`) × 2 independent parallel runs (10 workers).
- **Result:** `10/10` pairs exact match (`max_dnw_diff_vnd = 0.0 VND`, `10/10` `q_hash` identical across all 70 days), `470/470` MILP calls solved to `status = 0 (Optimal)`, `0` node-limit hits, `max_mip_gap_pct_overall = 0.0959%`.

## Re-run Command
```powershell
$env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
python -m src.v9_engine.verify_step1_determinism
```
*(Note: This checkpoint package covers Step 1 only; Steps 2–4 — wide Dev tuning, `MILP_Det_FEFO_Safety`, fresh independent business cohort, 5-seed confirmatory run, new SHA-256 freeze, and revised manuscript — have not yet been executed.)*
