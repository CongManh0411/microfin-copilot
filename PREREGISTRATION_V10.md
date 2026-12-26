# MicroFin V10 — Short Confirmatory Pre-Registration Protocol

**Status:** LOCKED BEFORE GENERATING INDEPENDENT CONFIRMATORY COHORT  
**Public Tag:** `v10-prereg-locked` (Repository: `https://github.com/CongManh0411/microfin-copilot`)  
**Pinned Environment:** `requirements_pinned.txt` (`Python 3.13.15`, `scipy==1.18.1`, `numpy==2.5.3`, `pandas==3.0.6`, `scikit-learn==1.9.1`)  
**Code Integrity Manifest:** `results/v10_prereg_code_manifest.json` (SHA-256 of ALL `src/v9_engine/*.py` files, zero exclusions)

---

## 1. Deterministic Solver Budget & Hardware Throughput Lock (Step 1 Verified)

- **Identical Solver Stopping Rule for ALL MILP Variants** (`Liquidity_MILP`, `CashBlind_MILP`, `MILP_Stoch_NoFEFO`, `MILP_Det_FEFO_Safety`, `MILP_Det_NoFEFO`):
  - `mip_rel_gap = 1e-3`, `node_limit = 500`, `threads = 1`, `solver_seed = 42`, **`time_limit = None`** (no wall-clock termination).
  - Mandatory per-trajectory logging: `n_milp_calls`, `n_milp_optimal`, `n_milp_non_optimal`, `n_node_limit_hits`, `max_mip_gap_pct`, `mean_mip_gap_pct`, `total_mip_nodes`, `max_mip_nodes`, `q_hash`, and `max_cons_err_vnd` ($< 10^{-5}$ VND across all 4 conservation laws).
- **Verified Determinism (`results/step1_determinism_summary.json`):** `10/10` pairs across all 5 sectors matched to `0.0 VND` with identical 70-day `q_hash`, `470/470` `status = 0 (Optimal)`, `0` node-limit hits, `max_mip_gap_pct = 0.0959%`.
- **Measured Parallel Throughput (`threads = 1`, `OMP_NUM_THREADS = 1`):** `workers = 4` (`37.4` solves/min), `6` (`22.1`), **`8` (`75.4` solves/min — optimal locked worker count)**, `10` (`69.3`), `12` (`29.6`), with `100%` bit-for-bit identical `q0` across all worker counts.

---

## 2. Pre-Locked Dev Hyperparameter Selection Rule & Frozen Competitor Configs (Step 2)

- **Selection Rule (Locked Prior to Running `Dev` Grids):** On `Dev` ($N = 94$ Type A businesses $\times$ 5 Dev seeds `101..105` = 470 trajectories/candidate at $\kappa_0 = 0.50$), let $d_{\min}$ be the lowest business default rate (%) in a family's grid. Select the candidate maximizing `mean_dnw_pct_F` subject to `bus_default_pct <= d_min + 1.5 pp` (tie-break: lower `bus_default_pct`, then higher `med_dnw_pct_F`).
- **Locked Configurations (`results/v10_dev_tuning_and_power.json`, `10,175/10,175` MILP calls optimal, `0` node-limit hits, `max_gap = 0.0999%`):**

| Policy Family | Selected Config (Locked) | Dev Bus. Default | Dev Mean $\Delta\text{NW}$ (% $F^{\text{m}}$) | Dev Med. $\Delta\text{NW}$ (% $F^{\text{m}}$) | Dev Waste (M VND) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `BaseStock_Seasonal_Safety` | `buffer_mode='days', buffer_val=2.5, lookback=56, mov='always_topup'` | 10.64% (10/94) | +209.86% | +186.78% | 3.102 |
| `FairPropCut_Tuned` (on `BS_days_2.5`) | `lookahead=3, margin_conservatism=0.80, protect_cod_min_days=1.5` | 9.57% (9/94) | +217.58% | +192.17% | 3.097 |
| `Newsvendor_Uncapped` (`use_cash_cap=False`) | `fractile_scale=1.05, lookback=56` (clip `0.99`) | 9.57% (9/94) | +207.18% | +176.59% | 0.704 |
| `CashCappedNV_True` (`use_cash_cap=True`) | `fractile_scale=1.00, lookahead=7, lookback=56` | 11.70% (11/94) | +199.62% | +171.39% | 0.678 |
| `MILP_Det_FEFO_Safety` ($\Omega=1$, FEFO) | `det_safety_z=2.0` (soft end-of-day stock floor, no fake sales) | 9.57% (9/94) | +212.97% | +184.07% | 1.839 |
| `Liquidity_MILP` (Proposed) | `H=21, Omega=18, mode='OL', cash_aware=True, FEFO=True, lam_u=3.0` | — | — | — | — |
| `CashBlind_MILP` (Equal-Budget Comparator) | `H=21, Omega=18, mode='OL', cash_aware=False, FEFO=True` | — | — | — | — |

---

## 3. Independent New-Business Confirmatory Cohort & Power Analysis

Because the original 120 businesses (`B001..B120`) were already evaluated on Holdout seeds `301..302` in V9, **Step 3 will generate a brand-new independent cohort of businesses** (`cohort_seed = 20260999`, IDs `N001..N190`, 38 per sector, fresh parameters & randomized contractual due dates) evaluated over **$S = 5$ fresh confirmatory demand seeds (`501..505`)**!

**Dev Mixed-Effects Power Analysis (`results/v10_dev_tuning_and_power.json`, 17 stratified Type A $\times$ 3 Dev seeds, evaluated at $S = 5$ fresh seeds under worst-case Holm-3 $\alpha = 0.025/3 = 0.00833$):**

| Hypothesis | Comparator & Regime | Target $\delta$ | Dev Obs. Mean Diff | $\sigma_{\text{between}}$ | $\sigma_{\text{within}}$ | ICC | $N_{\text{req}}$ (80%, Holm-3) | Power @ $N=150$ ($\alpha=0.025$ / Holm-3) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$H_{1a}$** | `Liquidity_MILP` vs. `CashBlind_MILP` (Baseline AP, $\kappa_0=0.50$) | `+5.0 pp` | `-0.48 pp` | `1.233` | `1.681` | `0.350` | `1` (Tango NI $\ge 73$) | **100.0% / 100.0%** |
| **$H_{1b}$** | `Liquidity_MILP` vs. `CashBlind_MILP` (`All_COD_0d`, $\kappa_0=0.25$) | `+5.0 pp` | `+6.62 pp` | `16.406` | `18.984` | `0.428` | **`143`** | **91.2% / 82.2%** |
| **$H_2$** | `Liquidity_MILP` vs. `MILP_Det_FEFO_Safety` (Baseline AP, $\kappa_0=0.50$) | `+3.0 pp` | `+0.41 pp` | `4.643` | `4.663` | `0.498` | `31` | **100.0% / 100.0%** |

- **Planned Sample Size:** Generate $N_{\text{total}} = 190$ new businesses (`38 × 5` sectors), yielding expected **$N_{\text{Type A}} \approx 148\text{–}150 \ge 143$** viable businesses (classified strictly ex-ante on training days `0..259`, ratio $\ge 1.10$, unaltered Type B preserved as structural-loss controls). This guarantees $\ge 80\%$ power for **every** confirmatory hypothesis under worst-case Holm-3 adjustment and exceeds Tango NI ($N \ge 73$).

---

## 4. Confirmatory Hypotheses, Decision Rules & Holm Correction ($H_3$ Dropped)

Business $b$ is the independent statistical unit ($Y_b = \max_{s=501..505} \mathbb{I}(\text{halted}_{b,s})$ for solvency; $\bar{\Delta}_b = \frac{1}{5}\sum_{s=501}^{505} \Delta\text{NW}_{70,b,s}/F^{\text{month}}_b$ for net worth). **Family-wise error across $\{H_{1a}, H_{1b}, H_2\}$ is controlled by Holm (1979) step-down adjustment** applied to the **one-sided paired Wilcoxon (`greater`: Proposed > Comparator)** p-values:

1. **$H_{1a}$ (Primary 1 — Baseline Trade Credit, $\kappa_0 = 0.50$):** Confirmed iff: (a) Tango (1998) one-sided 97.5% upper CI on $p_{\text{Liq}} - p_{\text{CB}} < +5.0\text{ pp}$; AND (b) mean $\bar{\Delta}_{\text{Liq}} - \bar{\Delta}_{\text{CB}} \ge +5.0\text{ pp}$ with 95% cluster-bootstrap CI lower bound $> 0$ AND Holm-adjusted one-sided (`greater`) Wilcoxon $p < 0.025$.
2. **$H_{1b}$ (Primary 2 — No-Trade-Credit `All_COD_0d`, $\kappa_0 = 0.25$):** Confirmed iff: (a) Tango (1998) one-sided 97.5% upper CI on $p_{\text{Liq}} - p_{\text{CB}} < +5.0\text{ pp}$ (strict survival superiority reported separately iff upper CI $< 0$); AND (b) mean $\bar{\Delta}_{\text{Liq}} - \bar{\Delta}_{\text{CB}} \ge +5.0\text{ pp}$ with 95% cluster-bootstrap CI lower bound $> 0$ AND Holm-adjusted one-sided (`greater`) Wilcoxon $p < 0.025$.
3. **$H_2$ (Primary 3 — Multi-Scenario Stochasticity vs. Deterministic-with-Safety-Stock, $\kappa_0 = 0.50$):** Confirmed iff: (a) Tango (1998) one-sided 97.5% upper CI on $p_{\text{Liq}} - p_{\text{DetSafety}} < +5.0\text{ pp}$; AND (b) mean $\bar{\Delta}_{\text{Liq}} - \bar{\Delta}_{\text{DetSafety}} \ge +3.0\text{ pp}$ with 95% cluster-bootstrap CI lower bound $> 0$ AND Holm-adjusted one-sided (`greater`) Wilcoxon $p < 0.025$.
4. **$H_3$ (Static Cash Reserve Buffer): DROPPED.** Removed from confirmatory scope (no claims will be made from small-sample reserve sweeps).
5. **Secondary / Exploratory Comparisons (Clearly Labelled as Secondary):** Comparisons against `BaseStock_Seasonal_Safety` (`BS_days_2.5`), `FairPropCut_Tuned` (`PC_la3_m0.8_p1.5`), `Newsvendor_Uncapped` (`NVU_f1.05`), `CashCappedNV_True` (`NVC_f1.0_la7`), `MILP_Stoch_NoFEFO` (isolating FEFO waste reduction), `MILP_Det_NoFEFO_z0`, Type B controls, and public real-POS traces (explicitly noting the `1.64×` test-period demand multiplier on `coffee_shop_daily` and reporting `CashBlind_MILP` on every row).

---

## 5. Mandatory Reporting & Integrity Commitments
- Always report **both** exact business counts (`k/N`) and percentages for defaults and wins, **both** mean and median with 95% bootstrap CIs, and **explicit direction** of Wilcoxon tests (never reporting a significant negative Wilcoxon p-value beside a positive mean without stating direction).
- Clearly describe `SECTOR_SPECS` as **hand-specified structural parameters verified against real-POS summary envelopes** (not MLE-estimated from POS).
- Report all outcomes neutrally regardless of whether $H_{1a}$, $H_{1b}$, or $H_2$ are confirmed or refuted.
