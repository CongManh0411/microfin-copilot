"""Unified MicroFin V9 Rolling-Horizon Linear-Recourse Stochastic MILP & Ablation Engine.

Single-pass stochastic MILP supporting ALL hypotheses and ablations from ONE verified linear model:
  - H1: cash_aware=True (Liquidity_MILP with finite linear shortfall shadow price 1 + lam_shortfall = 4.0 > m_max)
        vs cash_aware=False (CashBlind_MILP, time_limit=15s, gap <= 0.1%)
  - H2 (2x2 Ablation): use_fefo_age in {True, False} x use_stochastic in {True (Omega=18), False (Omega=1 deterministic)}
  - H3 (Static Reserve Buffer): rho_buffer in {0.0, 0.25, 0.50, 1.00} (R_b = rho * F_month_b)
  - Validation recourse structure: mode in {"OL", "2E"}
  - Monotonicity & finance: revolving credit_limit_vnd >= 0 and bank_annual_rate >= 0
"""
from __future__ import annotations

import time
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .data_loader import extract_causal_calendar

SCALE = 1e-6  # 1.0 solver unit == 1,000,000 VND


def sample_causal_scenarios(history_dem: np.ndarray, H: int, Omega: int, seed: int = 101, deterministic: bool = False) -> np.ndarray:
    """100% Causal Day-of-Week + Local-Level Block Residual Scenario Sampler."""
    T_hist, P = history_dem.shape
    dow_means = np.zeros((7, P), dtype=float)
    global_mean = np.maximum(1e-6, history_dem.mean(axis=0))
    for dw in range(7):
        rows = history_dem[dw::7]
        dow_means[dw] = rows.mean(axis=0) if len(rows) > 0 else global_mean
    dow_factor = dow_means / global_mean

    rec_win = min(21, T_hist)
    recent_slice = history_dem[T_hist - rec_win : T_hist]
    recent_expected = np.array([dow_means[t_idx % 7] for t_idx in range(T_hist - rec_win, T_hist)]).mean(axis=0)
    level_ratio = np.clip(recent_slice.mean(axis=0) / np.maximum(1e-6, recent_expected), 0.55, 1.45)

    base_future = np.array([global_mean * level_ratio * dow_factor[(T_hist + tau) % 7] for tau in range(H)])
    if deterministic or Omega == 1:
        return np.round(np.maximum(0.0, base_future))[None, :, :]

    rng = np.random.default_rng(seed)
    expected_hist = np.array([dow_means[t_idx % 7] for t_idx in range(T_hist)])
    rel_resid = history_dem / np.maximum(1e-3, expected_hist)

    max_start = max(0, T_hist - H)
    anchors = np.linspace(0, max_start, Omega, dtype=int)
    jitter = rng.integers(-3, 4, size=Omega)
    starts = np.clip(anchors + jitter, 0, max_start)

    scen = np.zeros((Omega, H, P), dtype=float)
    for w, st in enumerate(starts):
        st_al = st - ((st - T_hist) % 7)
        if st_al < 0:
            st_al += 7
        if st_al > max_start:
            st_al -= 7
        st_al = int(np.clip(st_al, 0, max_start))
        scen[w] = np.round(np.maximum(0.0, base_future * rel_resid[st_al : st_al + H]))
    return scen


def build_node_map(scen: np.ndarray, p_net: np.ndarray, H: int, Omega: int, mode: str) -> tuple[np.ndarray, int]:
    node_of = np.zeros((H, Omega), dtype=int)
    if mode == "OL" or Omega == 1:
        for tau in range(H):
            node_of[tau, :] = tau
        return node_of, H
    G = 3
    if Omega // G < 6:
        raise ValueError(f"2E mode requires >= 6 scenarios/cluster (Omega >= {6 * G}), got {Omega}.")
    wk1_rev = (scen[:, : min(7, H), :] @ p_net).sum(axis=1)
    order_w = np.argsort(wk1_rev)
    cluster_w = np.zeros(Omega, dtype=int)
    for rank, w_idx in enumerate(order_w):
        cluster_w[w_idx] = min(G - 1, (rank * G) // Omega)
    nid = 0
    for tau in range(min(7, H)):
        node_of[tau, :] = nid
        nid += 1
    for tau in range(7, H):
        for g in range(G):
            node_of[tau, cluster_w == g] = nid
            nid += 1
    return node_of, nid


def make_milp_policy(
    H: int = 21,
    Omega: int = 18,
    mode: str = "OL",
    cash_aware: bool = True,
    use_fefo_age: bool = True,
    use_stochastic: bool = True,
    rho_buffer: float = 0.0,
    lam_shortfall: float = 3.0,
    det_safety_z: float = 0.0,
    mip_rel_gap: float = 1e-3,
    node_limit: int = 500,
    threads: int = 1,
    solver_seed: int = 42,
):
    """Factory returning a callable `policy_fn(data, state_snap) -> dict` with identical deterministic solver budget for ALL MILP variants."""
    eff_omega = Omega if use_stochastic else 1
    eff_mode = mode if use_stochastic else "OL"

    def policy_fn(data: dict, st: dict) -> dict:
        t_rel = int(st["t_rel"])
        cur_idx = int(st["current_date_idx"])
        dry_step, per_step = int(data["dry_step"]), int(data["per_step"])

        rel_pipe = {(arr_t - t_rel, ii): qty for (arr_t, ii), qty in st["pipeline"].items() if arr_t > t_rel}
        rel_ap: dict[int, float] = {}
        if float(st["cod_due_today"]) > 0.0:
            rel_ap[0] = float(st["cod_due_today"])
        for ap in st["ap_ledger"]:
            if ap["status"] == "OPEN" and ap["due_day"] >= t_rel:
                rd = int(ap["due_day"] - t_rel)
                rel_ap[rd] = rel_ap.get(rd, 0.0) + float(ap["amount"])

        allowed_offsets = {
            0: {tau for tau in range(H) if (t_rel + tau) % dry_step == 0},
            1: {tau for tau in range(H) if (t_rel + tau) % per_step == 0},
        }
        return solve_v9_milp_step(
            data=data,
            current_date_idx=cur_idx,
            opening_cash_vnd=float(st["cash"]),
            opening_debt_vnd=float(st["bank_debt"]),
            credit_limit_vnd=float(st["credit_limit_vnd"]),
            bank_annual_rate=float(st["bank_annual_rate"]),
            init_inv_cohorts=st["cohorts"],
            pipeline_deliveries=rel_pipe,
            open_ap_due=rel_ap,
            accrued_wage_days_open=int(st["accrued_wage_days"]),
            allowed_order_offsets=allowed_offsets,
            H=H,
            Omega=eff_omega,
            mode=eff_mode,
            cash_aware=cash_aware,
            use_fefo_age=use_fefo_age,
            deterministic=(not use_stochastic),
            rho_buffer=rho_buffer,
            lam_shortfall=lam_shortfall,
            det_safety_z=det_safety_z,
            mip_rel_gap=mip_rel_gap,
            node_limit=node_limit,
            threads=threads,
            solver_seed=solver_seed,
            seed=101 + t_rel,
        )
    return policy_fn


def solve_v9_milp_step(
    data: dict,
    current_date_idx: int,
    opening_cash_vnd: float,
    opening_debt_vnd: float,
    credit_limit_vnd: float,
    bank_annual_rate: float,
    init_inv_cohorts: list[np.ndarray],
    pipeline_deliveries: dict[tuple[int, int], float],
    open_ap_due: dict[int, float],
    accrued_wage_days_open: int,
    allowed_order_offsets: dict[int, set[int]],
    H: int = 21,
    Omega: int = 18,
    mode: str = "OL",
    cash_aware: bool = True,
    use_fefo_age: bool = True,
    deterministic: bool = False,
    rho_buffer: float = 0.0,
    lam_shortfall: float = 3.0,
    det_safety_z: float = 0.0,
    mip_rel_gap: float = 1e-3,
    node_limit: int = 500,
    threads: int = 1,
    solver_seed: int = 42,
    seed: int = 101,
) -> dict:
    """Single-pass rolling-horizon stochastic MILP with exact FEFO age cohorts, BOM, MOV, and linear-recourse liquidity."""
    t_start = time.perf_counter()
    hist_dem = data["all_dem"][:current_date_idx]
    scen = sample_causal_scenarios(hist_dem, H, Omega, seed=seed, deterministic=deterministic)
    n_i, n_p = data["bom"].shape
    p_w = 1.0 / Omega
    p_net, c_ing, mov_vec = data["p_net"] * SCALE, data["c_ing"] * SCALE, data["mov_vec"] * SCALE
    open_cash = opening_cash_vnd * SCALE
    open_debt = opening_debt_vnd * SCALE
    cred_lim = credit_limit_vnd * SCALE
    daily_r = float(bank_annual_rate) / 365.0
    w_daily = data["daily_shift_wage"] * SCALE
    q25_cum_margin = np.maximum(0.0, data["q25_cum_margin_vnd"] * SCALE)
    reserve_buf = max(0.0, rho_buffer * data["monthly_fixed_total"] * SCALE)
    node_of, n_q_nodes = build_node_map(scen, p_net, H, Omega, mode)

    # H2 ablation switch: when use_fefo_age=False, pool ALL ingredients into 1 cohort (ignores shelf-life aging!)
    if use_fefo_age:
        eff_sl = [int(sl) if sl <= H else 1 for sl in data["sl_ing"]]
        is_pooled = [(sl > H) for sl in data["sl_ing"]]
    else:
        eff_sl = [1 for _ in data["sl_ing"]]
        is_pooled = [True for _ in data["sl_ing"]]

    max_q_i = np.ceil(data["u_caps"] * 1.25)
    init_inv = [
        np.array([float(np.sum(init_inv_cohorts[i]))], dtype=float)
        if is_pooled[i]
        else np.asarray(init_inv_cohorts[i], dtype=float)
        for i in range(n_i)
    ]

    fixed_non_wage_vnd, wage_events = extract_causal_calendar(data, current_date_idx, H, tail_days=14)
    commit_fixed = fixed_non_wage_vnd * SCALE
    ap_init_vec = np.zeros(H + 14, dtype=float)
    ap_beyond_tail = 0.0
    for rel_d, amt_vnd in open_ap_due.items():
        if 0 <= rel_d < H + 14:
            ap_init_vec[rel_d] += amt_vnd * SCALE
        elif rel_d >= H + 14:
            ap_beyond_tail += amt_vnd * SCALE

    wage_paydays_in_H = {rel: pre_w for rel, pre_w in wage_events if 0 <= rel < H}
    wage_paydays_tail = {rel: pre_w for rel, pre_w in wage_events if H <= rel < H + 14}
    last_wage_in_H = max(wage_paydays_in_H.keys()) if wage_paydays_in_H else -1
    use_bank = (cred_lim > 1e-9)

    cur = 0
    def alloc(sh):
        nonlocal cur
        sz = int(np.prod(sh))
        a = np.arange(cur, cur + sz, dtype=int).reshape(sh)
        cur += sz
        return a

    v_q = alloc((n_q_nodes, n_i))
    v_y = alloc((n_q_nodes, 2))
    v_ovf = alloc((Omega, H, n_i))
    v_I = [alloc((Omega, H, eff_sl[i])) for i in range(n_i)]
    v_x = [alloc((Omega, H, eff_sl[i])) for i in range(n_i)]
    v_s = alloc((Omega, H, n_p))
    v_C = alloc((Omega, H)) if cash_aware else None
    v_B = alloc((Omega, H)) if (cash_aware and use_bank) else None
    v_u = alloc((Omega, H)) if cash_aware else None
    v_utail = alloc((Omega,)) if cash_aware else None
    v_vbuf = alloc((Omega, H)) if (cash_aware and reserve_buf > 0.0) else None
    use_det_ss = (deterministic and det_safety_z > 0.0)
    v_ss = alloc((Omega, H, n_i)) if use_det_ss else None
    v_val = [alloc((Omega, max(1, eff_sl[i] - 1) if not is_pooled[i] else 1)) for i in range(n_i)]

    # Causal ingredient safety-stock targets for MILP_Det_FEFO_Safety (no fake sales; soft end-of-day stock floor!)
    ss_target = np.zeros(n_i, dtype=float)
    ss_pen = np.zeros(n_i, dtype=float)
    if use_det_ss:
        rec_h = hist_dem[max(0, len(hist_dem) - 56) :] @ data["bom"].T
        dows_h = np.arange(max(0, current_date_idx - len(rec_h)), current_date_idx) % 7
        dow_m = np.zeros((7, n_i), dtype=float)
        g_m = rec_h.mean(axis=0)
        for k_d in range(7):
            mk_d = (dows_h == k_d)
            dow_m[k_d] = rec_h[mk_d].mean(axis=0) if np.any(mk_d) else g_m
        resid_i = rec_h - np.array([dow_m[d_k] for d_k in dows_h])
        sd_ing = resid_i.std(axis=0, ddof=1) if len(rec_h) > 2 else np.zeros(n_i)
        prod_margins = np.maximum(0.0, p_net - (data["bom"].T @ c_ing))
        for i in range(n_i):
            cov_i = float(data["lt_vec"][i]) + float(data["per_step"] if data["sup_idx"][i] == 1 else data["dry_step"])
            raw_ss = float(det_safety_z) * float(sd_ing[i]) * np.sqrt(cov_i)
            cap_ss = min(0.75 * float(data["u_caps"][i]), max(0.0, float(data["sl_ing"][i]) - 1.0) * float(data["mu_ing"][i]))
            ss_target[i] = max(0.0, min(raw_ss, cap_ss))
            used_by = np.where(data["bom"][i, :] > 0)[0]
            # Per-unit daily stockout shadow cost (margin per unit of ingredient i, scaled modestly per day)
            m_per_u = float(np.mean([prod_margins[p] / data["bom"][i, p] for p in used_by])) if len(used_by) > 0 else float(c_ing[i])
            ss_pen[i] = 0.20 * m_per_u

    nv = cur
    lb, ub, integ = np.zeros(nv), np.full(nv, np.inf), np.zeros(nv, dtype=int)
    integ[v_q[0, :]] = 1
    integ[v_y.ravel()] = 1
    ub[v_y.ravel()] = 1.0
    if v_B is not None:
        ub[v_B.ravel()] = cred_lim

    for tau in range(H):
        nds = np.unique(node_of[tau, :])
        for s_id in (0, 1):
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
            can_ord = (tau in allowed_order_offsets[s_id]) and any(tau < H - data["lt_vec"][i] for i in ings_s)
            for nd in nds:
                if not can_ord:
                    ub[v_y[nd, s_id]] = 0.0
                    for i in ings_s:
                        ub[v_q[nd, i]] = 0.0
                else:
                    for i in ings_s:
                        ub[v_q[nd, i]] = 0.0 if tau >= H - data["lt_vec"][i] else float(max_q_i[i])

    rl, cl, vl, lhl, rhl = [], [], [], [], []
    rc = 0
    def add_row(cols, vals, lo, hi):
        nonlocal rc
        for c_i, v_i in zip(cols, vals):
            if abs(v_i) > 1e-12:
                rl.append(rc); cl.append(int(c_i)); vl.append(float(v_i))
        lhl.append(float(lo)); rhl.append(float(hi)); rc += 1

    # Supplier MOV constraints across all order nodes (mov_all = True)
    for nd in range(n_q_nodes):
        for s_id in (0, 1):
            if ub[v_y[nd, s_id]] == 0.0:
                continue
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id and ub[v_q[nd, i]] > 0]
            add_row([v_q[nd, i] for i in ings_s] + [v_y[nd, s_id]], [c_ing[i] for i in ings_s] + [-mov_vec[s_id]], 0.0, np.inf)
            for i in ings_s:
                add_row([v_q[nd, i], v_y[nd, s_id]], [1.0, -ub[v_q[nd, i]]], -np.inf, 0.0)

    def rec_var(w: int, tau: int, i: int) -> int:
        lt = int(data["lt_vec"][i])
        if tau < lt:
            return -1
        qv = int(v_q[node_of[tau - lt, w], i])
        return qv if ub[qv] > 0.0 else -1

    for w in range(Omega):
        # Physical inventory, overflow, age cohorts & consumption
        for i in range(n_i):
            U_i, K = float(data["u_caps"][i]), eff_sl[i]
            for tau in range(H):
                rv = rec_var(w, tau, i)
                hr = (rv >= 0)
                pq = float(pipeline_deliveries.get((tau, i), 0.0))
                if is_pooled[i]:
                    if tau == 0:
                        pv = float(init_inv[i][0]) + pq
                        add_row([v_I[i][w, 0, 0], v_ovf[w, 0, i]] + ([rv] if hr else []), [1.0, 1.0] + ([-1.0] if hr else []), pv, pv)
                        add_row([v_ovf[w, 0, i]] + ([rv] if hr else []), [1.0] + ([-1.0] if hr else []), pv - U_i, np.inf)
                    else:
                        add_row([v_I[i][w, tau, 0], v_I[i][w, tau - 1, 0], v_x[i][w, tau - 1, 0], v_ovf[w, tau, i]] + ([rv] if hr else []),
                                [1.0, -1.0, 1.0, 1.0] + ([-1.0] if hr else []), pq, pq)
                        add_row([v_ovf[w, tau, i], v_I[i][w, tau - 1, 0], v_x[i][w, tau - 1, 0]] + ([rv] if hr else []),
                                [1.0, -1.0, 1.0] + ([-1.0] if hr else []), pq - U_i, np.inf)
                    ub[v_I[i][w, tau, 0]] = U_i
                    add_row([v_x[i][w, tau, 0], v_I[i][w, tau, 0]], [1.0, -1.0], -np.inf, 0.0)
                else:
                    for r_idx in range(K - 1):
                        if tau == 0:
                            iv = float(init_inv[i][r_idx]); lb[v_I[i][w, 0, r_idx]] = iv; ub[v_I[i][w, 0, r_idx]] = iv
                        else:
                            add_row([v_I[i][w, tau, r_idx], v_I[i][w, tau - 1, r_idx + 1], v_x[i][w, tau - 1, r_idx + 1]], [1.0, -1.0, 1.0], 0.0, 0.0)
                    inf_t = (float(init_inv[i][K - 1]) if tau == 0 else 0.0) + pq
                    add_row([v_I[i][w, tau, K - 1], v_ovf[w, tau, i]] + ([rv] if hr else []), [1.0, 1.0] + ([-1.0] if hr else []), inf_t, inf_t)
                    add_row([v_I[i][w, tau, r_idx] for r_idx in range(K)], [1.0] * K, -np.inf, U_i)
                    add_row([v_ovf[w, tau, i]] + [v_I[i][w, tau, r_idx] for r_idx in range(K - 1)] + ([rv] if hr else []),
                            [1.0] + [-1.0] * (K - 1) + ([-1.0] if hr else []), inf_t - U_i, np.inf)
                    for r_idx in range(K):
                        add_row([v_x[i][w, tau, r_idx], v_I[i][w, tau, r_idx]], [1.0, -1.0], -np.inf, 0.0)

        # Shared BOM demand fulfillment
        for tau in range(H):
            for p in range(n_p):
                ub[v_s[w, tau, p]] = float(scen[w, tau, p])
            for i in range(n_i):
                K = eff_sl[i]
                add_row([v_x[i][w, tau, r_idx] for r_idx in range(K)] + [v_s[w, tau, p] for p in range(n_p)],
                        [1.0] * K + [-float(data["bom"][i, p]) for p in range(n_p)], 0.0, 0.0)

        # Daily cash-calendar, AP/COD timing, revolving bank debt, H3 static reserve buffer & 14-day post-window cover
        if cash_aware:
            for tau in range(H):
                cols, vals = [v_C[w, tau], v_u[w, tau]], [1.0, -1.0]
                if v_B is not None:
                    cols.append(v_B[w, tau]); vals.append(-1.0)
                rh = (open_cash - open_debt * (1.0 + daily_r)) if tau == 0 else 0.0
                if tau > 0:
                    cols.append(v_C[w, tau - 1]); vals.append(-1.0)
                    if v_B is not None:
                        cols.append(v_B[w, tau - 1]); vals.append(1.0 + daily_r)
                for p in range(n_p):
                    cols.append(v_s[w, tau, p]); vals.append(-float(p_net[p]))
                for i in range(n_i):
                    pt = int(data["pt_vec"][i])
                    rec_d = tau if pt == 0 else tau - pt
                    if rec_d >= 0:
                        rv = rec_var(w, rec_d, i)
                        if rv >= 0:
                            cols.append(rv); vals.append(float(c_ing[i]))
                        pq = float(pipeline_deliveries.get((rec_d, i), 0.0))
                        if pq > 0:
                            rh -= pq * float(c_ing[i])
                if tau in wage_paydays_in_H:
                    pre_w = wage_paydays_in_H[tau]
                    rh -= (pre_w + min(30 - pre_w, tau + 1)) * w_daily
                rh -= float(commit_fixed[tau] + ap_init_vec[tau])
                add_row(cols, vals, rh, rh)

                if v_vbuf is not None:
                    add_row([v_C[w, tau], v_vbuf[w, tau]], [1.0, 1.0], reserve_buf, np.inf)

            for Kp in range(14):
                cp, vp = [v_C[w, H - 1], v_utail[w]], [1.0, 1.0]
                if v_B is not None:
                    cp.append(v_B[w, H - 1]); vp.append(-1.0)
                ext = 0.0
                for k in range(Kp + 1):
                    dd = H + k
                    ext += float(commit_fixed[dd] + ap_init_vec[dd])
                    if dd in wage_paydays_tail:
                        ext += 30.0 * w_daily
                    for i in range(n_i):
                        pt = int(data["pt_vec"][i])
                        rec_d = dd - pt
                        if pt > 0 and 0 <= rec_d < H:
                            rv = rec_var(w, rec_d, i)
                            if rv >= 0:
                                cp.append(rv); vp.append(-float(c_ing[i]))
                            pq = float(pipeline_deliveries.get((rec_d, i), 0.0))
                            if pq > 0:
                                ext += pq * float(c_ing[i])
                add_row(cp, vp, ext - float(q25_cum_margin[Kp]) - cred_lim, np.inf)

        # Deterministic safety-stock soft floor (ending inventory after consumption >= ss_target[i] - v_ss)
        if v_ss is not None:
            for tau in range(H):
                for i in range(n_i):
                    if ss_target[i] <= 1e-6:
                        ub[v_ss[w, tau, i]] = 0.0
                        continue
                    K = eff_sl[i]
                    # Only surviving cohorts (r >= 1 if FEFO, else pooled r=0) carry into next day
                    r_rng = range(1, K) if (not is_pooled[i] and K > 1) else range(K)
                    cols_ss = [v_I[i][w, tau, r_idx] for r_idx in r_rng] + [v_x[i][w, tau, r_idx] for r_idx in r_rng] + [v_ss[w, tau, i]]
                    vals_ss = [1.0] * len(r_rng) + [-1.0] * len(r_rng) + [1.0]
                    add_row(cols_ss, vals_ss, ss_target[i], np.inf)

        # Terminal EDF absorbable inventory valuation
        for i in range(n_i):
            U_i, mu_i = float(data["u_caps"][i]), float(data["mu_ing"][i])
            if is_pooled[i]:
                add_row([v_val[i][w, 0], v_I[i][w, H - 1, 0], v_x[i][w, H - 1, 0]], [1.0, -1.0, 1.0], -np.inf, 0.0)
                ub[v_val[i][w, 0]] = min(U_i, max(1.0, float(data["sl_ing"][i] - H if use_fefo_age else data["sl_ing"][i])) * mu_i)
            else:
                K = eff_sl[i]
                for rr in range(1, K):
                    vv = v_val[i][w, rr - 1]
                    add_row([vv, v_I[i][w, H - 1, rr], v_x[i][w, H - 1, rr]], [1.0, -1.0, 1.0], -np.inf, 0.0)
                    add_row([v_val[i][w, k - 1] for k in range(1, rr + 1)], [1.0] * rr, -np.inf, rr * mu_i)

    # Objective: Maximize E[NW_H] - lam_shortfall * E[sum u] - 1.0 * E[u_tail] - 0.25 * E[sum v_buf]
    c = np.zeros(nv)
    if not cash_aware:
        for w in range(Omega):
            for tau in range(H):
                for p in range(n_p):
                    c[v_s[w, tau, p]] -= p_w * float(p_net[p])
                for i in range(n_i):
                    rv = rec_var(w, tau, i)
                    if rv >= 0:
                        c[rv] += p_w * float(c_ing[i])
            for i in range(n_i):
                ci = float(c_ing[i])
                c[v_val[i][w, :]] -= p_w * ci
                c[v_ovf[w, :, i]] += p_w * 1e-5 * ci
                if not is_pooled[i]:
                    K = eff_sl[i]
                    for r_idx in range(K):
                        c[v_x[i][w, :, r_idx]] += p_w * 1e-5 * ci * ((r_idx + 1) / K)
    else:
        for w in range(Omega):
            c[v_C[w, H - 1]] -= p_w
            if v_B is not None:
                c[v_B[w, H - 1]] += p_w
            c[v_u[w, :]] += p_w * (1.0 + lam_shortfall)
            c[v_utail[w]] += p_w * 1.0
            if v_vbuf is not None:
                # H3 static reserve penalty (penalizes dipping below rho * F_month)
                c[v_vbuf[w, :]] += p_w * 0.25
            if v_ss is not None:
                for i in range(n_i):
                    if ss_pen[i] > 0.0:
                        c[v_ss[w, :, i]] += p_w * float(ss_pen[i])
            for i in range(n_i):
                ci = float(c_ing[i])
                c[v_val[i][w, :]] -= p_w * ci
                c[v_ovf[w, :, i]] += p_w * 1e-5 * ci
                pt = int(data["pt_vec"][i])
                if pt > 0:
                    for tau in range(max(0, H - pt), H):
                        rv = rec_var(w, tau, i)
                        if rv >= 0:
                            c[rv] += p_w * ci
                if not is_pooled[i]:
                    K = eff_sl[i]
                    for r_idx in range(K):
                        c[v_x[i][w, :, r_idx]] += p_w * 1e-5 * ci * ((r_idx + 1) / K)

    # Built-in Day-0 cash-outlay tie-breaker (100 VND per 1M VND spent)
    for i in range(n_i):
        c[v_q[0, i]] += 1e-4 * float(c_ing[i])
        for nd in range(1, n_q_nodes):
            c[v_q[nd, i]] += 1e-6 * float(c_ing[i])

    A = sparse.csc_matrix((vl, (rl, cl)), shape=(rc, nv))
    # Strictly deterministic stopping: ZERO wall-clock time_limit! Controlled solely by mip_rel_gap + node_limit + threads=1 + random_seed.
    solver_opts = {
        "mip_rel_gap": float(mip_rel_gap),
        "node_limit": int(node_limit),
        "threads": int(threads),
        "random_seed": int(solver_seed),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = milp(c=c, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lhl, rhl), options=solver_opts)
    q0 = np.round(res.x[v_q[0, :]]).astype(int) if res.x is not None else np.zeros(n_i, dtype=int)
    obj_val = (-float(res.fun)) if res.x is not None else -1e9
    max_u = float(np.max(res.x[v_u])) if (cash_aware and res.x is not None) else 0.0
    path_tag = "CashBlind" if not cash_aware else ("Clean" if max_u <= 1e-6 else "Recourse")
    mip_gap_raw = res.get("mip_gap", 0.0)
    mip_gap_val = float(mip_gap_raw) if (mip_gap_raw is not None and np.isfinite(mip_gap_raw)) else float("nan")
    node_cnt = int(res.get("mip_node_count", 0) or 0)
    dual_bnd = res.get("mip_dual_bound", None)
    return {
        "path": path_tag,
        "status": int(res.status),
        "mip_gap": mip_gap_val,
        "mip_node_count": node_cnt,
        "mip_dual_bound": float(-dual_bnd) if dual_bnd is not None else float("nan"),
        "ms": round((time.perf_counter() - t_start) * 1e3, 1),
        "obj_nw": obj_val,
        "q0": q0,
    }
