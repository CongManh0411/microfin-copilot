"""Monolithic 70-Day Hindsight Oracle for MicroFin V9 Invariant Verification.

Solves a SINGLE MILP over all T = 70 days with perfect foresight of realized demand d_{p, 0..69},
allowing voluntary insolvency halt alpha_t in {0,1} (matching exact post-halt wage-cut and committed
contract-obligation physics of ledger_70d.py!), and returns BOTH:
  - Primal Delta_NW_70_Oracle
  - Exact HiGHS Best Dual Upper Bound (guaranteed upper bound >= ANY causal policy's Delta_NW_70!).
"""
from __future__ import annotations

import time
import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from .ledger_70d import build_initial_cohorts, compute_initial_accrued_wage_days

SCALE = 1e-6


def solve_monolithic_oracle(
    data: dict,
    opening_cash_vnd: float,
    T_days: int = 70,
    credit_limit_vnd: float = 0.0,
    bank_annual_rate: float = 0.12,
    time_limit: float = 20.0,
) -> dict:
    """Solve the Monolithic T_days Hindsight Oracle (exact relaxation/upper bound of ledger_70d.py)."""
    t0 = time.perf_counter()
    start_idx = int(data["train_end_idx"])
    n_i, n_p = data["bom"].shape
    p_net, c_ing, mov_vec = data["p_net"] * SCALE, data["c_ing"] * SCALE, data["mov_vec"] * SCALE
    u_caps = data["u_caps"]
    open_cash = opening_cash_vnd * SCALE
    cred_lim = credit_limit_vnd * SCALE
    daily_r = float(bank_annual_rate) / 365.0
    w_daily = data["daily_shift_wage"] * SCALE
    dry_step, per_step = int(data["dry_step"]), int(data["per_step"])

    accrued_open = compute_initial_accrued_wage_days(data, start_idx)
    init_cohorts, init_qty = build_initial_cohorts(data)
    nw_0_scaled = open_cash + float(np.dot(init_qty, c_ing)) - accrued_open * w_daily

    # Exact realized demand & contractual obligations over [0 .. T_days - 1]
    dem = data["all_dem"][start_idx : start_idx + T_days]
    true_fix = np.zeros(T_days, dtype=float)
    wage_paydays: list[int] = []
    fob_df = data["fob_df"]
    for t in range(T_days):
        ds = data["all_dates"][start_idx + t]
        for _, r in fob_df[fob_df["due_date"].str.slice(0, 10) == ds].iterrows():
            if str(r["obligation_type"]) == "wages":
                wage_paydays.append(t)
            else:
                true_fix[t] += float(r["amount"]) * SCALE

    # Only items with SL_i <= T_days need explicit age cohorts; items with SL_i > T_days never expire inside T_days!
    eff_sl = [int(sl) if sl <= T_days else 1 for sl in data["sl_ing"]]
    is_pooled = [(sl > T_days) for sl in data["sl_ing"]]
    max_q_i = np.ceil(u_caps * 1.25)
    max_cod = sum(c_ing[i] * max_q_i[i] for i in range(n_i) if data["pt_vec"][i] == 0)
    max_ap = sum(c_ing[i] * max_q_i[i] for i in range(n_i) if data["pt_vec"][i] > 0)
    use_bank = (cred_lim > 1e-9)

    cur = 0
    def alloc(sh):
        nonlocal cur
        sz = int(np.prod(sh)); a = np.arange(cur, cur + sz, dtype=int).reshape(sh); cur += sz; return a

    v_q = alloc((T_days, n_i))
    v_y = alloc((T_days, 2))
    v_alpha = alloc((T_days,))   # 1 = survived end of day t (op_alive on day t is alpha[t-1], with alpha[-1]=1)
    v_Rt = alloc((T_days, n_i))  # actual receipt = q[t-L, i] * alpha[t-1]
    v_ovf = alloc((T_days, n_i))
    v_I = [alloc((T_days, eff_sl[i])) for i in range(n_i)]
    v_x = [alloc((T_days, eff_sl[i])) for i in range(n_i)]
    v_s = alloc((T_days, n_p))
    v_C = alloc((T_days,))
    v_B = alloc((T_days,)) if use_bank else None
    v_u = alloc((T_days,))
    v_val = [alloc((max(1, eff_sl[i] - 1) if not is_pooled[i] else 1,)) for i in range(n_i)]

    nv = cur
    lb, ub, integ = np.zeros(nv), np.full(nv, np.inf), np.zeros(nv, dtype=int)
    integ[v_q.ravel()] = 1
    integ[v_y.ravel()] = 1; ub[v_y.ravel()] = 1.0
    integ[v_alpha] = 1; ub[v_alpha] = 1.0
    if v_B is not None:
        ub[v_B] = cred_lim

    for t in range(T_days):
        for s_id, step_s in ((0, dry_step), (1, per_step)):
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
            can_ord = (t % step_s == 0) and any(t < T_days - data["lt_vec"][i] for i in ings_s)
            if not can_ord:
                ub[v_y[t, s_id]] = 0.0
                for i in ings_s: ub[v_q[t, i]] = 0.0
            else:
                for i in ings_s: ub[v_q[t, i]] = 0.0 if t >= T_days - data["lt_vec"][i] else float(max_q_i[i])

    rl, cl, vl, lhl, rhl = [], [], [], [], []
    rc = 0
    def add_row(cols, vals, lo, hi):
        nonlocal rc
        for c, v in zip(cols, vals):
            if abs(v) > 1e-12: rl.append(rc); cl.append(int(c)); vl.append(float(v))
        lhl.append(float(lo)); rhl.append(float(hi)); rc += 1

    for t in range(T_days):
        for s_id in (0, 1):
            if ub[v_y[t, s_id]] == 0.0: continue
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id and ub[v_q[t, i]] > 0]
            add_row([v_q[t, i] for i in ings_s] + [v_y[t, s_id]], [c_ing[i] for i in ings_s] + [-mov_vec[s_id]], 0.0, np.inf)
            for i in ings_s: add_row([v_q[t, i], v_y[t, s_id]], [1.0, -ub[v_q[t, i]]], -np.inf, 0.0)

    for t in range(1, T_days):
        add_row([v_alpha[t], v_alpha[t - 1]], [1.0, -1.0], -np.inf, 0.0)

    for t in range(T_days):
        for i in range(n_i):
            lt = int(data["lt_vec"][i])
            if t < lt or ub[v_q[t - lt, i]] == 0.0:
                ub[v_Rt[t, i]] = 0.0
            else:
                qv = v_q[t - lt, i]; Mr = float(ub[qv])
                ub[v_Rt[t, i]] = Mr
                add_row([v_Rt[t, i], qv], [1.0, -1.0], -np.inf, 0.0)
                add_row([v_Rt[t, i], v_alpha[t - 1]], [1.0, -Mr], -np.inf, 0.0)
                add_row([v_Rt[t, i], qv, v_alpha[t - 1]], [1.0, -1.0, -Mr], -Mr, np.inf)

    for i in range(n_i):
        U_i, K = float(u_caps[i]), eff_sl[i]
        for t in range(T_days):
            rv = v_Rt[t, i]
            if is_pooled[i]:
                if t == 0:
                    pv = float(np.sum(init_cohorts[i]))
                    add_row([v_I[i][0, 0], v_ovf[0, i], rv], [1.0, 1.0, -1.0], pv, pv)
                    add_row([v_ovf[0, i], rv], [1.0, -1.0], pv - U_i, np.inf)
                else:
                    add_row([v_I[i][t, 0], v_I[i][t - 1, 0], v_x[i][t - 1, 0], v_ovf[t, i], rv], [1.0, -1.0, 1.0, 1.0, -1.0], 0.0, 0.0)
                    add_row([v_ovf[t, i], v_I[i][t - 1, 0], v_x[i][t - 1, 0], rv], [1.0, -1.0, 1.0, -1.0], -U_i, np.inf)
                ub[v_I[i][t, 0]] = U_i
                add_row([v_x[i][t, 0], v_I[i][t, 0]], [1.0, -1.0], -np.inf, 0.0)
            else:
                for r_idx in range(K - 1):
                    if t == 0:
                        iv = float(init_cohorts[i][r_idx]); lb[v_I[i][0, r_idx]] = iv; ub[v_I[i][0, r_idx]] = iv
                    else:
                        add_row([v_I[i][t, r_idx], v_I[i][t - 1, r_idx + 1], v_x[i][t - 1, r_idx + 1]], [1.0, -1.0, 1.0], 0.0, 0.0)
                inf0 = float(init_cohorts[i][K - 1]) if t == 0 else 0.0
                add_row([v_I[i][t, K - 1], v_ovf[t, i], rv], [1.0, 1.0, -1.0], inf0, inf0)
                add_row([v_I[i][t, r_idx] for r_idx in range(K)], [1.0] * K, -np.inf, U_i)
                add_row([v_ovf[t, i]] + [v_I[i][t, r_idx] for r_idx in range(K - 1)] + [rv], [1.0] + [-1.0] * (K - 1) + [-1.0], inf0 - U_i, np.inf)
                for r_idx in range(K):
                    add_row([v_x[i][t, r_idx], v_I[i][t, r_idx]], [1.0, -1.0], -np.inf, 0.0)

    # Note: s_{t,p} continuous <= d_{t,p} * alpha_{t-1} is a valid relaxation of integer sales -> guarantees True Upper Bound!
    for t in range(T_days):
        for p in range(n_p):
            dv = float(dem[t, p])
            if dv <= 1e-9: ub[v_s[t, p]] = 0.0
            elif t == 0: ub[v_s[0, p]] = dv
            else: add_row([v_s[t, p], v_alpha[t - 1]], [1.0, -dv], -np.inf, 0.0)
        for i in range(n_i):
            K = eff_sl[i]
            add_row([v_x[i][t, r_idx] for r_idx in range(K)] + [v_s[t, p] for p in range(n_p)], [1.0] * K + [-float(data["bom"][i, p]) for p in range(n_p)], 0.0, 0.0)

    # Exact cash + bank debt + wage cycle balance
    wage_set = set(wage_paydays)
    prev_wage = -1
    wage_cycle_start = {}
    for wp in sorted(wage_paydays):
        wage_cycle_start[wp] = prev_wage + 1
        prev_wage = wp

    for t in range(T_days):
        cols, vals = [v_C[t], v_u[t]], [1.0, -1.0]
        if v_B is not None:
            cols.append(v_B[t]); vals.append(-1.0)
        rh = open_cash if t == 0 else 0.0
        if t > 0:
            cols.append(v_C[t - 1]); vals.append(-1.0)
            if v_B is not None:
                cols.append(v_B[t - 1]); vals.append(1.0 + daily_r)
        for p in range(n_p):
            cols.append(v_s[t, p]); vals.append(-float(p_net[p]))
        for i in range(n_i):
            pt = int(data["pt_vec"][i])
            rec_d = t if pt == 0 else t - pt
            if rec_d >= 0:
                cols.append(v_Rt[rec_d, i]); vals.append(float(c_ing[i]))
        wb_m = 0.0
        if t in wage_set:
            st_c = wage_cycle_start[t]
            if st_c == 0:
                rh -= accrued_open * w_daily
                wb_m += accrued_open * w_daily
            for tw in range(st_c, t + 1):
                wb_m += w_daily
                if tw == 0: rh -= w_daily
                else: cols.append(v_alpha[tw - 1]); vals.append(w_daily)
        rh -= float(true_fix[t])
        add_row(cols, vals, rh, rh)
        Mt = float(true_fix[t] + wb_m + max_cod + max_ap + cred_lim * daily_r + 2.0)
        ub[v_u[t]] = Mt
        add_row([v_u[t], v_alpha[t]], [1.0, Mt], -np.inf, Mt)

    # Terminal EDF valuation (zeroed if halted by end of T_days-1!)
    for i in range(n_i):
        U_i, mu_i = float(u_caps[i]), float(data["mu_ing"][i])
        if is_pooled[i]:
            add_row([v_val[i][0], v_I[i][T_days - 1, 0], v_x[i][T_days - 1, 0]], [1.0, -1.0, 1.0], -np.inf, 0.0)
            cap_r = min(U_i, max(1.0, float(data["sl_ing"][i] - T_days)) * mu_i)
            add_row([v_val[i][0], v_alpha[T_days - 1]], [1.0, -cap_r], -np.inf, 0.0)
        else:
            K = eff_sl[i]
            for rr in range(1, K):
                vv = v_val[i][rr - 1]
                add_row([vv, v_I[i][T_days - 1, rr], v_x[i][T_days - 1, rr]], [1.0, -1.0, 1.0], -np.inf, 0.0)
                add_row([v_val[i][k - 1] for k in range(1, rr + 1)] + [v_alpha[T_days - 1]], [1.0] * rr + [-(rr * mu_i)], -np.inf, 0.0)

    # Objective: MAX Delta_NW_T = NW_T - NW_0 (minimizing -NW_T)
    c_obj = np.zeros(nv)
    c_obj[v_C[T_days - 1]] -= 1.0
    if v_B is not None:
        c_obj[v_B[T_days - 1]] += 1.0
    c_obj[v_u] += 1.0
    # Deduct accrued worked shift wages after the last wage payday inside [0..T_days-1]
    start_tail_w = (max(wage_paydays) + 1) if wage_paydays else 0
    const_deduct = (accrued_open * w_daily) if not wage_paydays else 0.0
    for tw in range(start_tail_w, T_days):
        if tw == 0:
            const_deduct += w_daily
        else:
            c_obj[v_alpha[tw - 1]] += w_daily
    for i in range(n_i):
        ci = float(c_ing[i])
        c_obj[v_val[i]] -= ci
        pt = int(data["pt_vec"][i])
        if pt > 0:
            for t in range(max(0, T_days - pt), T_days):
                c_obj[v_Rt[t, i]] += ci

    A = sparse.csc_matrix((vl, (rl, cl)), shape=(rc, nv))
    res = milp(c=c_obj, integrality=integ, bounds=Bounds(lb, ub), constraints=LinearConstraint(A, lhl, rhl),
               options={"mip_rel_gap": 1e-4, "time_limit": time_limit})

    primal_nw_T = (-float(res.fun) - const_deduct) if res.x is not None else -np.inf
    primal_dnw_vnd = (primal_nw_T - nw_0_scaled) / SCALE
    # Exact HiGHS Dual Bound (since we minimized -NW_T, dual lower bound on res.fun <= true optimal -NW_T):
    mip_gap = float(getattr(res, "mip_gap", 0.0)) if getattr(res, "mip_gap", None) is not None else 0.0
    dual_fun_lb = float(res.fun) - mip_gap * max(1.0, abs(float(res.fun)))
    best_dual_dnw_vnd = ((-dual_fun_lb - const_deduct) - nw_0_scaled) / SCALE

    return {
        "business_id": data["business_id"],
        "status": int(res.status),
        "survived": bool(res.x is not None and res.x[v_alpha[T_days - 1]] >= 0.5),
        "primal_delta_nw_vnd": round(primal_dnw_vnd, 2),
        "best_dual_bound_delta_nw_vnd": round(best_dual_dnw_vnd, 2),
        "mip_gap_pct": round(mip_gap * 100.0, 4),
        "ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }
