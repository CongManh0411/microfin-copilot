"""Unified 70-Day Exact Accounting Ledger & Closed-Loop Simulator for MicroFin V9.

Guarantees 100% accounting conservation (< 1e-6 VND) across ALL four laws on every single run:
  1. Physical & Value Inventory Conservation (Init + Delivered == EndSurviving + Consumed + Expired + Overflow)
  2. Cash & Revolving Bank Debt Conservation (OpenCash + NetSales + NetBankBorrow == EndCash + PaidCOD + PaidAP + PaidFixed + PaidWages + PaidInterest)
  3. Accounts Payable (AP) Conservation (TotalAPInvoiced == PaidAPCash + DefaultedAP + EndingOpenAP_T)
  4. Accrual P&L == Balance-Sheet Delta_NW_T Reconciliation
"""
from __future__ import annotations

import hashlib
import time
from typing import Callable
import numpy as np
import pandas as pd

from .data_loader import extract_causal_calendar


def edf_absorbable_qty(cohorts_vec: np.ndarray, daily_mu: float, halted: bool) -> float:
    """Exact EDF Polymatroid post-horizon absorbable inventory before expiry."""
    if halted:
        return 0.0
    absorbed = 0.0
    for r_idx, qty in enumerate(cohorts_vec):
        absorbed = min(absorbed + float(qty), (r_idx + 1) * daily_mu)
    return absorbed


def build_initial_cohorts(data: dict) -> tuple[list[np.ndarray], np.ndarray]:
    """Identical deterministic opening inventory across all policies for a given business."""
    n_i = len(data["i_ids"])
    cohorts: list[np.ndarray] = []
    init_qty = np.zeros(n_i, dtype=float)
    for i in range(n_i):
        sl = int(data["sl_ing"][i])
        u_i = float(data["u_caps"][i])
        arr = np.zeros(sl, dtype=float)
        if sl > 21:
            q0 = min(u_i * 0.6, round(float(data["mu_ing"][i] * 3.0), 2))
            arr[sl - 1] = q0
        else:
            q0 = min(u_i * 0.6, round(float(data["mu_ing"][i] * 1.5), 2))
            arr[min(sl - 1, max(1, sl // 2))] = q0
        cohorts.append(arr)
        init_qty[i] = q0
    return cohorts, init_qty


def compute_initial_accrued_wage_days(data: dict, start_date_idx: int) -> int:
    """Compute exact days already worked in the current 30-day wage cycle before start_date_idx."""
    _, init_wage_ev = extract_causal_calendar(data, start_date_idx, H=32, tail_days=0)
    if not init_wage_ev:
        return 0
    # First upcoming wage payday gives pre_worked = max(0, 30 - (rel_first + 1))
    first_rel = min(rel for rel, _ in init_wage_ev)
    return max(0, 30 - (first_rel + 1))


def run_closed_loop_simulation(
    data: dict,
    policy_fn: Callable,
    policy_name: str,
    opening_cash_vnd: float,
    T_days: int = 70,
    credit_limit_vnd: float = 0.0,
    bank_annual_rate: float = 0.12,
    return_daily_df: bool = False,
) -> tuple[dict, pd.DataFrame | None]:
    """Run T_days closed-loop simulation starting at `data['train_end_idx']`."""
    t0_wall = time.perf_counter()
    start_date_idx = int(data["train_end_idx"])
    n_i, n_p = data["bom"].shape
    c_ing, p_net, u_caps = data["c_ing"], data["p_net"], data["u_caps"]
    dry_step, per_step = int(data["dry_step"]), int(data["per_step"])
    w_daily = float(data["daily_shift_wage"])
    daily_bank_r = float(bank_annual_rate) / 365.0

    accrued_wage_days_open = compute_initial_accrued_wage_days(data, start_date_idx)
    accrued_wage_days = int(accrued_wage_days_open)
    cohorts, init_inv_qty = build_initial_cohorts(data)

    cash = float(opening_cash_vnd)
    bank_debt = 0.0
    pipeline: dict[tuple[int, int], float] = {}
    ap_ledger: list[dict] = []

    halted = False
    halt_day: int | None = None
    unpaid_default_liab = 0.0
    min_cash_seen = cash
    max_debt_seen = 0.0

    unit_margins = p_net - (data["bom"].T @ c_ing)
    prod_priority = np.argsort(-unit_margins)

    # Pre-extract true contractual obligations over [0 .. T_days - 1] (O(T) dict lookup)
    true_fixed_non_wage = np.zeros(T_days, dtype=float)
    true_wage_paydays: set[int] = set()
    fob_by_due = data["fob_by_due"]
    for t_rel in range(T_days):
        d_str = data["all_dates"][start_date_idx + t_rel]
        for otype, amt, _kd in fob_by_due.get(d_str, ()):
            if otype == "wages":
                true_wage_paydays.add(t_rel)
            else:
                true_fixed_non_wage[t_rel] += amt

    # Conservation accumulators
    tot_deliv_qty = np.zeros(n_i, dtype=float)
    tot_cons_qty = np.zeros(n_i, dtype=float)
    tot_exp_qty = np.zeros(n_i, dtype=float)
    tot_ovf_qty = np.zeros(n_i, dtype=float)

    tot_rev_net = 0.0
    tot_cod_paid = 0.0
    tot_ap_invoiced = 0.0
    tot_ap_paid = 0.0
    tot_ap_defaulted = 0.0
    tot_contract_fixed_incurred = 0.0
    tot_contract_fixed_paid = 0.0
    tot_worked_wages_incurred = 0.0
    tot_wages_paid = 0.0
    tot_int_incurred = 0.0
    tot_int_paid = 0.0
    tot_net_borrow = 0.0

    total_sold_u = 0
    total_dem_u = int(np.sum(data["all_dem"][start_date_idx : start_date_idx + T_days]))
    daily_rows = [] if return_daily_df else None

    # MILP solver diagnostic accumulators (logged on every trajectory!)
    n_milp_calls = 0
    n_milp_optimal = 0
    n_milp_non_optimal = 0
    n_node_limit_hits = 0
    mip_gaps_pct: list[float] = []
    mip_nodes_list: list[int] = []
    q_history = np.zeros((T_days, n_i), dtype=np.int64)

    for t in range(T_days):
        cur_date_idx = start_date_idx + t
        cash_open_t = cash
        debt_open_t = bank_debt

        # Step 2: Scheduled receipts & physical overflow (paid in full)
        cod_due_t = 0.0
        for i in range(n_i):
            r_qty = float(pipeline.pop((t, i), 0.0))
            if r_qty <= 0.0:
                continue
            tot_deliv_qty[i] += r_qty
            pre_i = float(np.sum(cohorts[i]))
            ovf_i = max(0.0, pre_i + r_qty - float(u_caps[i]))
            tot_ovf_qty[i] += ovf_i
            kept_i = r_qty - ovf_i
            if kept_i > 1e-12:
                cohorts[i][-1] += kept_i
            inv_amt = r_qty * float(c_ing[i])
            pt = int(data["pt_vec"][i])
            if pt == 0:
                cod_due_t += inv_amt
            else:
                tot_ap_invoiced += inv_amt
                ap_ledger.append({"rec_day": t, "due_day": t + pt, "amount": inv_amt, "status": "OPEN"})

        # Step 3: Policy order decision BEFORE observing today's actual demand
        allowed_sup_today = set()
        if t % dry_step == 0:
            allowed_sup_today.add(0)
        if t % per_step == 0:
            allowed_sup_today.add(1)

        q_t = np.zeros(n_i, dtype=int)
        if not halted and allowed_sup_today:
            state_snap = {
                "t_rel": t,
                "current_date_idx": cur_date_idx,
                "cash": cash,
                "bank_debt": bank_debt,
                "credit_limit_vnd": credit_limit_vnd,
                "bank_annual_rate": bank_annual_rate,
                "cod_due_today": cod_due_t,
                "cohorts": [c.copy() for c in cohorts],
                "pipeline": dict(pipeline),
                "ap_ledger": ap_ledger,
                "accrued_wage_days": accrued_wage_days,
                "allowed_suppliers_today": allowed_sup_today,
            }
            raw_out = policy_fn(data, state_snap)
            if isinstance(raw_out, dict):
                q_t = np.asarray(raw_out["q0"], dtype=int)
                n_milp_calls += 1
                st_code = int(raw_out.get("status", -1))
                if st_code == 0:
                    n_milp_optimal += 1
                else:
                    n_milp_non_optimal += 1
                    if st_code == 1:
                        n_node_limit_hits += 1
                g_val = float(raw_out.get("mip_gap", float("nan")))
                if np.isfinite(g_val):
                    mip_gaps_pct.append(100.0 * g_val)
                mip_nodes_list.append(int(raw_out.get("mip_node_count", 0)))
            else:
                q_t = np.asarray(raw_out, dtype=int)
            q_history[t, :] = q_t
            for s_id in (0, 1):
                ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
                sp_s = float(sum(c_ing[i] * q_t[i] for i in ings_s))
                if s_id not in allowed_sup_today:
                    assert sp_s == 0.0, f"Day {t}: Policy {policy_name} ordered from closed supplier {s_id}!"
                elif sp_s > 0.0:
                    assert sp_s + 1e-3 >= float(data["mov_vec"][s_id]), (
                        f"Day {t}: Policy {policy_name} violated MOV on supplier {s_id}: {sp_s} < {data['mov_vec'][s_id]}"
                    )
            for i in range(n_i):
                if q_t[i] > 0:
                    arr_d = t + int(data["lt_vec"][i])
                    pipeline[(arr_d, i)] = pipeline.get((arr_d, i), 0.0) + float(q_t[i])

        # Step 4: Realized demand & strict FEFO deduction
        actual_dem_t = data["all_dem"][cur_date_idx]
        sold_p = np.zeros(n_p, dtype=float)
        if not halted:
            avail_ing = np.array([float(np.sum(cohorts[i])) for i in range(n_i)], dtype=float)
            for p in prod_priority:
                d_p = float(actual_dem_t[p])
                if d_p <= 0:
                    continue
                max_b = d_p
                for i in range(n_i):
                    req = float(data["bom"][i, p])
                    if req > 0:
                        max_b = min(max_b, np.floor(avail_ing[i] / req + 1e-9))
                s_p = float(max(0, int(max_b)))
                sold_p[p] = s_p
                if s_p > 0:
                    avail_ing -= data["bom"][:, p] * s_p

            use_ing = data["bom"] @ sold_p
            for i in range(n_i):
                rem_need = float(use_ing[i])
                tot_cons_qty[i] += rem_need
                for r_idx in range(len(cohorts[i])):
                    if rem_need <= 1e-12:
                        break
                    tk = min(float(cohorts[i][r_idx]), rem_need)
                    cohorts[i][r_idx] -= tk
                    rem_need -= tk
                    if cohorts[i][r_idx] < 1e-12:
                        cohorts[i][r_idx] = 0.0
                assert rem_need < 1e-8, f"Day {t} FEFO mismatch on item {i}: {rem_need}"

        cash_in_t = float(np.dot(sold_p, p_net))
        tot_rev_net += cash_in_t
        total_sold_u += int(np.sum(sold_p))

        # Step 5: Mandatory bills, interest, revolving credit line & solvency check
        int_due_t = debt_open_t * daily_bank_r
        tot_int_incurred += int_due_t

        contract_fixed_t = float(true_fixed_non_wage[t])
        tot_contract_fixed_incurred += contract_fixed_t

        if not halted:
            accrued_wage_days += 1
            tot_worked_wages_incurred += w_daily

        wages_due_t = (accrued_wage_days * w_daily) if (t in true_wage_paydays and not halted) else 0.0
        maturing_aps = [ap for ap in ap_ledger if ap["due_day"] == t and ap["status"] == "OPEN"]
        ap_due_t = float(sum(ap["amount"] for ap in maturing_aps))

        mandatory_due_t = int_due_t + cod_due_t + ap_due_t + contract_fixed_t + wages_due_t
        avail_liq = cash_open_t + cash_in_t + (credit_limit_vnd - debt_open_t)

        int_paid_t = cod_paid_t = ap_paid_t = fix_paid_t = wage_paid_t = 0.0

        if not halted:
            if avail_liq + 1e-6 >= mandatory_due_t:
                int_paid_t, cod_paid_t, ap_paid_t, fix_paid_t, wage_paid_t = (
                    int_due_t, cod_due_t, ap_due_t, contract_fixed_t, wages_due_t
                )
                for ap in maturing_aps:
                    ap["status"] = "PAID_CASH"
                if t in true_wage_paydays:
                    accrued_wage_days = 0
                net_after = cash_open_t + cash_in_t - mandatory_due_t
                if net_after >= 0.0:
                    repay = min(debt_open_t, net_after)
                    bank_debt = max(0.0, debt_open_t - repay)
                    cash = max(0.0, net_after - repay)
                else:
                    bank_debt = debt_open_t + (-net_after)
                    cash = 0.0
            else:
                halted, halt_day = True, t
                pool = cash_open_t + cash_in_t + (credit_limit_vnd - debt_open_t)
                bank_debt = float(credit_limit_vnd)
                cash = 0.0

                int_paid_t = min(pool, int_due_t); pool -= int_paid_t
                cod_paid_t = min(pool, cod_due_t); pool -= cod_paid_t
                ap_paid_t = min(pool, ap_due_t); pool -= ap_paid_t
                fix_paid_t = min(pool, contract_fixed_t); pool -= fix_paid_t
                wage_paid_t = min(pool, wages_due_t); pool -= wage_paid_t

                ap_unpaid_now = ap_due_t - ap_paid_t
                for ap in maturing_aps:
                    ap["status"] = "DEFAULTED"
                tot_ap_defaulted += ap_unpaid_now

                unpaid_wages_now = accrued_wage_days * w_daily - wage_paid_t
                accrued_wage_days = 0

                unpaid_default_liab += (
                    (int_due_t - int_paid_t)
                    + (cod_due_t - cod_paid_t)
                    + ap_unpaid_now
                    + (contract_fixed_t - fix_paid_t)
                    + unpaid_wages_now
                )
                pipeline.clear()
        else:
            for ap in maturing_aps:
                ap["status"] = "DEFAULTED"
            tot_ap_defaulted += ap_due_t
            unpaid_default_liab += int_due_t + contract_fixed_t + ap_due_t

        net_borrow_t = bank_debt - debt_open_t
        tot_net_borrow += net_borrow_t
        tot_int_paid += int_paid_t
        tot_cod_paid += cod_paid_t
        tot_ap_paid += ap_paid_t
        tot_contract_fixed_paid += fix_paid_t
        tot_wages_paid += wage_paid_t
        min_cash_seen = min(min_cash_seen, cash)
        max_debt_seen = max(max_debt_seen, bank_debt)

        lhs_c = cash_open_t + cash_in_t + net_borrow_t
        rhs_c = cash + int_paid_t + cod_paid_t + ap_paid_t + fix_paid_t + wage_paid_t
        assert abs(lhs_c - rhs_c) < 1e-6, f"Day {t} daily cash mismatch: {lhs_c} != {rhs_c}"

        # Step 6: Age cohorts overnight
        for i in range(n_i):
            tot_exp_qty[i] += float(cohorts[i][0])
            if len(cohorts[i]) > 1:
                cohorts[i][:-1] = cohorts[i][1:]
            cohorts[i][-1] = 0.0

        if daily_rows is not None:
            daily_rows.append({
                "Day": t, "Date": data["all_dates"][cur_date_idx],
                "Ord_Dry_k": int(round(sum(c_ing[i] * q_t[i] for i in range(n_i) if data["sup_idx"][i] == 0) / 1e3)),
                "Ord_Per_k": int(round(sum(c_ing[i] * q_t[i] for i in range(n_i) if data["sup_idx"][i] == 1) / 1e3)),
                "Sold_U": int(np.sum(sold_p)), "EndCash_k": int(round(cash / 1e3)),
                "BankDebt_k": int(round(bank_debt / 1e3)), "State": "HALT" if halted else "OK",
            })

    # ======================== MORNING OF DAY T SETTLEMENT & 4 CONSERVATION ASSERTIONS ========================
    end_inv_qty = np.array([float(np.sum(cohorts[i])) for i in range(n_i)], dtype=float)
    err_inv_sku = float(np.max(np.abs((init_inv_qty + tot_deliv_qty) - (end_inv_qty + tot_cons_qty + tot_exp_qty + tot_ovf_qty))))
    init_inv_vnd = float(np.dot(init_inv_qty, c_ing))
    purch_vnd = float(np.dot(tot_deliv_qty, c_ing))
    raw_end_inv_vnd = float(np.dot(end_inv_qty, c_ing))
    cogs_vnd = float(np.dot(tot_cons_qty, c_ing))
    waste_vnd = float(np.dot(tot_exp_qty + tot_ovf_qty, c_ing))
    err_inv_vnd = abs((init_inv_vnd + purch_vnd) - (raw_end_inv_vnd + cogs_vnd + waste_vnd))

    err_cash_vnd = abs(
        (opening_cash_vnd + tot_rev_net + tot_net_borrow)
        - (cash + tot_int_paid + tot_cod_paid + tot_ap_paid + tot_contract_fixed_paid + tot_wages_paid)
    )
    open_ap_T = float(sum(ap["amount"] for ap in ap_ledger if ap["status"] == "OPEN"))
    err_ap_vnd = abs(tot_ap_invoiced - (tot_ap_paid + tot_ap_defaulted + open_ap_T))

    valued_inv_T = sum(edf_absorbable_qty(cohorts[i], float(data["mu_ing"][i]), halted) * float(c_ing[i]) for i in range(n_i))
    terminal_writedown_vnd = raw_end_inv_vnd - valued_inv_T
    open_accrued_wages_0 = accrued_wage_days_open * w_daily
    end_accrued_wages_T = accrued_wage_days * w_daily

    nw_0 = opening_cash_vnd + init_inv_vnd - open_accrued_wages_0
    nw_T = cash + valued_inv_T - open_ap_T - bank_debt - end_accrued_wages_T - unpaid_default_liab
    delta_nw_bs = nw_T - nw_0
    delta_nw_flow = (
        tot_rev_net - cogs_vnd - waste_vnd - terminal_writedown_vnd
        - tot_contract_fixed_incurred - tot_worked_wages_incurred - tot_int_incurred
    )
    err_nw_reconcile = abs(delta_nw_bs - delta_nw_flow)

    max_err = max(err_inv_sku, err_inv_vnd, err_cash_vnd, err_ap_vnd, err_nw_reconcile)
    assert max_err < 1e-5, (
        f"Conservation failure ({policy_name} on {data['business_id']}): inv_sku={err_inv_sku}, inv_vnd={err_inv_vnd}, "
        f"cash={err_cash_vnd}, ap={err_ap_vnd}, nw={err_nw_reconcile}"
    )

    f_month = float(data["monthly_fixed_total"])
    q_hash = hashlib.sha256(q_history.tobytes()).hexdigest()[:16]
    summary = {
        "business_id": data["business_id"],
        "business_type": data["business_type"],
        "policy": policy_name,
        "T_days": T_days,
        "open_cash_vnd": round(opening_cash_vnd, 0),
        "survived": not halted,
        "halt_day": halt_day,
        "fill_rate_pct": round(100.0 * total_sold_u / max(1, total_dem_u), 2),
        "waste_vnd": round(waste_vnd + terminal_writedown_vnd, 0),
        "interest_vnd": round(tot_int_incurred, 0),
        "end_cash_vnd": round(cash, 0),
        "open_ap_T_vnd": round(open_ap_T, 0),
        "unpaid_def_vnd": round(unpaid_default_liab, 0),
        "nw_0_vnd": round(nw_0, 0),
        "nw_T_vnd": round(nw_T, 0),
        "delta_nw_vnd": round(delta_nw_bs, 2),
        "delta_nw_pct_fmonth": round(100.0 * delta_nw_bs / max(1.0, f_month), 4),
        "max_cons_err_vnd": round(max_err, 9),
        "n_milp_calls": n_milp_calls,
        "n_milp_optimal": n_milp_optimal,
        "n_milp_non_optimal": n_milp_non_optimal,
        "n_node_limit_hits": n_node_limit_hits,
        "max_mip_gap_pct": round(max(mip_gaps_pct), 6) if mip_gaps_pct else 0.0,
        "mean_mip_gap_pct": round(float(np.mean(mip_gaps_pct)), 6) if mip_gaps_pct else 0.0,
        "total_mip_nodes": int(sum(mip_nodes_list)),
        "max_mip_nodes": int(max(mip_nodes_list)) if mip_nodes_list else 0,
        "q_hash": q_hash,
        "wall_s": round(time.perf_counter() - t0_wall, 3),
    }
    return summary, (pd.DataFrame(daily_rows) if daily_rows is not None else None)
