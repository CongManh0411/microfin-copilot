"""Fair, Strong, Dev-Tunable Classical & Heuristic Baseline Policies for MicroFin V9.

Every baseline obeys the exact same causal information set, supplier ordering schedule, raw capacity U_i,
and MOV_s as the MILP, and exposes explicit hyperparameters to be tuned fairly on Dev (101..105):
  1. BaseStock_Seasonal_Safety: Day-of-week-aware periodic-review (R, S) base-stock with tunable buffer (days or z*sigma),
     lookback window, and MOV rule.
  2. Fair_Proportional_Cut: Budget-preserving integer proportional cash rationing over BaseStock_Seasonal_Safety
     (fixes V8.1 np.floor truncation bias by allocating remaining integer units greedily by margin-per-VND within budget).
  3. CashCapped_Newsvendor: Multi-period critical-fractile Newsvendor mapped through BOM with tunable cash cap & lookback.
"""
from __future__ import annotations

import numpy as np
from .data_loader import extract_causal_calendar


def _causal_dow_ingredient_forecast(data: dict, current_date_idx: int, lookback_days: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Return causal day-of-week expected ingredient demand (horizon, n_i) and daily std (n_i,) using strictly [:current_date_idx]."""
    hist = data["all_dem"][max(0, current_date_idx - lookback_days) : current_date_idx]
    ing_hist = hist @ data["bom"].T  # (T_rec, n_i)
    T_rec, n_i = ing_hist.shape
    global_mu = ing_hist.mean(axis=0)
    # Day-of-week index modulo 7 aligned to global timeline
    start_idx = max(0, current_date_idx - lookback_days)
    dows = np.arange(start_idx, current_date_idx) % 7
    dow_mu = np.zeros((7, n_i), dtype=float)
    for k in range(7):
        mask = (dows == k)
        dow_mu[k] = ing_hist[mask].mean(axis=0) if np.any(mask) else global_mu

    # Recent 14-day level adaptation (captures AR(1) / seasonal slump causally!)
    rec14 = min(14, T_rec)
    rec_slice = ing_hist[T_rec - rec14 : T_rec]
    rec_exp = np.array([dow_mu[(current_date_idx - rec14 + j) % 7] for j in range(rec14)]).mean(axis=0)
    lvl = np.clip(rec_slice.mean(axis=0) / np.maximum(1e-6, rec_exp), 0.55, 1.45)

    fut_mu = np.array([dow_mu[(current_date_idx + tau) % 7] * lvl for tau in range(horizon)], dtype=float)
    resid = ing_hist - np.array([dow_mu[(start_idx + j) % 7] for j in range(T_rec)])
    sd_i = resid.std(axis=0, ddof=1) if T_rec > 2 else np.zeros(n_i)
    return fut_mu, sd_i


def _enforce_mov_fair(
    data: dict, q: np.ndarray, s_id: int, cohorts: list[np.ndarray], pipeline: dict, t_rel: int,
    mu_i: np.ndarray, sd_i: np.ndarray, mov_rule: str = "always_topup",
) -> None:
    """Enforce supplier MOV_s cleanly without exceeding physical U_i or shelf-life absorption."""
    n_i = len(data["i_ids"])
    c_ing = data["c_ing"]
    mov_s = float(data["mov_vec"][s_id])
    ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
    spend_s = float(sum(c_ing[i] * q[i] for i in ings_s))
    if spend_s <= 0.0 or spend_s >= mov_s:
        return

    if mov_rule == "urgent_only":
        need_urg = False
        for i in ings_s:
            lt = int(data["lt_vec"][i])
            inv_pos = float(np.sum(cohorts[i])) + sum(float(qty) for (at, ii), qty in pipeline.items() if ii == i and at > t_rel)
            if inv_pos < (lt + 1.0) * mu_i[i]:
                need_urg = True
                break
        if not need_urg:
            for i in ings_s:
                q[i] = 0
            return

    # Top up longest-shelf-life items first up to MOV within physical room & shelf-life cap
    for i in sorted(ings_s, key=lambda idx: (-int(data["sl_ing"][idx]), float(c_ing[idx]))):
        lt, sl, U_i = int(data["lt_vec"][i]), int(data["sl_ing"][i]), float(data["u_caps"][i])
        on_h = float(np.sum(cohorts[i]))
        in_tr = sum(float(qty) for (at, ii), qty in pipeline.items() if ii == i and at > t_rel)
        est_arr = max(0.0, on_h - lt * mu_i[i]) + in_tr
        cap_room = max(0, int(np.floor(min(U_i - est_arr, max(1.0, sl - 0.5) * mu_i[i] + 1.5 * sd_i[i] * np.sqrt(sl)) + 1e-6)))
        if cap_room > q[i] and spend_s < mov_s:
            need_u = int(np.ceil((mov_s - spend_s) / max(1e-6, float(c_ing[i]))))
            add_u = min(cap_room - int(q[i]), need_u)
            q[i] += add_u
            spend_s += add_u * float(c_ing[i])
    if spend_s < mov_s:
        for i in ings_s:
            q[i] = 0


def make_basestock_seasonal_policy(
    lookback_days: int = 56,
    buffer_mode: str = "days",
    buffer_val: float = 1.5,
    mov_rule: str = "always_topup",
):
    """Factory for Day-of-Week-Aware Base-Stock policy with tunable buffer ('days' or 'z')."""
    def policy_fn(data: dict, st: dict) -> np.ndarray:
        n_i = len(data["i_ids"])
        q = np.zeros(n_i, dtype=int)
        t_rel = int(st["t_rel"])
        cur_idx = int(st["current_date_idx"])
        cohorts = st["cohorts"]
        pipeline = st["pipeline"]
        dry_step, per_step = int(data["dry_step"]), int(data["per_step"])

        max_cov = max(int(np.max(data["lt_vec"])) + max(dry_step, per_step) + 4, 10)
        fut_mu, sd_i = _causal_dow_ingredient_forecast(data, cur_idx, lookback_days, max_cov)
        mu_mean = fut_mu[:7].mean(axis=0)

        for s_id in (0, 1):
            if s_id not in st["allowed_suppliers_today"]:
                continue
            step_s = dry_step if s_id == 0 else per_step
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
            for i in ings_s:
                lt, sl, U_i = int(data["lt_vec"][i]), int(data["sl_ing"][i]), float(data["u_caps"][i])
                on_h = float(np.sum(cohorts[i]))
                in_tr = sum(float(qty) for (at, ii), qty in pipeline.items() if ii == i and at > t_rel)
                inv_pos = on_h + in_tr

                cov = lt + step_s
                base_need = float(fut_mu[:cov, i].sum())
                if buffer_mode == "days":
                    # Cap extra buffer days smoothly for very short shelf life (e.g. SL=3) to avoid rotting
                    eff_buf_d = min(buffer_val, max(0.25, float(sl) - float(step_s) - 0.25))
                    safety = eff_buf_d * float(mu_mean[i])
                else:
                    safety = float(buffer_val) * float(sd_i[i]) * np.sqrt(float(cov))
                target_pos = base_need + safety
                raw_ord = max(0, int(np.ceil(target_pos - inv_pos)))

                est_arr = max(0.0, on_h - float(fut_mu[:lt, i].sum())) + in_tr
                max_no_ovf = max(0, int(np.floor(U_i - est_arr + 1e-6)))
                max_no_rot = max(0, int(np.ceil(float(fut_mu[lt : lt + sl, i].sum()) + 1.0 * float(sd_i[i]) * np.sqrt(float(sl))))) if sl <= 14 else max_no_ovf
                q[i] = min(raw_ord, max_no_ovf, max_no_rot)

            _enforce_mov_fair(data, q, s_id, cohorts, pipeline, t_rel, mu_mean, sd_i, mov_rule=mov_rule)
        return q
    return policy_fn


def make_fair_proportional_cut_policy(
    base_policy_fn,
    lookahead_days: int = 7,
    margin_conservatism: float = 0.85,
    protect_cod_min_days: float = 1.5,
):
    """Budget-preserving Proportional Cut over a Dev-tuned BaseStock policy.
    Uses integer greedy remainder allocation (eliminating V8.1 np.floor truncation loss) and respects MOV_s.
    """
    def policy_fn(data: dict, st: dict) -> np.ndarray:
        q = base_policy_fn(data, st).copy()
        n_i = len(data["i_ids"])
        c_ing = data["c_ing"]
        tot_spend = float(np.dot(c_ing, q))
        if tot_spend <= 0.0:
            return q

        t_rel = int(st["t_rel"])
        cur_idx = int(st["current_date_idx"])
        cash_avail = float(st["cash"]) + float(st["credit_limit_vnd"] - st["bank_debt"]) - float(st["cod_due_today"])

        fixed_vec, wage_ev = extract_causal_calendar(data, cur_idx, H=lookahead_days + 1, tail_days=0)
        w_daily = float(data["daily_shift_wage"])
        upcoming_bills = float(fixed_vec[: lookahead_days + 1].sum())
        for rel_d, _ in wage_ev:
            if 0 <= rel_d <= lookahead_days:
                upcoming_bills += 30.0 * w_daily
        for ap in st["ap_ledger"]:
            if ap["status"] == "OPEN" and t_rel <= ap["due_day"] <= t_rel + lookahead_days:
                upcoming_bills += float(ap["amount"])

        # Expected net operating margin over lookahead_days
        est_margin = lookahead_days * margin_conservatism * float(data["q25_daily_margin_vnd"])
        budget = max(0.0, cash_avail + est_margin - upcoming_bills)
        if tot_spend <= budget:
            return q

        # Only cut bills that actually mature inside lookahead_days (COD always matures inside; AP > lookahead does not!)
        cut_suppliers = [s_id for s_id in (0, 1) if (0 if s_id == 1 else int(data["pt_vec"][np.where(data["sup_idx"] == 0)[0][0]])) <= lookahead_days]
        if not cut_suppliers:
            return q

        # Protect minimal COD operating flow if cash right now covers it, cut dry AP first
        for s_id in sorted(cut_suppliers):  # 0 (dry) before 1 (perishable)
            if float(np.dot(c_ing, q)) <= budget:
                break
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
            mov_s = float(data["mov_vec"][s_id])
            sp_s = float(sum(c_ing[i] * q[i] for i in ings_s))
            if sp_s <= 0.0:
                continue
            rem_other = float(np.dot(c_ing, q)) - sp_s
            allow_s = max(0.0, budget - rem_other)
            if s_id == 1 and protect_cod_min_days > 0:
                min_cod_need = protect_cod_min_days * sum(float(data["mu_ing"][i]) * float(c_ing[i]) for i in ings_s)
                if cash_avail >= max(mov_s, min_cod_need):
                    allow_s = max(allow_s, min(sp_s, max(mov_s, min_cod_need)))
            if allow_s < mov_s:
                for i in ings_s:
                    q[i] = 0
                continue
            ratio = allow_s / sp_s
            q_new = {i: int(np.floor(q[i] * ratio)) for i in ings_s}
            rem_b = allow_s - sum(c_ing[i] * q_new[i] for i in ings_s)
            # Budget-preserving greedy top-up for fractional remainders (fixes V8.1 floor rounding bias!)
            for i in sorted(ings_s, key=lambda idx: (q[idx] * ratio - q_new[idx]), reverse=True):
                while q_new[i] < q[i] and rem_b + 1e-6 >= c_ing[i]:
                    q_new[i] += 1
                    rem_b -= float(c_ing[i])
            if sum(c_ing[i] * q_new[i] for i in ings_s) < mov_s:
                for i in ings_s:
                    q[i] = 0
            else:
                for i in ings_s:
                    q[i] = q_new[i]
        return q
    return policy_fn


def make_cashcapped_newsvendor_policy(
    lookback_days: int = 56,
    fractile_scale: float = 0.90,
    use_cash_cap: bool = True,
    lookahead_days: int = 7,
):
    """Multi-period empirical-quantile Newsvendor mapped through BOM with optional cash cap."""
    def policy_fn(data: dict, st: dict) -> np.ndarray:
        n_i, n_p = data["bom"].shape
        q = np.zeros(n_i, dtype=int)
        t_rel = int(st["t_rel"])
        cur_idx = int(st["current_date_idx"])
        cohorts, pipeline = st["cohorts"], st["pipeline"]
        dry_step, per_step = int(data["dry_step"]), int(data["per_step"])

        hist = data["all_dem"][max(0, cur_idx - lookback_days) : cur_idx]
        ing_hist = hist @ data["bom"].T
        # Compute product-weighted critical fractile per ingredient: cu / (cu + co)
        p_net, c_ing = data["p_net"], data["c_ing"]
        bom = data["bom"]
        prod_margins = np.maximum(1.0, p_net - (bom.T @ c_ing))
        max_cov = max(int(np.max(data["lt_vec"])) + max(dry_step, per_step) + 2, 8)
        fut_mu, sd_i = _causal_dow_ingredient_forecast(data, cur_idx, lookback_days, max_cov)
        mu_mean = fut_mu[:7].mean(axis=0)

        for s_id in (0, 1):
            if s_id not in st["allowed_suppliers_today"]:
                continue
            step_s = dry_step if s_id == 0 else per_step
            ings_s = [i for i in range(n_i) if data["sup_idx"][i] == s_id]
            for i in ings_s:
                lt, sl, U_i = int(data["lt_vec"][i]), int(data["sl_ing"][i]), float(data["u_caps"][i])
                cov = lt + step_s
                # Underage cost = weighted margin per unit of ingredient i; overage cost = unit cost (higher if perishable)
                used_by = np.where(bom[i, :] > 0)[0]
                cu = float(np.mean([prod_margins[p] / bom[i, p] for p in used_by])) if len(used_by) > 0 else float(c_ing[i])
                co = float(c_ing[i]) * (1.0 if sl <= 7 else 0.15)
                cf = float(np.clip(fractile_scale * cu / max(1.0, cu + co), 0.50, 0.99))

                # Rolling cov-day sum empirical quantile scaled by upcoming day-of-week ratio
                if len(ing_hist) > cov + 2:
                    roll_sums = np.convolve(ing_hist[:, i], np.ones(cov), mode="valid")
                    q_emp = float(np.quantile(roll_sums, cf))
                    dow_ratio = float(fut_mu[:cov, i].sum()) / max(1e-6, cov * float(ing_hist[:, i].mean()))
                    target_pos = q_emp * np.clip(dow_ratio, 0.7, 1.35)
                else:
                    target_pos = float(fut_mu[:cov, i].sum())

                on_h = float(np.sum(cohorts[i]))
                in_tr = sum(float(qty) for (at, ii), qty in pipeline.items() if ii == i and at > t_rel)
                raw_ord = max(0, int(np.ceil(target_pos - (on_h + in_tr))))
                est_arr = max(0.0, on_h - float(fut_mu[:lt, i].sum())) + in_tr
                max_no_ovf = max(0, int(np.floor(U_i - est_arr + 1e-6)))
                max_no_rot = max(0, int(np.ceil(float(fut_mu[lt : lt + sl, i].sum()) + 1.2 * float(sd_i[i]) * np.sqrt(float(sl))))) if sl <= 14 else max_no_ovf
                q[i] = min(raw_ord, max_no_ovf, max_no_rot)

            _enforce_mov_fair(data, q, s_id, cohorts, pipeline, t_rel, mu_mean, sd_i, mov_rule="always_topup")

        if not use_cash_cap:
            return q
        # Apply fair proportional budget cap
        cap_wrapper = make_fair_proportional_cut_policy(lambda _d, _s: q, lookahead_days=lookahead_days)
        return cap_wrapper(data, st)
    return policy_fn
