"""Data Loader for MicroFin V9 Clean Benchmark (N = 120 businesses, Dev / Val / Locked Holdout).

Enforces strict Holdout isolation (`allow_holdout=False` by default) and supports:
  - Fixed-obligation-scaled opening cash grid: C_open_b(kappa_0) = kappa_0 * monthly_fixed_total_b
  - Factorial payment-term & lead-time overrides (for de-confounding Perishable/Dry x COD/AP)
  - Trace-driven real-demand replay from public_real_traces.json (coffee_shop, store_sales, online_retail)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
V9_DIR = ROOT / "data" / "v9_benchmark"
TAX_RATE = 0.015
TRAIN_DAYS = 260
TEST_DAYS = 70

_CACHE: dict[str, object] = {}


def load_v9_tables() -> dict:
    if "tables" not in _CACHE:
        with open(V9_DIR / "dates_330d.json", "r", encoding="utf-8") as f:
            dates = json.load(f)
        with open(V9_DIR / "SPLIT_LOCK_MANIFEST.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)
        _CACHE["tables"] = {
            "businesses": pd.read_csv(V9_DIR / "businesses.csv"),
            "products": pd.read_csv(V9_DIR / "products.csv"),
            "inventory_items": pd.read_csv(V9_DIR / "inventory_items.csv"),
            "bill_of_materials": pd.read_csv(V9_DIR / "bill_of_materials.csv"),
            "suppliers": pd.read_csv(V9_DIR / "suppliers.csv"),
            "fixed_obligations": pd.read_csv(V9_DIR / "fixed_obligations.csv"),
            "viability": pd.read_csv(V9_DIR / "viability_classification.csv"),
            "dates": dates,
            "manifest": manifest,
        }
    return _CACHE["tables"]


def load_split_demand(split: str, seed: int, allow_holdout: bool = False) -> np.ndarray:
    if split == "holdout" and not allow_holdout:
        raise PermissionError("Locked Holdout cannot be opened during Dev/Validation! Pass allow_holdout=True ONLY at Step 5.")
    key = f"dem_{split}_{seed}"
    if key not in _CACHE:
        arr = np.load(V9_DIR / split / f"demand_seed_{seed}.npz")["demand"].astype(float)
        _CACHE[key] = arr
    return _CACHE[key]


def get_type_a_business_ids(threshold: str = "group_primary_110") -> list[str]:
    tbl = load_v9_tables()["viability"]
    return tbl[tbl[threshold] == "Type_A"]["business_id"].tolist()


def get_business_instance(
    bid: str,
    split: str = "dev",
    seed: int = 101,
    allow_holdout: bool = False,
    factorial_override: dict | None = None,
    real_trace_name: str | None = None,
) -> dict:
    """Build a complete business instance for 70-day closed-loop simulation (`train = 0..259`, `test = 260..329`)."""
    tbl = load_v9_tables()
    bus_df = tbl["businesses"]
    b_idx = int(bus_df.index[bus_df["business_id"] == bid][0])
    brow = bus_df.iloc[b_idx]

    pb = tbl["products"][tbl["products"]["business_id"] == bid].sort_values("product_id").reset_index(drop=True)
    ib = tbl["inventory_items"][tbl["inventory_items"]["business_id"] == bid].sort_values("item_id").reset_index(drop=True)
    bb = tbl["bill_of_materials"][tbl["bill_of_materials"]["business_id"] == bid]
    sb = tbl["suppliers"][tbl["suppliers"]["business_id"] == bid].sort_values("supplier_id").reset_index(drop=True)
    fob_b = tbl["fixed_obligations"][tbl["fixed_obligations"]["business_id"] == bid].copy().sort_values("due_date").reset_index(drop=True)

    p_ids, i_ids = pb["product_id"].tolist(), ib["item_id"].tolist()
    bom_mat = np.zeros((len(i_ids), len(p_ids)), dtype=float)
    for _, r in bb.iterrows():
        bom_mat[i_ids.index(r["ingredient_id"]), p_ids.index(r["product_id"])] = float(r["quantity_required"])

    s_dry = sb[sb["supplier_group"] != "perishable"].iloc[0]
    s_per = sb[sb["supplier_group"] == "perishable"].iloc[0]
    sup_idx = np.array([1 if cat == "perishable" else 0 for cat in ib["item_category"]], dtype=int)

    lt_dry, pt_dry = int(s_dry["lead_time_days"]), int(s_dry["payment_terms_days"])
    lt_per, pt_per = int(s_per["lead_time_days"]), int(s_per["payment_terms_days"])
    cad_dry, cad_per = int(s_dry["order_cadence_days"]), int(s_per["order_cadence_days"])

    if factorial_override:
        lt_dry = int(factorial_override.get("lt_dry", lt_dry))
        pt_dry = int(factorial_override.get("pt_dry", pt_dry))
        lt_per = int(factorial_override.get("lt_per", lt_per))
        pt_per = int(factorial_override.get("pt_per", pt_per))

    lt_vec = np.array([lt_per if si == 1 else lt_dry for si in sup_idx], dtype=int)
    pt_vec = np.array([pt_per if si == 1 else pt_dry for si in sup_idx], dtype=int)
    mov_vec = np.array([float(s_dry["minimum_order_value"]), float(s_per["minimum_order_value"])], dtype=float)

    if real_trace_name is not None:
        with open(V9_DIR / "public_real_traces.json", "r", encoding="utf-8") as f:
            tr = json.load(f)[real_trace_name]
        mult = np.asarray(tr["multipliers"], dtype=float)
        train_len = int(tr["train_days"])
        # Project real daily total multiplier onto business's base product mix cleanly
        base_ord = float(brow["base_orders"])
        mix = pb["base_mix_prob"].values.astype(float)
        mix = mix / mix.sum()
        all_dem = np.round(np.outer(base_ord * mult, mix))
        all_dates = list(tr["dates"])
        # Shift fixed_obligations dates onto the real trace's date span!
        ts_start = pd.Timestamp(all_dates[0])
        ts_end = pd.Timestamp(all_dates[-1]) + pd.Timedelta(days=45)
        fob_rows = []
        rent_dom, wage_dom, loan_dom = int(brow["rent_due_dom"]), int(brow["wage_due_dom"]), int(brow["loan_due_dom"])
        cur_m = pd.Timestamp(year=ts_start.year, month=ts_start.month, day=1)
        seq = 1
        while cur_m <= ts_end:
            kd = (cur_m - pd.Timedelta(days=30)).strftime("%Y-%m-%d")
            y, m = cur_m.year, cur_m.month
            for ot, dom, amt in [
                ("rent", rent_dom, float(brow["monthly_rent"])),
                ("utilities", rent_dom, float(brow["monthly_utilities"])),
                ("wages", wage_dom, float(brow["monthly_wages"])),
            ]:
                fob_rows.append({"obligation_id": f"TR{seq}", "business_id": bid, "obligation_type": ot,
                                 "due_date": f"{y}-{m:02d}-{dom:02d}", "amount": amt, "known_from_date": kd})
                seq += 1
            if int(brow["has_loan"]) == 1:
                fob_rows.append({"obligation_id": f"TR{seq}", "business_id": bid, "obligation_type": "loan_repayment",
                                 "due_date": f"{y}-{m:02d}-{loan_dom:02d}", "amount": float(brow["monthly_loan"]), "known_from_date": kd})
                seq += 1
            cur_m = cur_m + pd.DateOffset(months=1)
        fob_b = pd.DataFrame(fob_rows).sort_values("due_date").reset_index(drop=True)
        train_end_idx = train_len
    else:
        dem_tensor = load_split_demand(split, seed, allow_holdout=allow_holdout)
        all_dem = dem_tensor[b_idx].copy()
        all_dates = list(tbl["dates"])
        train_end_idx = TRAIN_DAYS

    train_dem = all_dem[:train_end_idx]
    p_net = pb["selling_price"].values.astype(float) * (1.0 - TAX_RATE)
    c_ing = ib["unit_cost"].values.astype(float)
    mu_prod = train_dem.mean(axis=0)
    mu_ing = bom_mat @ mu_prod
    daily_train_margins = (train_dem @ p_net) - ((train_dem @ bom_mat.T) @ c_ing)
    q25_daily_margin_vnd = float(np.quantile(daily_train_margins, 0.25))
    # Exact causal (k+1)-day rolling cumulative margin 25th percentile for post-window horizon cover (k = 0..13)
    q25_cum_margin_vnd = np.array([
        float(np.quantile(np.convolve(daily_train_margins, np.ones(k + 1), mode="valid"), 0.25))
        for k in range(14)
    ], dtype=float)

    # Pre-index fixed obligations & extended calendar dates (O(1) lookup, eliminates pandas iterrows bottleneck!)
    fob_by_due: dict[str, list[tuple[str, float, str]]] = {}
    for dd_raw, ot_raw, amt_raw, kd_raw in zip(
        fob_b["due_date"].astype(str),
        fob_b["obligation_type"].astype(str),
        fob_b["amount"].astype(float),
        fob_b["known_from_date"].astype(str),
    ):
        fob_by_due.setdefault(dd_raw[:10], []).append((ot_raw, float(amt_raw), kd_raw[:10]))
    last_ts = pd.Timestamp(all_dates[-1])
    all_dates_ext = list(all_dates) + [(last_ts + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(1, 65)]

    return {
        "business_id": bid,
        "business_type": str(brow["business_type"]),
        "p_ids": p_ids,
        "i_ids": i_ids,
        "item_categories": ib["item_category"].tolist(),
        "p_net": p_net,
        "c_ing": c_ing,
        "sl_ing": ib["shelf_life_days"].values.astype(int),
        "u_caps": ib["storage_capacity"].values.astype(float),  # Raw physical capacity! ZERO >= 500 override!
        "bom": bom_mat,
        "sup_idx": sup_idx,
        "lt_vec": lt_vec,
        "pt_vec": pt_vec,
        "mov_vec": mov_vec,
        "dry_step": cad_dry,
        "per_step": cad_per,
        "all_dates": all_dates,
        "all_dates_ext": all_dates_ext,
        "all_dem": all_dem,
        "train_end_idx": train_end_idx,
        "mu_prod": mu_prod,
        "mu_ing": mu_ing,
        "q25_daily_margin_vnd": q25_daily_margin_vnd,
        "q25_cum_margin_vnd": q25_cum_margin_vnd,
        "fob_df": fob_b,
        "fob_by_due": fob_by_due,
        "monthly_fixed_total": float(brow["monthly_fixed_total"]),
        "monthly_rent_util": float(brow["monthly_rent"] + brow["monthly_utilities"]),
        "monthly_wages": float(brow["monthly_wages"]),
        "daily_shift_wage": float(brow["monthly_wages"]) / 30.0,
    }


def extract_causal_calendar(data: dict, current_date_idx: int, H: int, tail_days: int = 14) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Read known contractual obligations from fixed_obligations.csv causally at all_dates[current_date_idx] (O(H) dict lookup)."""
    dates_ext = data["all_dates_ext"]
    cur_date_str = dates_ext[current_date_idx]
    span = H + tail_days
    fob_by_due = data["fob_by_due"]

    fixed_non_wage = np.zeros(span, dtype=float)
    wage_events: list[tuple[int, int]] = []
    for rel in range(span):
        dd = dates_ext[current_date_idx + rel]
        evs = fob_by_due.get(dd)
        if not evs:
            continue
        for otype, amt, kd in evs:
            if kd > cur_date_str:
                continue
            if otype == "wages":
                pre_worked = max(0, 30 - (rel + 1))
                wage_events.append((rel, pre_worked))
            else:
                fixed_non_wage[rel] += amt
    return fixed_non_wage, wage_events
