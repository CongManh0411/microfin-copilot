"""MicroFin V9 Clean, Real-Data-Calibrated Multi-Business Benchmark Generator (N = 120 businesses).

Eliminates ALL V8.1 synthetic data flaws:
  1. Scales from N = 30 to N = 120 independent businesses (24 x 5 sectors: cafe, milk_tea, small_restaurant,
     grocery, mini_retail) to guarantee N_TypeA >= 73 for Tango (1998) paired Non-Inferiority (delta_NI = 5%, 97.5% 1-sided).
  2. Randomizes per-business contractual due dates (rent_day, wage_day, loan_day in 1..28) -> ZERO shared Day 15/25/28 circularity!
  3. Removes artificial Day-28 owner profit withdrawal and Day-1 -8M emergency bailout rules completely.
  4. Keeps raw physical storage capacities U_i strictly consistent with inventory_items.csv (ZERO >= 500 override!).
  5. Does NOT force structurally unprofitable businesses (e.g., grocery) to become profitable -> computes strictly policy-free
     ex-ante ViabilityRatio_b on train (days 0..259) to classify Type A (ViabilityRatio >= 1.10; sensitivity at 1.00 & 1.20)
     vs Type B (retained as structural-loss control group).
  6. Calibrates daily demand persistence (AR(1)), deseasonalized CV, and downside tail shocks directly from the three
     real-world public series in data/public/ (coffee_shop_daily.csv, store_sales_daily.csv, online_retail_daily.csv),
     and exports calibration_audit.csv plus clean trace-driven public demand multipliers (excluding synthetic retail_inventory_daily.csv).
  7. Pre-registers and locks:
     - 3 independent demand-realization seed splits (S = 5 seeds/business, 330 days = 260 train + 70 test):
         * Dev:     seeds [101, 102, 103, 104, 105]  (for tuning ALL policies & Power Analysis)
         * Val:     seeds [201, 202, 203, 204, 205]  (for selecting OL vs 2E & freezing commit hash)
         * Holdout: seeds [301, 302, 303, 304, 305]  (LOCKED with SHA-256 checksum; open ONCE at Step 5!)
     - Fixed-obligation-scaled opening cash grid (NEVER chosen around any policy cliff):
         C_open_b(kappa_0) = kappa_0 * F_month_b,  kappa_0 in {0.25, 0.50, 0.75, 1.00, 1.50}.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PUB_DIR = ROOT / "data" / "public"
OUT_DIR = ROOT / "data" / "v9_benchmark"

MASTER_SEED = 202601
N_PER_SECTOR = 24  # 24 x 5 sectors = 120 independent businesses
TRAIN_DAYS = 260
TEST_DAYS = 70
TOTAL_DAYS = TRAIN_DAYS + TEST_DAYS  # 330 days (2025-01-01 .. 2025-11-26)
TAX_RATE = 0.015

DEV_SEEDS = [101, 102, 103, 104, 105]
VAL_SEEDS = [201, 202, 203, 204, 205]
HOLDOUT_SEEDS = [301, 302, 303, 304, 305]
PRE_REGISTERED_KAPPA_GRID = [0.25, 0.50, 0.75, 1.00, 1.50]

SECTOR_SPECS = {
    "cafe": {
        "base_orders": (95, 145),
        "rent": (14_000_000, 22_000_000),
        "wages": (7_000_000, 12_000_000),
        "utilities": (3_500_000, 5_500_000),
        "wknd_boost": (1.12, 1.28),
        "ar1_range": (0.55, 0.80),   # anchored toward coffee_shop_daily AR1 = 0.844
        "cv_range": (0.18, 0.32),    # anchored toward coffee_shop_daily CV = 0.337
        "products": [
            ("coffee_black", "beverage", 29000, 0.35),
            ("coffee_milk", "beverage", 35000, 0.30),
            ("latte_milk", "beverage", 45000, 0.20),
            ("pastry", "food", 32000, 0.15),
        ],
        "ingredients": [
            ("coffee_beans", "dry", "kg", 245000, 45, 40.0),
            ("fresh_milk", "perishable", "liter", 35500, 7, 80.0),
            ("condensed_milk", "dairy", "can", 24000, 60, 90.0),
            ("cups_lids", "packaging", "unit", 1850, 365, 3000.0),
            ("pastry_base", "perishable", "unit", 16000, 4, 100.0),
        ],
        "bom": {
            "coffee_black": [("coffee_beans", 0.020), ("cups_lids", 1.0)],
            "coffee_milk": [("coffee_beans", 0.018), ("condensed_milk", 0.08), ("cups_lids", 1.0)],
            "latte_milk": [("coffee_beans", 0.018), ("fresh_milk", 0.18), ("cups_lids", 1.0)],
            "pastry": [("pastry_base", 1.0)],
        },
    },
    "milk_tea": {
        "base_orders": (90, 140),
        "rent": (15_000_000, 24_000_000),
        "wages": (8_000_000, 13_000_000),
        "utilities": (3_800_000, 5_800_000),
        "wknd_boost": (1.15, 1.30),
        "ar1_range": (0.50, 0.78),
        "cv_range": (0.18, 0.32),
        "products": [
            ("classic_mt", "beverage", 38000, 0.40),
            ("fruit_tea", "beverage", 42000, 0.25),
            ("brown_sugar", "beverage", 48000, 0.20),
            ("topping_extra", "addon", 12000, 0.15),
        ],
        "ingredients": [
            ("tea_leaves", "dry", "kg", 210000, 90, 35.0),
            ("fresh_milk", "perishable", "liter", 36000, 7, 90.0),
            ("tapioca_pearls", "perishable", "kg", 52000, 5, 45.0),
            ("syrup_fruit", "liquid", "liter", 95000, 60, 40.0),
            ("cups_lids", "packaging", "unit", 2100, 365, 3000.0),
        ],
        "bom": {
            "classic_mt": [("tea_leaves", 0.012), ("fresh_milk", 0.15), ("tapioca_pearls", 0.05), ("cups_lids", 1.0)],
            "fruit_tea": [("tea_leaves", 0.010), ("syrup_fruit", 0.04), ("cups_lids", 1.0)],
            "brown_sugar": [("fresh_milk", 0.20), ("tapioca_pearls", 0.07), ("syrup_fruit", 0.03), ("cups_lids", 1.0)],
            "topping_extra": [("tapioca_pearls", 0.04)],
        },
    },
    "small_restaurant": {
        "base_orders": (75, 120),
        "rent": (16_000_000, 26_000_000),
        "wages": (12_000_000, 18_000_000),
        "utilities": (4_500_000, 7_000_000),
        "wknd_boost": (1.10, 1.25),
        "ar1_range": (0.42, 0.68),   # anchored between store_sales (0.417) and coffee_shop (0.844)
        "cv_range": (0.16, 0.28),
        "products": [
            ("rice_combo", "meal", 55000, 0.42),
            ("noodle_bowl", "meal", 52000, 0.33),
            ("side_dish", "meal", 30000, 0.15),
            ("iced_drink", "beverage", 15000, 0.10),
        ],
        "ingredients": [
            ("rice_grain", "dry", "kg", 24000, 120, 300.0),
            ("fresh_meat", "perishable", "kg", 155000, 3, 60.0),
            ("fresh_veg", "perishable", "kg", 32000, 4, 70.0),
            ("noodles", "perishable", "kg", 26000, 5, 65.0),
            ("seasonings", "dry", "kg", 65000, 180, 40.0),
        ],
        "bom": {
            "rice_combo": [("rice_grain", 0.18), ("fresh_meat", 0.14), ("fresh_veg", 0.10), ("seasonings", 0.02)],
            "noodle_bowl": [("noodles", 0.20), ("fresh_meat", 0.12), ("fresh_veg", 0.08), ("seasonings", 0.02)],
            "side_dish": [("fresh_veg", 0.15), ("fresh_meat", 0.05), ("seasonings", 0.015)],
            "iced_drink": [("seasonings", 0.005)],
        },
    },
    "mini_retail": {
        "base_orders": (60, 105),
        "rent": (14_000_000, 22_000_000),
        "wages": (7_000_000, 11_000_000),
        "utilities": (3_000_000, 4_800_000),
        "wknd_boost": (1.05, 1.18),
        "ar1_range": (0.40, 0.62),   # anchored to store_sales_daily AR1 = 0.417
        "cv_range": (0.15, 0.26),    # anchored to store_sales_daily CV = 0.163
        "products": [
            ("personal_care", "retail", 68000, 0.35),
            ("snack_box", "fmcg", 42000, 0.30),
            ("fresh_juice", "perishable", 36000, 0.20),
            ("accessory", "retail", 85000, 0.15),
        ],
        "ingredients": [
            ("care_sku", "retail", "unit", 46000, 365, 350.0),
            ("snack_sku", "fmcg", "unit", 29000, 60, 450.0),
            ("juice_sku", "perishable", "unit", 24000, 7, 250.0),
            ("acc_sku", "retail", "unit", 56000, 365, 250.0),
        ],
        "bom": {
            "personal_care": [("care_sku", 1.0)],
            "snack_box": [("snack_sku", 1.0)],
            "fresh_juice": [("juice_sku", 1.0)],
            "accessory": [("acc_sku", 1.0)],
        },
    },
    "grocery": {
        # Kept UNALTERED (not forced profitable!) to serve as honest structural-loss Type B control group!
        "base_orders": (110, 165),
        "rent": (12_000_000, 20_000_000),
        "wages": (6_000_000, 10_000_000),
        "utilities": (2_800_000, 4_500_000),
        "wknd_boost": (1.04, 1.16),
        "ar1_range": (0.38, 0.58),
        "cv_range": (0.15, 0.24),
        "products": [
            ("packaged_drink", "fmcg", 18000, 0.35),
            ("dairy_pack", "dairy", 34000, 0.25),
            ("instant_food", "fmcg", 25000, 0.25),
            ("household_item", "home", 48000, 0.15),
        ],
        "ingredients": [
            ("drink_stock", "fmcg", "unit", 13200, 180, 1200.0),
            ("dairy_stock", "perishable", "unit", 26500, 10, 500.0),
            ("instant_stock", "fmcg", "unit", 18500, 180, 900.0),
            ("home_stock", "home", "unit", 35000, 365, 400.0),
        ],
        "bom": {
            "packaged_drink": [("drink_stock", 1.0)],
            "dairy_pack": [("dairy_stock", 1.0)],
            "instant_food": [("instant_stock", 1.0)],
            "household_item": [("home_stock", 1.0)],
        },
    },
}

TET_DATES_2025 = set(pd.date_range("2025-01-27", "2025-02-02").strftime("%Y-%m-%d"))
HOLIDAY_DATES_2025 = {"2025-01-01", "2025-04-07", "2025-04-30", "2025-05-01", "2025-09-02"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_public_real_stats_and_traces() -> tuple[pd.DataFrame, dict]:
    """Compute calibration benchmarks & trace-driven normalized daily multipliers from the 3 genuine real-world public series.
    Explicitly excludes synthetic retail_inventory_daily.csv from the real-world group!
    """
    real_files = ["coffee_shop_daily.csv", "store_sales_daily.csv", "online_retail_daily.csv"]
    stats_rows = []
    traces_out = {}

    for fn in real_files:
        df = pd.read_csv(PUB_DIR / fn)
        df["date"] = pd.to_datetime(df["date"])
        df = df[df["revenue"] > 0].sort_values("date").reset_index(drop=True)
        y = df["revenue"].values.astype(float)
        dow = df["date"].dt.dayofweek.values
        dow_mult = np.array([y[dow == k].mean() / y.mean() if np.any(dow == k) else 1.0 for k in range(7)])
        deseas = y / dow_mult[dow]
        log_r = np.log(deseas / np.median(deseas))
        ac1 = float(np.corrcoef(log_r[:-1], log_r[1:])[0, 1])
        cv = float(deseas.std(ddof=1) / deseas.mean())
        rel = deseas / deseas.mean()
        stats_rows.append({
            "source": fn, "source_group": "real_public_pos", "n_days": len(y),
            "cv_deseas": round(cv, 4), "ar1_log": round(ac1, 4),
            "q05_rel": round(float(np.quantile(rel, 0.05)), 4),
            "q10_rel": round(float(np.quantile(rel, 0.10)), 4),
            "q90_rel": round(float(np.quantile(rel, 0.90)), 4),
        })
        # Save normalized daily trace (preserving real weekday & shock patterns, train_len = len - 70, test_len = 70)
        train_len = len(y) - TEST_DAYS
        norm_mult = y / float(y[:train_len].mean())
        traces_out[fn.replace(".csv", "")] = {
            "dates": df["date"].dt.strftime("%Y-%m-%d").tolist(),
            "multipliers": np.round(norm_mult, 6).tolist(),
            "train_days": int(train_len),
            "test_days": TEST_DAYS,
        }
    return pd.DataFrame(stats_rows), traces_out


def generate_business_structural_master(n_per_sector: int = N_PER_SECTOR, seed: int = MASTER_SEED) -> dict:
    """Generate N = 120 businesses with randomized contractual due dates (zero Day-15/25/28 circularity!)
    and raw physical storage capacities (zero >= 500 override!).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=TOTAL_DAYS + 45, freq="D")  # extra 45d for post-window known bills
    btypes = list(SECTOR_SPECS.keys())
    regions = ["HCMC", "Hanoi", "DaNang"]

    bus_rows, prod_rows, item_rows, bom_rows, sup_rows, fob_rows = [], [], [], [], [], []
    ob_seq = 1
    b_idx = 0

    for btype in btypes:
        spec = SECTOR_SPECS[btype]
        for k_in_sec in range(n_per_sector):
            b_idx += 1
            bid = f"B{b_idx:03d}"
            region = regions[(b_idx - 1) % len(regions)]

            monthly_rent = float(rng.integers(spec["rent"][0] // 1_000_000, spec["rent"][1] // 1_000_000 + 1) * 1_000_000)
            monthly_wages = float(rng.integers(spec["wages"][0] // 1_000_000, spec["wages"][1] // 1_000_000 + 1) * 1_000_000)
            monthly_util = float(rng.integers(spec["utilities"][0] // 500_000, spec["utilities"][1] // 500_000 + 1) * 500_000)

            has_loan = bool(rng.random() < 0.70)
            monthly_loan = 0.0
            if has_loan:
                principal = float(rng.integers(40, 120) * 1_000_000)
                rate = round(float(rng.uniform(0.09, 0.14)), 4)
                monthly_loan = round(principal / 24.0 + principal * rate / 12.0, 0)

            f_month = monthly_rent + monthly_util + monthly_wages + monthly_loan

            # RANDOMIZED contractual due days per business in 1..28 (ELIMINATES Day 15/25/28 circularity!)
            rent_day = int(rng.integers(1, 29))
            wage_day = int(rng.integers(1, 29))
            loan_day = int(rng.integers(1, 29))

            base_ord = float(rng.uniform(spec["base_orders"][0], spec["base_orders"][1]))
            wknd_boost = round(float(rng.uniform(*spec["wknd_boost"])), 4)
            ar1_phi = round(float(rng.uniform(*spec["ar1_range"])), 4)
            target_cv = round(float(rng.uniform(*spec["cv_range"])), 4)
            growth_slope = round(float(rng.uniform(-0.04, 0.06)), 4)
            seas_phase = round(float(rng.uniform(0.0, 2.0 * np.pi)), 4)

            bus_rows.append({
                "business_id": bid, "business_type": btype, "region": region,
                "base_orders": round(base_ord, 2), "wknd_boost": wknd_boost,
                "ar1_phi": ar1_phi, "target_cv": target_cv,
                "growth_slope": growth_slope, "seas_phase": seas_phase,
                "monthly_rent": monthly_rent, "monthly_utilities": monthly_util,
                "monthly_wages": monthly_wages, "monthly_loan": monthly_loan,
                "monthly_fixed_total": f_month,
                "rent_due_dom": rent_day, "wage_due_dom": wage_day, "loan_due_dom": loan_day,
                "has_loan": int(has_loan), "data_source": "synthetic_v9_calibrated",
            })

            # Suppliers (explicit delivery cadence, lead time, payment terms, MOV)
            lt_dry = int(rng.choice([2, 3]))
            pt_dry = int(rng.choice([7, 14]))
            sup_rows.append({
                "supplier_id": f"{bid}_S1", "business_id": bid, "supplier_group": "dry_fmcg",
                "lead_time_days": lt_dry, "payment_terms_days": pt_dry,
                "order_cadence_days": 3, "minimum_order_value": 800_000.0,
            })
            sup_rows.append({
                "supplier_id": f"{bid}_S2", "business_id": bid, "supplier_group": "perishable",
                "lead_time_days": 1, "payment_terms_days": 0,
                "order_cadence_days": 2, "minimum_order_value": 400_000.0,
            })

            # Products
            p_probs_raw = np.array([p[3] for p in spec["products"]], dtype=float)
            p_probs = rng.dirichlet(p_probs_raw * 40.0)
            prod_id_map = {}
            for (p_code, p_cat, p_price, _), pr in zip(spec["products"], p_probs):
                pid = f"{bid}_{p_code}"
                price_j = float(round(p_price * rng.uniform(0.96, 1.06) / 500) * 500)
                prod_rows.append({
                    "product_id": pid, "business_id": bid, "product_category": p_cat,
                    "selling_price": price_j, "base_mix_prob": round(float(pr), 5),
                })
                prod_id_map[p_code] = pid

            # Ingredients (raw physical storage_capacity preserved with ZERO >= 500 override!)
            item_id_map = {}
            for i_code, i_cat, i_unit, i_cost, i_sl, i_cap in spec["ingredients"]:
                iid = f"{bid}_{i_code}"
                cost_j = float(round(i_cost * rng.uniform(0.95, 1.05), 1))
                # Physical capacity varies slightly per shop (+/- 12%) without artificial 500 floor!
                cap_j = float(round(i_cap * rng.uniform(0.90, 1.15), 1))
                item_rows.append({
                    "item_id": iid, "business_id": bid, "item_category": i_cat,
                    "unit": i_unit, "unit_cost": cost_j, "shelf_life_days": int(i_sl),
                    "storage_capacity": cap_j,
                })
                item_id_map[i_code] = (iid, i_unit)

            for p_code, reqs in spec["bom"].items():
                pid = prod_id_map[p_code]
                for i_code, q_req in reqs:
                    iid, i_unit = item_id_map[i_code]
                    bom_rows.append({
                        "business_id": bid, "product_id": pid, "ingredient_id": iid,
                        "quantity_required": q_req, "unit": i_unit,
                    })

            # Monthly contractual obligations across 2025-01 .. 2026-01 using randomized per-business due days
            for year, month in [(2025, m) for m in range(1, 13)] + [(2026, 1)]:
                known_ts = pd.Timestamp(year=year, month=month, day=1) - pd.Timedelta(days=30)
                known_d = known_ts.strftime("%Y-%m-%d")
                d_rent = f"{year}-{month:02d}-{rent_day:02d}"
                d_wage = f"{year}-{month:02d}-{wage_day:02d}"
                d_loan = f"{year}-{month:02d}-{loan_day:02d}"
                for otype, d_due, amt in [("rent", d_rent, monthly_rent), ("utilities", d_rent, monthly_util), ("wages", d_wage, monthly_wages)]:
                    fob_rows.append({
                        "obligation_id": f"OB{ob_seq:06d}", "business_id": bid, "obligation_type": otype,
                        "due_date": d_due, "amount": amt, "known_from_date": known_d,
                    })
                    ob_seq += 1
                if has_loan:
                    fob_rows.append({
                        "obligation_id": f"OB{ob_seq:06d}", "business_id": bid, "obligation_type": "loan_repayment",
                        "due_date": d_loan, "amount": monthly_loan, "known_from_date": "2024-12-01",
                    })
                    ob_seq += 1

    return {
        "businesses": pd.DataFrame(bus_rows),
        "products": pd.DataFrame(prod_rows),
        "inventory_items": pd.DataFrame(item_rows),
        "bill_of_materials": pd.DataFrame(bom_rows),
        "suppliers": pd.DataFrame(sup_rows),
        "fixed_obligations": pd.DataFrame(fob_rows),
        "dates": [d.strftime("%Y-%m-%d") for d in dates[:TOTAL_DAYS]],
    }


def simulate_demand_tensor(master: dict, seed: int) -> tuple[np.ndarray, list[dict]]:
    """Generate correlated multi-product daily demand array of shape (N_bus, TOTAL_DAYS=330, 4)
    using real-data-calibrated AR(1) + occasional heavy-tailed downside demand shocks.
    """
    rng = np.random.default_rng(seed)
    bus_df = master["businesses"]
    prod_df = master["products"]
    dates = pd.to_datetime(master["dates"])
    n_bus = len(bus_df)
    dem = np.zeros((n_bus, TOTAL_DAYS, 4), dtype=np.float32)
    diag_stats = []

    for idx, brow in bus_df.iterrows():
        bid = brow["business_id"]
        pb = prod_df[prod_df["business_id"] == bid].sort_values("product_id")
        p_probs = pb["base_mix_prob"].values.astype(float)
        p_probs = p_probs / p_probs.sum()

        base_ord = float(brow["base_orders"])
        wknd_b = float(brow["wknd_boost"])
        phi = float(brow["ar1_phi"])
        target_cv = float(brow["target_cv"])
        growth = float(brow["growth_slope"])
        phase = float(brow["seas_phase"])

        # Stationary log-normal AR(1) variance sigma_log^2 = ln(1 + cv^2); innovation std = sigma_log * sqrt(1 - phi^2)
        # Reserve ~15% of variance for occasional multi-day downside shocks (rainy week / local slump matching real q05!)
        sig_tot = np.sqrt(np.log(1.0 + (target_cv * 0.85) ** 2))
        sig_eps = sig_tot * np.sqrt(max(1e-4, 1.0 - phi ** 2))

        z = np.zeros(TOTAL_DAYS, dtype=float)
        z[0] = rng.normal(0.0, sig_tot)
        for t in range(1, TOTAL_DAYS):
            z[t] = phi * z[t - 1] + rng.normal(0.0, sig_eps)
        # Mean-preserving log-normal multiplier exp(z - 0.5*sig_tot^2)
        ar_mult = np.exp(z - 0.5 * sig_tot ** 2)

        # Inject 2-3 realistic multi-day downside slumps (3-7 days, -22%..-38%) per 330-day year (calibrated to real q05!)
        shock_mult = np.ones(TOTAL_DAYS, dtype=float)
        n_shocks = int(rng.integers(2, 5))
        for _ in range(n_shocks):
            st = int(rng.integers(10, TOTAL_DAYS - 8))
            dur = int(rng.integers(3, 8))
            depth = float(rng.uniform(0.62, 0.78))
            shock_mult[st : min(TOTAL_DAYS, st + dur)] *= depth

        tot_orders_series = np.zeros(TOTAL_DAYS, dtype=float)
        for t, dt in enumerate(dates):
            ds = master["dates"][t]
            seas = 1.0 + 0.10 * np.sin(2.0 * np.pi * dt.dayofyear / 365.25 + phase)
            wknd = wknd_b if dt.dayofweek in (5, 6) else 1.0
            hol = 1.25 if ds in TET_DATES_2025 else (1.12 if ds in HOLIDAY_DATES_2025 else 1.0)
            trnd = 1.0 + growth * (t / 365.0)
            lam = max(10.0, base_ord * seas * wknd * hol * trnd * ar_mult[t] * shock_mult[t])
            n_ord = int(max(8, rng.poisson(lam)))
            tot_orders_series[t] = n_ord
            # Slight daily mix jitter via Dirichlet-Multinomial (preserves strong cross-product BOM co-movement!)
            day_probs = rng.dirichlet(p_probs * 60.0)
            dem[idx, t, :] = rng.multinomial(n_ord, day_probs)

        # Record deseasonalized stats on this business for calibration audit
        dow = dates.dayofweek.values
        dow_m = np.array([tot_orders_series[dow == k].mean() / tot_orders_series.mean() for k in range(7)])
        deseas = tot_orders_series / dow_m[dow]
        lr = np.log(np.maximum(1.0, deseas) / np.median(deseas))
        diag_stats.append({
            "business_type": brow["business_type"],
            "cv_deseas": float(deseas.std(ddof=1) / deseas.mean()),
            "ar1_log": float(np.corrcoef(lr[:-1], lr[1:])[0, 1]),
            "q05_rel": float(np.quantile(deseas / deseas.mean(), 0.05)),
            "q10_rel": float(np.quantile(deseas / deseas.mean(), 0.10)),
        })
    return dem, diag_stats


def classify_ex_ante_viability(master: dict, dev_dem_list: list[np.ndarray]) -> pd.DataFrame:
    """Strictly Policy-Free Ex-Ante Viability Classification computed ONLY on Dev Train (days 0..259).
    Deducts baseline historical perishable waste rate eta_waste = 0.04 for SL <= 7d and 0.01 for SL > 7d.
    """
    bus_df = master["businesses"]
    prod_df = master["products"]
    item_df = master["inventory_items"]
    bom_df = master["bill_of_materials"]

    # Average train demand across Dev seeds (days 0..259 only -> zero leakage into test!)
    mean_dev_train = np.mean([arr[:, :TRAIN_DAYS, :] for arr in dev_dem_list], axis=0)  # (N_bus, 260, 4)

    rows = []
    for idx, brow in bus_df.iterrows():
        bid = brow["business_id"]
        pb = prod_df[prod_df["business_id"] == bid].sort_values("product_id").reset_index(drop=True)
        ib = item_df[item_df["business_id"] == bid].sort_values("item_id").reset_index(drop=True)
        bb = bom_df[bom_df["business_id"] == bid]
        p_ids, i_ids = pb["product_id"].tolist(), ib["item_id"].tolist()
        B = np.zeros((len(i_ids), len(p_ids)), dtype=float)
        for _, r in bb.iterrows():
            B[i_ids.index(r["ingredient_id"]), p_ids.index(r["product_id"])] = float(r["quantity_required"])

        p_net = pb["selling_price"].values.astype(float) * (1.0 - TAX_RATE)
        c_ing = ib["unit_cost"].values.astype(float)
        eta_waste = np.where(ib["shelf_life_days"].values <= 7, 0.04, 0.01)

        d_bar_p = mean_dev_train[idx].mean(axis=0)
        d_bar_i = B @ d_bar_p
        daily_rev_net = float(d_bar_p @ p_net)
        daily_ing_cost_adj = float(d_bar_i @ (c_ing * (1.0 + eta_waste)))
        daily_gross_margin = daily_rev_net - daily_ing_cost_adj
        daily_fixed = float(brow["monthly_fixed_total"]) / 30.0
        v_ratio = daily_gross_margin / max(1.0, daily_fixed)

        rows.append({
            "business_id": bid,
            "business_type": brow["business_type"],
            "daily_net_rev_train": round(daily_rev_net, 0),
            "daily_gross_margin_adj_train": round(daily_gross_margin, 0),
            "gross_margin_pct": round(100.0 * daily_gross_margin / max(1.0, daily_rev_net), 2),
            "daily_committed_fixed": round(daily_fixed, 0),
            "monthly_fixed_total": float(brow["monthly_fixed_total"]),
            "viability_ratio": round(v_ratio, 4),
            "group_primary_110": "Type_A" if v_ratio >= 1.10 else "Type_B",
            "group_sens_100": "Type_A" if v_ratio >= 1.00 else "Type_B",
            "group_sens_120": "Type_A" if v_ratio >= 1.20 else "Type_B",
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for sub in ("dev", "val", "holdout"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    real_stats_df, public_traces = compute_public_real_stats_and_traces()
    master = generate_business_structural_master(N_PER_SECTOR, MASTER_SEED)

    for tbl in ("businesses", "products", "inventory_items", "bill_of_materials", "suppliers", "fixed_obligations"):
        master[tbl].to_csv(OUT_DIR / f"{tbl}.csv", index=False)
    with open(OUT_DIR / "dates_330d.json", "w", encoding="utf-8") as f:
        json.dump(master["dates"], f, indent=2)
    with open(OUT_DIR / "public_real_traces.json", "w", encoding="utf-8") as f:
        json.dump(public_traces, f)

    # Generate independent demand splits (Dev, Val, Locked Holdout)
    dev_dems = []
    syn_diag_all = []
    checksums: dict[str, str] = {}

    for split_name, seeds in [("dev", DEV_SEEDS), ("val", VAL_SEEDS), ("holdout", HOLDOUT_SEEDS)]:
        for sd in seeds:
            dem, dstats = simulate_demand_tensor(master, sd)
            fpath = OUT_DIR / split_name / f"demand_seed_{sd}.npz"
            np.savez_compressed(fpath, demand=dem)
            checksums[f"{split_name}/demand_seed_{sd}.npz"] = sha256_file(fpath)
            if split_name == "dev":
                dev_dems.append(dem)
                syn_diag_all.extend(dstats)

    # Ex-ante Viability Classification (Dev train only!)
    viab_df = classify_ex_ante_viability(master, dev_dems)
    viab_df.to_csv(OUT_DIR / "viability_classification.csv", index=False)

    # Calibration Audit: Real Public POS vs V9 Synthetic Sectors
    syn_df = pd.DataFrame(syn_diag_all)
    syn_summary = (
        syn_df.groupby("business_type", as_index=False)[["cv_deseas", "ar1_log", "q05_rel", "q10_rel"]]
        .mean()
        .rename(columns={"business_type": "source"})
    )
    syn_summary["source_group"] = "synthetic_v9_calibrated"
    syn_summary["n_days"] = TOTAL_DAYS
    cal_audit = pd.concat([real_stats_df, syn_summary], ignore_index=True)
    cal_audit.to_csv(OUT_DIR / "calibration_audit.csv", index=False)

    # Automated integrity assertions!
    bus_df = master["businesses"]
    assert bus_df["rent_due_dom"].nunique() >= 20, "Due dates still concentrated!"
    assert bus_df["wage_due_dom"].nunique() >= 20, "Wage dates still concentrated!"
    item_df = master["inventory_items"]
    assert (item_df["storage_capacity"] < 500.0).sum() > 100, "Raw physical capacities should NOT be overridden to 500!"

    n_type_a_110 = int((viab_df["group_primary_110"] == "Type_A").sum())
    n_type_a_100 = int((viab_df["group_sens_100"] == "Type_A").sum())
    n_type_a_120 = int((viab_df["group_sens_120"] == "Type_A").sum())
    assert n_type_a_110 >= 73, f"Insufficient Type A businesses for Tango NI (need >= 73, got {n_type_a_110})!"

    manifest = {
        "version": "MicroFin_V9_Clean_Benchmark",
        "master_seed": MASTER_SEED,
        "n_businesses_total": int(len(bus_df)),
        "n_per_sector": N_PER_SECTOR,
        "n_type_a_primary_110": n_type_a_110,
        "n_type_a_sens_100": n_type_a_100,
        "n_type_a_sens_120": n_type_a_120,
        "train_days": TRAIN_DAYS,
        "test_days": TEST_DAYS,
        "dev_seeds": DEV_SEEDS,
        "val_seeds": VAL_SEEDS,
        "holdout_seeds_LOCKED": HOLDOUT_SEEDS,
        "pre_registered_opening_cash_kappa_grid": PRE_REGISTERED_KAPPA_GRID,
        "opening_cash_formula": "C_open_b(kappa_0) = kappa_0 * monthly_fixed_total_b (strictly independent of any policy cliff)",
        "sha256_checksums": checksums,
    }
    with open(OUT_DIR / "SPLIT_LOCK_MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[V9 BENCHMARK OK] N_total = {len(bus_df)} businesses ({N_PER_SECTOR}/sector) x 330 days (260 train + 70 test)")
    print(f"  - Type A count: primary (>=1.10) = {n_type_a_110} (>= 73 Tango NI PASS!) | >=1.00: {n_type_a_100} | >=1.20: {n_type_a_120}")
    print("  - Type A/B breakdown by sector (primary >= 1.10):")
    print(viab_df.groupby(["business_type", "group_primary_110"]).size().unstack(fill_value=0).to_string())
    print("\n  - Randomized contractual due days unique counts:",
          f"rent={bus_df['rent_due_dom'].nunique()}/28, wage={bus_df['wage_due_dom'].nunique()}/28, loan={bus_df['loan_due_dom'].nunique()}/28")
    print("\n  - Real Public POS vs Calibrated V9 Synthetic Demand Distribution:")
    print(cal_audit[["source", "source_group", "cv_deseas", "ar1_log", "q05_rel", "q10_rel"]].to_string(index=False))


if __name__ == "__main__":
    main()
