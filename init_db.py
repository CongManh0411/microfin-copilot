"""Khởi tạo CSDL quan hệ 5 bảng (microfin.db) & Bộ phân loại Tầng 1 (Daily Ledger Ingestion).

Chạy độc lập:
    python d:\\NCKH\\init_db.py
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
SCHEMA_PATH = BASE_DIR / "schema.sql"
DB_PATH = BASE_DIR / "microfin.db"

BEST_ANOM_COL = "pred_Improved: Robust Rolling Z (MAD-60, F1.5)"


def classify_transaction_group(description: str, amount: float = 0.0, raw_category: str = "") -> Tuple[str, str]:
    """Tầng 1 – Tự động phân loại giao dịch thu-chi vào 4 nhóm chuẩn của đề tài:
    1. Doanh thu
    2. Giá vốn (COGS)
    3. Chi cố định
    4. Chi phát sinh

    Returns:
        (flow_group, normalized_category)
    """
    text = f"{raw_category} {description}".lower().strip()

    # 1) Doanh thu
    rev_kw = ["doanh thu", "bán hàng", "ban hang", "thu tiền", "thu tien", "order", "sale", "pos", "coffee", "milk_tea", "trà sữa", "cà phê ly"]
    if raw_category.lower() in {"revenue", "sale", "sales", "doanh thu"} or (amount > 0 and any(k in text for k in rev_kw) and not any(x in text for x in ["nhập", "nhap", "mua", "purchase", "beans", "hạt"])):
        return "Doanh thu", "revenue"

    # 2) Chi cố định
    fixed_kw = ["mặt bằng", "mat bang", "thuê nhà", "thue nha", "rent", "điện", "dien", "nước", "nuoc", "utilities", "internet", "wifi", "lương", "luong", "wages", "nhân công", "nhan cong", "fixed"]
    if raw_category.lower() == "fixed" or any(k in text for k in fixed_kw):
        return "Chi cố định", "fixed"

    # 3) Giá vốn (COGS)
    cogs_kw = ["nguyên liệu", "nguyen lieu", "nhập hàng", "nhap hang", "purchase", "cogs", "coffee_beans", "cà phê hạt", "ca phe hat", "sữa", "sua", "milk", "trà", "tra", "đường", "duong", "syrup", "trân châu", "ly", "nắp", "ống hút", "cups", "đá viên", "bao bì"]
    if raw_category.lower() in {"purchase", "cogs"} or any(k in text for k in cogs_kw):
        return "Giá vốn (COGS)", "purchase"

    # 4) Chi phát sinh
    return "Chi phát sinh", "other"


def init_database(force_rebuild: bool = False) -> dict[str, int]:
    """Tạo CSDL quan hệ microfin.db gồm đúng 5 bảng và nạp dữ liệu từ data/ & results/."""
    if force_rebuild and DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    try:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema_sql)

        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM Daily_Sales")
        already_loaded = cur.fetchone()[0] > 0

        if not already_loaded:
            # 1) Daily_Sales
            sales_df = pd.read_csv(DATA_DIR / "sales_synthetic.csv")
            sales_df[["date", "order_id", "product", "quantity", "unit_price_vnd", "revenue_vnd", "source"]].to_sql(
                "Daily_Sales", conn, if_exists="append", index=False
            )

            # 2) Expense_Logs (kèm tự động gán nhãn flow_group Tầng 1)
            exp_df = pd.read_csv(DATA_DIR / "expenses_synthetic.csv")
            exp_df["flow_group"] = [
                classify_transaction_group(str(r["item"]), -float(r["amount_vnd"]), str(r["category"]))[0]
                for _, r in exp_df.iterrows()
            ]
            exp_cols = [
                "date", "receipt_id", "category", "flow_group", "item", "quantity",
                "unit_cost_vnd", "amount_vnd", "is_anomaly", "price_event", "waste_event", "source",
            ]
            exp_df[exp_cols].to_sql("Expense_Logs", conn, if_exists="append", index=False)

            # 3) Inventory_Items (Danh mục nguyên liệu chuẩn F&B kèm định mức BOM & hạn dùng)
            inv_items = pd.DataFrame([
                {
                    "item_code": "coffee_beans", "item_name": "Cà phê hạt rang xay", "unit": "kg",
                    "bom_per_order": 0.018, "std_unit_cost_vnd": 243000.0,
                    "shelf_life_days": 28, "is_perishable": 0, "current_stock": 2.7, "safety_stock_z": 1.28,
                },
                {
                    "item_code": "milk", "item_name": "Sữa tươi thanh trùng", "unit": "lít",
                    "bom_per_order": 0.100, "std_unit_cost_vnd": 35400.0,
                    "shelf_life_days": 7, "is_perishable": 1, "current_stock": 15.0, "safety_stock_z": 0.65,
                },
                {
                    "item_code": "cups", "item_name": "Ly nhựa & nắp đóng gói", "unit": "cái",
                    "bom_per_order": 1.000, "std_unit_cost_vnd": 1817.0,
                    "shelf_life_days": 365, "is_perishable": 0, "current_stock": 150.0, "safety_stock_z": 1.28,
                },
            ])
            inv_items.to_sql("Inventory_Items", conn, if_exists="append", index=False)

            # 4) Cashflow_Forecasts
            fc_path = RESULTS_DIR / "forecast_predictions.csv"
            if fc_path.exists():
                fc_df = pd.read_csv(fc_path).rename(columns={"date": "forecast_date"})
                fc_df[["horizon", "origin_date", "forecast_date", "model", "actual_net_cash", "pred_net_cash", "fixed_known"]].to_sql(
                    "Cashflow_Forecasts", conn, if_exists="append", index=False
                )

            # 5) Risk_Alerts
            anom_path = RESULTS_DIR / "anomaly_predictions.csv"
            if anom_path.exists():
                an_df = pd.read_csv(anom_path)
                flag_col = BEST_ANOM_COL if BEST_ANOM_COL in an_df.columns else [c for c in an_df.columns if c.startswith("pred_")][-1]
                alerts_df = pd.DataFrame({
                    "date": an_df["date"],
                    "receipt_id": an_df["receipt_id"],
                    "item": an_df["item"],
                    "unit_cost_vnd": an_df["unit_cost_vnd"],
                    "rz_price": an_df["rz_price"],
                    "rz_waste": an_df["rz_waste"],
                    "is_anomaly_gt": an_df["is_anomaly"],
                    "flagged_by_model": an_df[flag_col],
                    "likely_cause": [
                        "Đội giá nhập" if float(rp) >= float(rw) else "Hao hụt nguyên liệu"
                        for rp, rw in zip(an_df["rz_price"], an_df["rz_waste"])
                    ],
                })
                alerts_df.to_sql("Risk_Alerts", conn, if_exists="append", index=False)

            conn.commit()

        counts = {}
        for tbl in ["Daily_Sales", "Expense_Logs", "Inventory_Items", "Cashflow_Forecasts", "Risk_Alerts"]:
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[tbl] = int(cur.fetchone()[0])
        return counts
    finally:
        conn.close()


def ingest_uploaded_transactions(df_raw: pd.DataFrame, auto_retrain: bool = True) -> Tuple[pd.DataFrame, dict]:
    """Tầng 1 – Tự động phân loại 4 nhóm từ file upload (CSV/Excel), nạp vào CSDL và TỰ ĐỘNG chạy lại Tầng 2 + Tầng 3."""
    df = df_raw.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    date_col = next((c for c in df.columns if "date" in c or "ngay" in c or "ngày" in c), None)
    desc_col = next((c for c in df.columns if any(k in c for k in ["desc", "item", "mô_tả", "mo_ta", "nội_dung", "noi_dung", "product", "món"])), None)
    amt_col = next((c for c in df.columns if any(k in c for k in ["amount", "total", "revenue", "tiền", "tien", "số_tiền", "so_tien"])), None)
    cat_col = next((c for c in df.columns if "cat" in c or "loại" in c or "loai" in c or "nhóm" in c), None)
    qty_col = next((c for c in df.columns if "qty" in c or "quantity" in c or "số_lượng" in c or "so_luong" in c), None)

    if not (date_col and desc_col and amt_col):
        raise ValueError("File cần tối thiểu 3 cột: ngày (date), nội dung/mặt hàng (item/description), và số tiền (amount).")

    df["date_clean"] = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
    df["amount_clean"] = pd.to_numeric(df[amt_col].astype(str).str.replace(r"[^\d.-]", "", regex=True), errors="coerce").fillna(0.0)
    df["qty_clean"] = pd.to_numeric(df[qty_col], errors="coerce").fillna(1.0) if qty_col else 1.0
    df = df.dropna(subset=["date_clean"])

    groups, norm_cats = [], []
    for _, r in df.iterrows():
        raw_c = str(r[cat_col]) if cat_col and pd.notna(r[cat_col]) else ""
        fg, nc = classify_transaction_group(str(r[desc_col]), float(r["amount_clean"]), raw_c)
        groups.append(fg)
        norm_cats.append(nc)

    df["flow_group"] = groups
    df["norm_category"] = norm_cats

    # Nạp vào SQLite microfin.db
    init_database(force_rebuild=False)
    conn = sqlite3.connect(DB_PATH)
    inserted_sales, inserted_exp = 0, 0
    try:
        cur = conn.cursor()
        for idx, r in df.iterrows():
            amt = abs(float(r["amount_clean"]))
            qty = max(1.0, float(r["qty_clean"]))
            unit_p = amt / qty
            desc = str(r[desc_col])
            if r["flow_group"] == "Doanh thu":
                cur.execute(
                    "INSERT INTO Daily_Sales (date, order_id, product, quantity, unit_price_vnd, revenue_vnd, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (r["date_clean"], f"UP_S{idx:04d}", desc, int(round(qty)), unit_p, amt, "uploaded"),
                )
                inserted_sales += 1
            else:
                cur.execute(
                    "INSERT INTO Expense_Logs (date, receipt_id, category, flow_group, item, quantity, unit_cost_vnd, amount_vnd, is_anomaly, price_event, waste_event, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?)",
                    (r["date_clean"], f"UP_E{idx:04d}", r["norm_category"], r["flow_group"], desc, qty, unit_p, amt, "uploaded"),
                )
                inserted_exp += 1
        conn.commit()
    finally:
        conn.close()

    preview = df[[date_col, desc_col, "qty_clean", "amount_clean", "flow_group"]].rename(
        columns={date_col: "Ngày", desc_col: "Nội dung / Mặt hàng", "qty_clean": "Số lượng", "amount_clean": "Số tiền (VND)", "flow_group": "Phân loại tự động (Tầng 1)"}
    )
    stats = {"inserted_sales": inserted_sales, "inserted_expenses": inserted_exp}
    if auto_retrain and (inserted_sales + inserted_exp) > 0:
        from auto_pipeline import run_auto_retrain_and_scan
        stats["auto_pipeline"] = run_auto_retrain_and_scan(DB_PATH)
    return preview, stats


if __name__ == "__main__":
    summary = init_database(force_rebuild=True)
    print(f"Đã khởi tạo CSDL quan hệ tại: {DB_PATH}")
    for tbl, cnt in summary.items():
        print(f"  - {tbl:22s}: {cnt:>7,d} dòng")
