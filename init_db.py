"""Khởi tạo CSDL quan hệ 5 bảng (microfin.db) & Bộ Làm sạch + Phân loại Tầng 1 hoàn chỉnh.

Chạy độc lập:
    python d:\\NCKH\\init_db.py
"""

from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Tuple

import pandas as pd

_INIT_LOCK = threading.Lock()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
SCHEMA_PATH = BASE_DIR / "schema.sql"
DB_PATH = BASE_DIR / "microfin.db"

BEST_ANOM_COL = "pred_Improved: Robust Rolling Z (MAD-60, F1.5)"
ALLOWED_TABLES = frozenset({"Daily_Sales", "Expense_Logs", "Inventory_Items", "Cashflow_Forecasts", "Risk_Alerts"})
INVALID_TEXT_TOKENS = {"", "nan", "none", "null", "n/a", "na", "unknown", "error", "-"}
SINGLE_TX_TYPO_WARN_VND = 100_000_000.0


def parse_vn_amount(raw: Any) -> float | None:
    """Chuẩn hóa số tiền kiểu Việt Nam ('35k', '1,5 triệu', '1.440.000 đ', '675,000') về float VND."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)

    s = str(raw).strip().lower()
    if s in INVALID_TEXT_TOKENS:
        return None

    # Đơn vị triệu / tr
    m_tr = re.match(r"^(-?\d+(?:[.,]\d+)?)\s*(triệu|trieu|tr)\b", s)
    if m_tr:
        return float(m_tr.group(1).replace(",", ".")) * 1_000_000.0

    # Đơn vị nghìn / k
    m_k = re.match(r"^(-?\d+(?:[.,]\d+)?)\s*(nghìn|nghin|ngàn|ngan|k)\b", s)
    if m_k:
        return float(m_k.group(1).replace(",", ".")) * 1_000.0

    # Bỏ ký hiệu tiền tệ & khoảng trắng
    cleaned = re.sub(r"(vnd|vnđ|đ|d|\s)", "", s)
    if not cleaned or not re.search(r"\d", cleaned):
        return None

    # Phân biệt dấu phân cách hàng nghìn (. hoặc ,) với dấu thập phân
    if re.match(r"^-?\d{1,3}(\.\d{3})+$", cleaned):
        cleaned = cleaned.replace(".", "")
    elif re.match(r"^-?\d{1,3}(,\d{3})+$", cleaned):
        cleaned = cleaned.replace(",", "")
    elif "." in cleaned and "," in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    else:
        cleaned = cleaned.replace(",", ".")

    try:
        return float(cleaned)
    except ValueError:
        return None


def parse_clean_date(raw: Any) -> str | None:
    """Chuẩn hóa ngày (hỗ trợ YYYY-MM-DD và DD/MM/YYYY) và chặn năm vô lý (< 2020 hoặc > hiện tại + 2)."""
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if s.lower() in INVALID_TEXT_TOKENS:
        return None

    dt = pd.NaT
    if re.match(r"^\d{1,2}/\d{1,2}/\d{4}", s):
        dt = pd.to_datetime(s, dayfirst=True, errors="coerce")
    else:
        dt = pd.to_datetime(s, errors="coerce")

    if pd.isna(dt):
        return None
    max_year = datetime.now().year + 2
    if dt.year < 2020 or dt.year > max_year:
        return None
    return dt.strftime("%Y-%m-%d")


def classify_transaction_group(description: str, amount: float = 0.0, raw_category: str = "") -> Tuple[str, str]:
    """Tầng 1 – Tự động phân loại giao dịch thu-chi vào 4 nhóm chuẩn:
    1. Doanh thu | 2. Giá vốn (COGS) | 3. Chi cố định | 4. Chi phát sinh
    """
    text = f"{raw_category} {description}".lower().strip()

    rev_kw = ["doanh thu", "bán hàng", "ban hang", "bán ", "ban ", "thu tiền", "thu tien", "order", "sale", "pos", "coffee", "milk_tea", "trà sữa", "cà phê sữa"]
    if raw_category.lower() in {"revenue", "sale", "sales", "doanh thu"} or (
        amount > 0
        and any(k in text for k in rev_kw)
        and not any(x in text for x in ["nhập", "nhap", "mua", "purchase", "beans", "hạt"])
    ):
        return "Doanh thu", "revenue"

    fixed_kw = ["mặt bằng", "mat bang", "thuê nhà", "thue nha", "rent", "điện", "dien", "nước", "nuoc", "utilities", "internet", "wifi", "lương", "luong", "wages", "nhân công", "nhan cong", "fixed"]
    if raw_category.lower() == "fixed" or any(k in text for k in fixed_kw):
        return "Chi cố định", "fixed"

    cogs_kw = ["nguyên liệu", "nguyen lieu", "nhập hàng", "nhap hang", "nhập ", "purchase", "cogs", "coffee_beans", "cà phê hạt", "ca phe hat", "sữa", "sua", "milk", "trà", "tra", "đường", "duong", "syrup", "trân châu", "ly", "nắp", "ống hút", "cups", "đá viên", "bao bì"]
    if raw_category.lower() in {"purchase", "cogs"} or any(k in text for k in cogs_kw):
        return "Giá vốn (COGS)", "purchase"

    return "Chi phát sinh", "other"


def init_database(force_rebuild: bool = False) -> dict[str, int]:
    """Tạo CSDL quan hệ microfin.db gồm đúng 5 bảng một cách nguyên tử (atomic) tránh lỗi race condition trên Cloud."""
    with _INIT_LOCK:
        need_build = force_rebuild or (not DB_PATH.exists()) or (DB_PATH.stat().st_size < 4096)
        if not need_build:
            conn_chk = sqlite3.connect(DB_PATH)
            try:
                cur_chk = conn_chk.cursor()
                cur_chk.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='Daily_Sales'")
                if cur_chk.fetchone() is None:
                    need_build = True
                else:
                    cur_chk.execute("SELECT COUNT(*) FROM Daily_Sales")
                    if cur_chk.fetchone()[0] == 0:
                        need_build = True
            except sqlite3.Error:
                need_build = True
            finally:
                conn_chk.close()

        if need_build:
            tmp_path = DB_PATH.with_suffix(".db.tmp")
            if tmp_path.exists():
                tmp_path.unlink()
            conn = sqlite3.connect(tmp_path)
            try:
                conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))

                sales_df = pd.read_csv(DATA_DIR / "sales_synthetic.csv")
                sales_df[["date", "order_id", "product", "quantity", "unit_price_vnd", "revenue_vnd", "source"]].to_sql(
                    "Daily_Sales", conn, if_exists="append", index=False
                )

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

                fc_path = RESULTS_DIR / "forecast_predictions.csv"
                if fc_path.exists():
                    fc_df = pd.read_csv(fc_path).rename(columns={"date": "forecast_date"})
                    fc_df[["horizon", "origin_date", "forecast_date", "model", "actual_net_cash", "pred_net_cash", "fixed_known"]].to_sql(
                        "Cashflow_Forecasts", conn, if_exists="append", index=False
                    )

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
            finally:
                conn.close()
            tmp_path.replace(DB_PATH)

        conn_cnt = sqlite3.connect(DB_PATH)
        try:
            cur = conn_cnt.cursor()
            counts = {}
            for tbl in sorted(ALLOWED_TABLES):
                cur.execute(f"SELECT COUNT(*) FROM {tbl}")
                counts[tbl] = int(cur.fetchone()[0])
            return counts
        finally:
            conn_cnt.close()


def ingest_uploaded_transactions(df_raw: pd.DataFrame, auto_retrain: bool = True) -> Tuple[pd.DataFrame, dict[str, Any]]:
    """Tầng 1 hoàn chỉnh: Làm sạch (tiền VN, ngày, dòng lỗi) -> Khử trùng lặp 2 lớp -> Phân loại 4 nhóm -> Nạp SQL -> Auto-pipeline."""
    df = df_raw.copy()
    total_raw = len(df)
    df.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in df.columns]

    date_col = next((c for c in df.columns if "date" in c or "ngay" in c or "ngày" in c), None)
    desc_col = next((c for c in df.columns if any(k in c for k in ["desc", "item", "mô_tả", "mo_ta", "nội_dung", "noi_dung", "product", "món"])), None)
    amt_col = next((c for c in df.columns if any(k in c for k in ["amount", "total", "revenue", "tiền", "tien", "số_tiền", "so_tien"])), None)
    cat_col = next((c for c in df.columns if "cat" in c or "loại" in c or "loai" in c or "nhóm" in c), None)
    qty_col = next((c for c in df.columns if "qty" in c or "quantity" in c or "số_lượng" in c or "so_luong" in c), None)

    if not (date_col and desc_col and amt_col):
        raise ValueError("File cần tối thiểu 3 cột: ngày (date), nội dung/mặt hàng (description/item), và số tiền (amount).")

    # Bước 1: Làm sạch từng dòng & loại dữ liệu rác
    clean_rows = []
    invalid_dropped = 0
    typo_warnings = []

    for _, r in df.iterrows():
        d_clean = parse_clean_date(r[date_col])
        desc_raw = "" if pd.isna(r[desc_col]) else re.sub(r"\s+", " ", str(r[desc_col]).strip())
        amt_val = parse_vn_amount(r[amt_col])
        qty_val = parse_vn_amount(r[qty_col]) if qty_col else 1.0
        raw_c = "" if (not cat_col or pd.isna(r[cat_col])) else str(r[cat_col]).strip()

        if (
            d_clean is None
            or desc_raw.lower() in INVALID_TEXT_TOKENS
            or amt_val is None
            or amt_val <= 0
            or qty_val is None
            or qty_val <= 0
        ):
            invalid_dropped += 1
            continue

        if amt_val > SINGLE_TX_TYPO_WARN_VND:
            typo_warnings.append(f"{d_clean} | {desc_raw}: {amt_val:,.0f} đ (vượt ngưỡng 100 triệu/giao dịch)")

        fg, nc = classify_transaction_group(desc_raw, amt_val, raw_c)
        clean_rows.append({
            "date_clean": d_clean,
            "desc_clean": desc_raw,
            "desc_key": desc_raw.lower(),
            "qty_clean": float(qty_val),
            "amount_clean": float(amt_val),
            "flow_group": fg,
            "norm_category": nc,
        })

    clean_df = pd.DataFrame(clean_rows)
    if len(clean_df) == 0:
        empty_prev = pd.DataFrame(columns=["Ngày", "Nội dung / Mặt hàng", "Số lượng", "Số tiền (VND)", "Phân loại tự động", "Trạng thái"])
        return empty_prev, {
            "total_raw": total_raw, "invalid_dropped": invalid_dropped,
            "duplicates_dropped": 0, "typo_warnings": typo_warnings,
            "inserted_sales": 0, "inserted_expenses": 0,
        }

    # Bước 2: Khử trùng lặp lớp 1 (ngay trong file upload)
    before_file_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=["date_clean", "desc_key", "qty_clean", "amount_clean"]).reset_index(drop=True)
    file_dups = before_file_dedup - len(clean_df)

    # Bước 3: Khử trùng lặp lớp 2 (đối chiếu với dữ liệu đã lưu trong microfin.db) & Nạp SQL
    init_database(force_rebuild=False)
    conn = sqlite3.connect(DB_PATH)
    inserted_sales, inserted_exp, db_dups = 0, 0, 0
    statuses = []
    ts_tag = datetime.now().strftime("%H%M%S")
    try:
        cur = conn.cursor()
        for idx, r in clean_df.iterrows():
            amt = float(r["amount_clean"])
            qty = float(r["qty_clean"])
            unit_p = amt / qty
            desc = str(r["desc_clean"])
            d_str = str(r["date_clean"])

            if r["flow_group"] == "Doanh thu":
                exists = cur.execute(
                    "SELECT 1 FROM Daily_Sales WHERE date = ? AND LOWER(TRIM(product)) = ? AND ABS(revenue_vnd - ?) < 1.0 LIMIT 1",
                    (d_str, r["desc_key"], amt),
                ).fetchone()
                if exists:
                    db_dups += 1
                    statuses.append("Bỏ qua (đã tồn tại)")
                    continue
                cur.execute(
                    "INSERT INTO Daily_Sales (date, order_id, product, quantity, unit_price_vnd, revenue_vnd, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (d_str, f"UP_S{ts_tag}_{idx:03d}", desc, max(1, int(round(qty))), unit_p, amt, "uploaded"),
                )
                inserted_sales += 1
                statuses.append("Đã nạp (Daily_Sales)")
            else:
                exists = cur.execute(
                    "SELECT 1 FROM Expense_Logs WHERE date = ? AND LOWER(TRIM(item)) = ? AND ABS(amount_vnd - ?) < 1.0 LIMIT 1",
                    (d_str, r["desc_key"], amt),
                ).fetchone()
                if exists:
                    db_dups += 1
                    statuses.append("Bỏ qua (đã tồn tại)")
                    continue
                cur.execute(
                    "INSERT INTO Expense_Logs (date, receipt_id, category, flow_group, item, quantity, unit_cost_vnd, amount_vnd, is_anomaly, price_event, waste_event, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, ?)",
                    (d_str, f"UP_E{ts_tag}_{idx:03d}", r["norm_category"], r["flow_group"], desc, qty, unit_p, amt, "uploaded"),
                )
                inserted_exp += 1
                statuses.append("Đã nạp (Expense_Logs)")
        conn.commit()
    finally:
        conn.close()

    clean_df["status"] = statuses
    preview = clean_df[["date_clean", "desc_clean", "qty_clean", "amount_clean", "flow_group", "status"]].rename(
        columns={
            "date_clean": "Ngày",
            "desc_clean": "Nội dung / Mặt hàng",
            "qty_clean": "Số lượng",
            "amount_clean": "Số tiền (VND)",
            "flow_group": "Phân loại tự động",
            "status": "Trạng thái",
        }
    )

    stats: dict[str, Any] = {
        "total_raw": total_raw,
        "invalid_dropped": invalid_dropped,
        "duplicates_dropped": file_dups + db_dups,
        "file_duplicates": file_dups,
        "db_duplicates": db_dups,
        "typo_warnings": typo_warnings,
        "inserted_sales": inserted_sales,
        "inserted_expenses": inserted_exp,
    }
    if auto_retrain and (inserted_sales + inserted_exp) > 0:
        from auto_pipeline import run_auto_retrain_and_scan
        stats["auto_pipeline"] = run_auto_retrain_and_scan(DB_PATH)
    return preview, stats


if __name__ == "__main__":
    summary = init_database(force_rebuild=True)
    print(f"Đã khởi tạo CSDL quan hệ tại: {DB_PATH}")
    for tbl, cnt in summary.items():
        print(f"  - {tbl:22s}: {cnt:>7,d} dòng")
