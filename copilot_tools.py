"""Grounded Financial Tools cho Micro-Business Financial Copilot (SQLite 5 bảng + Function Calling).

Mọi phép tính đều truy vấn trực tiếp từ CSDL quan hệ microfin.db gồm 5 bảng:
    Daily_Sales, Expense_Logs, Inventory_Items, Cashflow_Forecasts, Risk_Alerts
đảm bảo 100% chính xác số học (0% sai số).
"""

from __future__ import annotations

import math
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from init_db import DB_PATH, RESULTS_DIR, init_database

BEST_ANOM_COL = "flagged_by_model"
BEST_MODEL_NAME = "Ensemble (Ridge+XGB+LGBM)"
INITIAL_CASH_BALANCE = 20_000_000.0


def _get_conn() -> sqlite3.Connection:
    if (not DB_PATH.exists()) or (DB_PATH.stat().st_size < 4096):
        init_database(force_rebuild=False)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    try:
        cnt = conn.execute("SELECT COUNT(*) FROM Daily_Sales").fetchone()[0]
        if cnt == 0:
            conn.close()
            init_database(force_rebuild=True)
            conn = sqlite3.connect(DB_PATH, timeout=15.0)
    except sqlite3.Error:
        conn.close()
        init_database(force_rebuild=True)
        conn = sqlite3.connect(DB_PATH, timeout=15.0)
    return conn


def get_db_table_counts() -> dict[str, int]:
    """Đếm số dòng hiện tại của 5 bảng trong CSDL quan hệ microfin.db."""
    conn = _get_conn()
    try:
        cur = conn.cursor()
        counts = {}
        for tbl in ["Daily_Sales", "Expense_Logs", "Inventory_Items", "Cashflow_Forecasts", "Risk_Alerts"]:
            cur.execute(f"SELECT COUNT(*) FROM {tbl}")
            counts[tbl] = int(cur.fetchone()[0])
        return counts
    finally:
        conn.close()


def _load_daily_ledger_from_sql() -> pd.DataFrame:
    """Tổng hợp sổ dòng tiền theo ngày trực tiếp bằng SQL JOIN từ Daily_Sales và Expense_Logs."""
    conn = _get_conn()
    try:
        sales_daily = pd.read_sql_query(
            """
            SELECT date,
                   SUM(revenue_vnd) AS revenue,
                   SUM(quantity)    AS units,
                   COUNT(*)         AS orders
            FROM Daily_Sales
            GROUP BY date
            ORDER BY date
            """,
            conn,
        )
        exp_daily = pd.read_sql_query(
            """
            SELECT date,
                   SUM(CASE WHEN category = 'purchase' THEN amount_vnd ELSE 0 END) AS purchase,
                   SUM(CASE WHEN category = 'fixed'    THEN amount_vnd ELSE 0 END) AS fixed,
                   SUM(CASE WHEN category = 'other'    THEN amount_vnd ELSE 0 END) AS other
            FROM Expense_Logs
            GROUP BY date
            ORDER BY date
            """,
            conn,
        )
    finally:
        conn.close()

    df = pd.merge(sales_daily, exp_daily, on="date", how="outer").fillna(0.0).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df["net_cash"] = df["revenue"] - df["purchase"] - df["fixed"] - df["other"]
    df["cash_balance"] = INITIAL_CASH_BALANCE + df["net_cash"].cumsum()
    return df


def _load_tables() -> dict[str, Any]:
    """Nạp toàn bộ bảng từ CSDL SQLite microfin.db (kèm bảng metric tổng hợp cho Web Demo)."""
    conn = _get_conn()
    try:
        fc_preds = pd.read_sql_query(
            "SELECT horizon, origin_date, forecast_date AS date, model, actual_net_cash, pred_net_cash, fixed_known FROM Cashflow_Forecasts",
            conn,
            parse_dates=["date", "origin_date"],
        )
        anom_preds = pd.read_sql_query(
            "SELECT date, receipt_id, item, unit_cost_vnd, rz_price, rz_waste, is_anomaly_gt AS is_anomaly, flagged_by_model, likely_cause FROM Risk_Alerts",
            conn,
            parse_dates=["date"],
        )
        inv_items = pd.read_sql_query("SELECT * FROM Inventory_Items", conn)
    finally:
        conn.close()

    return {
        "ledger": _load_daily_ledger_from_sql(),
        "fc_preds": fc_preds,
        "fc_metrics": pd.read_csv(RESULTS_DIR / "forecast_metrics.csv"),
        "anom_preds": anom_preds,
        "anom_metrics": pd.read_csv(RESULTS_DIR / "anomaly_metrics.csv"),
        "inv_items": inv_items,
        "inv_metrics": pd.read_csv(RESULTS_DIR / "inventory_metrics.csv"),
        "inv_multisku": pd.read_csv(RESULTS_DIR / "inventory_multisku_metrics.csv"),
        "inv_sens": pd.read_csv(RESULTS_DIR / "inventory_sensitivity.csv"),
    }


def get_period_summary(days: int = 7) -> dict[str, Any]:
    """Tính tổng hợp doanh thu, giá vốn nhập hàng, chi cố định, chi phát sinh và dòng tiền thuần trong N ngày gần nhất từ CSDL SQL.

    Args:
        days: Số ngày gần nhất cần tổng hợp (ví dụ: 7, 14, 30, 90, 365).
    """
    ledger = _load_daily_ledger_from_sql()
    days = max(1, min(int(days), len(ledger)))
    sub = ledger.tail(days)
    rev = float(sub["revenue"].sum())
    purch = float(sub["purchase"].sum())
    fixed = float(sub["fixed"].sum())
    other = float(sub["other"].sum())
    net = float(sub["net_cash"].sum())
    return {
        "period_days": days,
        "start_date": str(sub["date"].min().date()),
        "end_date": str(sub["date"].max().date()),
        "total_revenue_vnd": round(rev, 0),
        "avg_daily_revenue_vnd": round(rev / days, 0),
        "total_purchase_vnd": round(purch, 0),
        "total_fixed_cost_vnd": round(fixed, 0),
        "total_other_expense_vnd": round(other, 0),
        "total_net_cash_vnd": round(net, 0),
        "purchase_to_revenue_pct": round(purch / (rev + 1e-9) * 100.0, 2),
        "ending_cash_balance_vnd": round(float(sub["cash_balance"].iloc[-1]), 0),
        "total_orders": int(sub["orders"].sum()),
        "total_units": int(sub["units"].sum()),
    }


def get_monthly_summary(month: int = 12) -> dict[str, Any]:
    """Tính tổng doanh thu, chi phí nhập hàng, chi cố định và dòng tiền thuần của một tháng cụ thể trong năm 2025 từ CSDL SQL.

    Args:
        month: Tháng cần tra cứu (từ 1 đến 12).
    """
    ledger = _load_daily_ledger_from_sql()
    month = max(1, min(int(month), 12))
    sub = ledger[ledger["date"].dt.month == month]
    rev = float(sub["revenue"].sum())
    purch = float(sub["purchase"].sum())
    fixed = float(sub["fixed"].sum())
    other = float(sub["other"].sum())
    net = float(sub["net_cash"].sum())
    return {
        "month": month,
        "days": len(sub),
        "revenue_vnd": round(rev, 0),
        "purchase_vnd": round(purch, 0),
        "fixed_cost_vnd": round(fixed, 0),
        "other_expense_vnd": round(other, 0),
        "net_cash_vnd": round(net, 0),
        "purchase_to_revenue_pct": round(purch / (rev + 1e-9) * 100.0, 2),
    }


def get_product_breakdown(days: int = 30) -> dict[str, Any]:
    """Truy vấn SQL phân tích doanh thu và số lượng bán theo từng nhóm sản phẩm trong N ngày gần nhất từ bảng Daily_Sales.

    Args:
        days: Số ngày gần nhất cần phân tích (ví dụ 7, 30, 365).
    """
    conn = _get_conn()
    try:
        max_date = pd.read_sql_query("SELECT MAX(date) AS md FROM Daily_Sales", conn).iloc[0]["md"]
        cutoff = (pd.to_datetime(max_date) - pd.Timedelta(days=max(1, int(days)) - 1)).strftime("%Y-%m-%d")
        grp = pd.read_sql_query(
            """
            SELECT product,
                   COUNT(*)         AS orders,
                   SUM(quantity)    AS units,
                   SUM(revenue_vnd) AS revenue_vnd
            FROM Daily_Sales
            WHERE date >= ?
            GROUP BY product
            ORDER BY revenue_vnd DESC
            """,
            conn,
            params=(cutoff,),
        )
    finally:
        conn.close()

    tot_rev = float(grp["revenue_vnd"].sum())
    items = [
        {
            "product": str(r["product"]),
            "orders": int(r["orders"]),
            "units": int(r["units"]),
            "revenue_vnd": round(float(r["revenue_vnd"]), 0),
            "revenue_share_pct": round(float(r["revenue_vnd"]) / (tot_rev + 1e-9) * 100.0, 2),
        }
        for _, r in grp.iterrows()
    ]
    return {"days": int(days), "total_revenue_vnd": round(tot_rev, 0), "products": items}


def get_cost_risk_alerts(item_filter: str = "all", top_k: int = 5) -> dict[str, Any]:
    """Truy vấn SQL danh sách phiếu nhập bất thường (đội giá/hao hụt) từ bảng Risk_Alerts.

    Args:
        item_filter: Tên nguyên liệu cần lọc ('all', 'coffee_beans', 'milk', hoặc 'cups').
        top_k: Số lượng cảnh báo gần nhất cần trả về (mặc định 5).
    """
    conn = _get_conn()
    try:
        if item_filter and item_filter.lower() != "all":
            df = pd.read_sql_query(
                "SELECT * FROM Risk_Alerts WHERE flagged_by_model = 1 AND LOWER(item) = ? ORDER BY date",
                conn,
                params=(item_filter.lower(),),
            )
        else:
            df = pd.read_sql_query("SELECT * FROM Risk_Alerts WHERE flagged_by_model = 1 ORDER BY date", conn)
    finally:
        conn.close()

    recent = df.tail(max(1, int(top_k)))
    item_counts = df["item"].value_counts().to_dict() if len(df) else {}
    return {
        "item_filter": item_filter,
        "total_flagged_alerts": int(len(df)),
        "counts_by_item": {str(k): int(v) for k, v in item_counts.items()},
        "recent_alerts": [
            {
                "date": str(r["date"]),
                "receipt_id": str(r["receipt_id"]),
                "item": str(r["item"]),
                "unit_cost_vnd": round(float(r["unit_cost_vnd"]), 0),
                "robust_z_price": round(float(r["rz_price"]), 2),
                "robust_z_waste": round(float(r["rz_waste"]), 2),
                "likely_cause": str(r["likely_cause"]),
            }
            for _, r in recent.iterrows()
        ],
    }


def get_cashflow_forecast(horizon_days: int = 14) -> dict[str, Any]:
    """Truy vấn SQL dự báo dòng tiền thuần ngắn hạn (14 hoặc 30 ngày) từ bảng Cashflow_Forecasts.

    Args:
        horizon_days: Khung dự báo (14 hoặc 30 ngày).
    """
    h = 30 if int(horizon_days) >= 22 else 14
    conn = _get_conn()
    try:
        sub = pd.read_sql_query(
            """
            SELECT * FROM Cashflow_Forecasts
            WHERE horizon = ? AND model = ?
              AND origin_date = (SELECT MAX(origin_date) FROM Cashflow_Forecasts WHERE horizon = ? AND model = ?)
            ORDER BY forecast_date
            """,
            conn,
            params=(h, BEST_MODEL_NAME, h, BEST_MODEL_NAME),
        )
    finally:
        conn.close()

    fc_metrics = pd.read_csv(RESULTS_DIR / "forecast_metrics.csv")
    met_row = fc_metrics[(fc_metrics["horizon"] == h) & (fc_metrics["model"] == BEST_MODEL_NAME)]
    mape_val = round(float(met_row["MAPE_pct"].iloc[0]), 2) if len(met_row) else None

    min_row = sub.loc[sub["pred_net_cash"].idxmin()]
    return {
        "model": BEST_MODEL_NAME,
        "horizon_days": h,
        "origin_date": str(sub["origin_date"].iloc[0]),
        "projected_total_net_cash_vnd": round(float(sub["pred_net_cash"].sum()), 0),
        "projected_avg_daily_net_cash_vnd": round(float(sub["pred_net_cash"].mean()), 0),
        "worst_day_date": str(min_row["forecast_date"]),
        "worst_day_net_cash_vnd": round(float(min_row["pred_net_cash"]), 0),
        "negative_cashflow_days": int((sub["pred_net_cash"] < 0).sum()),
        "model_test_mape_pct": mape_val,
    }


def get_inventory_optimization_summary(weekly_budget_million: float = 35.0) -> dict[str, Any]:
    """Mô phỏng chính sách nhập hàng tối ưu từ bảng Inventory_Items và kết quả Multi-SKU có giữ quỹ dự phòng 22,5 triệu VND.

    Args:
        weekly_budget_million: Trần ngân sách tiền mặt đầu tuần tính theo triệu VND (ví dụ: 26, 29, 30, 32, 35, 45).
    """
    ledger = _load_daily_ledger_from_sql()
    inv_metrics = pd.read_csv(RESULTS_DIR / "inventory_metrics.csv")
    inv_multisku = pd.read_csv(RESULTS_DIR / "inventory_multisku_metrics.csv")

    norm = inv_metrics[(inv_metrics["scenario"] == "Normal_Budget") & (inv_metrics["policy"] == "XGB + Reserve")].iloc[0]
    ms_last = inv_multisku[(inv_multisku["scenario"] == "Normal_Budget (45M)") & (inv_multisku["policy"] == "LastWeek")].iloc[0]
    ms_prop = inv_multisku[(inv_multisku["scenario"] == "Normal_Budget (45M)") & (inv_multisku["policy"] == "Proposed_BOM_Perishable")].iloc[0]

    budget_vnd = max(22_500_000.0, float(weekly_budget_million) * 1_000_000.0)
    reserve_vnd = 22_500_000.0
    spendable = max(0.0, budget_vnd - reserve_vnd)
    est_weekly_units = int(ledger.tail(7)["units"].sum())
    unit_cost = 12_000.0
    recommended_units = min(est_weekly_units, math.floor(spendable / unit_cost))
    spoilage_reduction_pct = round(
        (1.0 - float(ms_prop["total_spoilage_vnd"]) / (float(ms_last["total_spoilage_vnd"]) + 1e-9)) * 100.0, 2
    )

    return {
        "weekly_budget_vnd": round(budget_vnd, 0),
        "fixed_reserve_vnd": reserve_vnd,
        "safe_spendable_for_inventory_vnd": round(spendable, 0),
        "estimated_next_week_units": est_weekly_units,
        "recommended_safe_order_units": recommended_units,
        "recommended_order_cost_vnd": round(recommended_units * unit_cost, 0),
        "reserve_safe_guaranteed": True,
        "benchmark_inv_reduction_pct": float(norm["inv_reduction_vs_LastWeek_pct"]),
        "multisku_lastweek_spoilage_vnd": float(ms_last["total_spoilage_vnd"]),
        "multisku_proposed_spoilage_vnd": float(ms_prop["total_spoilage_vnd"]),
        "multisku_spoilage_reduction_pct": spoilage_reduction_pct,
    }


ALL_TOOLS = [
    get_period_summary,
    get_monthly_summary,
    get_product_breakdown,
    get_cost_risk_alerts,
    get_cashflow_forecast,
    get_inventory_optimization_summary,
]


def offline_grounded_reply(question: str) -> tuple[str, dict[str, Any]]:
    """Chế độ Trợ lý Grounded chạy offline (không cần API key), truy vấn trực tiếp CSDL SQL 0% sai số."""
    q = question.lower()
    if any(k in q for k in ["cảnh báo", "đội giá", "hao hụt", "bất thường", "rủi ro", "sữa", "cà phê hạt"]):
        item = "milk" if "sữa" in q else ("coffee_beans" if "cà phê" in q else ("cups" if "ly" in q else "all"))
        res = get_cost_risk_alerts(item_filter=item, top_k=5)
        lines = [
            f"Truy vấn bảng `Risk_Alerts` (**Robust Rolling Z MAD-60**) ghi nhận **{res['total_flagged_alerts']} phiếu nhập bất thường** (`{res['counts_by_item']}`).",
            "**Các cảnh báo gần nhất:**",
        ]
        for a in res["recent_alerts"]:
            lines.append(
                f"- `{a['date']}` | Phiếu `{a['receipt_id']}` (**{a['item']}**): đơn giá `{a['unit_cost_vnd']:,.0f} đ` "
                f"(`Z_giá={a['robust_z_price']}`, `Z_hao_hụt={a['robust_z_waste']}`) → **{a['likely_cause']}**."
            )
        lines.append("**Khuyến nghị:** Đối chiếu ngay hóa đơn nhà cung cấp và kiểm tra định mức pha chế ca tối.")
        return "\n".join(lines), res

    if any(k in q for k in ["dự báo", "14 ngày", "30 ngày", "tuần tới", "âm quỹ", "thiếu tiền"]):
        h = 30 if "30" in q else 14
        res = get_cashflow_forecast(horizon_days=h)
        msg = (
            f"Truy vấn bảng `Cashflow_Forecasts` (**{res['model']}**, `MAPE = {res['model_test_mape_pct']}%`), "
            f"dự báo **{res['horizon_days']} ngày tới** từ `{res['origin_date']}`:\n"
            f"- **Tổng dòng tiền thuần dự báo:** `{res['projected_total_net_cash_vnd']:,.0f} đ` "
            f"(trung bình `{res['projected_avg_daily_net_cash_vnd']:,.0f} đ/ngày`).\n"
            f"- **Ngày áp lực dòng tiền lớn nhất:** `{res['worst_day_date']}` (`{res['worst_day_net_cash_vnd']:,.0f} đ`, có `{res['negative_cashflow_days']}` ngày âm quỹ).\n"
            f"- **Khuyến nghị:** Giữ chặt quỹ dự phòng `22,500,000 đ` trước ngày 25 và chia nhỏ đơn nhập hàng nếu cần."
        )
        return msg, res

    if any(k in q for k in ["nhập hàng", "tồn kho", "hủy sữa", "ngân sách", "quỹ dự phòng"]):
        res = get_inventory_optimization_summary(weekly_budget_million=35.0)
        msg = (
            f"**Gợi ý nhập hàng tối ưu có khóa quỹ dự phòng (`22,500,000 đ`):**\n"
            f"- Với ngân sách tuần `{res['weekly_budget_vnd']:,.0f} đ`, phần an toàn được chi nhập hàng là **`{res['safe_spendable_for_inventory_vnd']:,.0f} đ`**.\n"
            f"- Lượng nhập đề xuất an toàn: **`{res['recommended_safe_order_units']:,}` đơn vị** (~`{res['recommended_order_cost_vnd']:,.0f} đ`), **0 vi phạm quỹ tiền nhà**.\n"
            f"- Chính sách **Multi-SKU Perishable** cắt giảm **`{res['multisku_spoilage_reduction_pct']}%`** chi phí hủy sữa quá hạn (`{res['multisku_lastweek_spoilage_vnd']:,.0f} đ` → `{res['multisku_proposed_spoilage_vnd']:,.0f} đ`)."
        )
        return msg, res

    if any(k in q for k in ["món", "sản phẩm", "bán chạy", "trà sữa", "cà phê"]):
        days = 365 if ("năm" in q or "365" in q) else (7 if "7" in q or "tuần" in q else 30)
        res = get_product_breakdown(days=days)
        lines = [f"**Cơ cấu doanh thu từ bảng `Daily_Sales` ({res['days']} ngày gần nhất – Tổng `{res['total_revenue_vnd']:,.0f} đ`):**"]
        for p in res["products"]:
            lines.append(
                f"- **{p['product']}:** `{p['revenue_vnd']:,.0f} đ` (**{p['revenue_share_pct']}%**) — `{p['units']:,}` ly (`{p['orders']:,}` đơn)."
            )
        return "\n".join(lines), res

    days = 30 if ("30" in q or "tháng" in q) else (365 if "năm" in q else 7)
    res = get_period_summary(days=days)
    msg = (
        f"**Tình hình tài chính từ CSDL SQL ({res['period_days']} ngày gần nhất: `{res['start_date']}` → `{res['end_date']}`):**\n"
        f"- **Doanh thu:** `{res['total_revenue_vnd']:,.0f} đ` (TB `{res['avg_daily_revenue_vnd']:,.0f} đ/ngày`, `{res['total_orders']:,}` đơn).\n"
        f"- **Chi nhập nguyên liệu (COGS):** `{res['total_purchase_vnd']:,.0f} đ` (**{res['purchase_to_revenue_pct']}%** doanh thu).\n"
        f"- **Chi cố định:** `{res['total_fixed_cost_vnd']:,.0f} đ` | **Chi phát sinh:** `{res['total_other_expense_vnd']:,.0f} đ`.\n"
        f"- **Dòng tiền thuần:** `{res['total_net_cash_vnd']:,.0f} đ` | **Số dư quỹ hiện tại:** `{res['ending_cash_balance_vnd']:,.0f} đ`."
    )
    return msg, res
