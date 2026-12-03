"""Pipeline Tự động Chuẩn MLOps (Data Quality Gate + Định kỳ 7 ngày + Drift Trigger + Validation Guardrail).

Luồng kiểm soát thông minh khi có dữ liệu mới vào microfin.db:
1. Tầng 3 (Quét rủi ro chi phí Robust Rolling Z MAD-60): Luôn chạy tức thì (< 0,05s) cho mọi phiếu nhập mới.
2. Tầng 2 (Dự báo dòng tiền): KHÔNG train bừa bãi mỗi lần nộp file — chỉ tự động train lại khi thỏa mãn:
   - Qua Cửa 1 (Data Quality Gate): Đủ >= 90 ngày dữ liệu sạch.
   - Qua Cửa 2 (Định kỳ / Drift Trigger): Đã qua >= 7 ngày kể từ lần train gần nhất, HOẶC sai số thực tế
     so với dự báo cũ lệch > 15% (Concept Drift), HOẶC chạy lịch định kỳ tuần (--force).
   - Qua Cửa 3 (Validation Guardrail): Kiểm tra mô hình mới trên 14 ngày gần nhất đạt Val MAPE < 25%
     thì mới cho phép lưu vào bảng Cashflow_Forecasts.

Chạy định kỳ tự động (Cron / Task Scheduler / GitHub Actions):
    python d:\\NCKH\\auto_pipeline.py --force
"""

from __future__ import annotations

import argparse
import sqlite3
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "microfin.db"

BEST_MODEL_NAME = "Ensemble (Ridge+XGB+LGBM)"
MIN_DAYS_FOR_ML = 90
RETRAIN_CADENCE_DAYS = 7       # Định kỳ train lại mỗi 7 ngày mới
DRIFT_MAPE_THRESHOLD = 15.0    # Kích hoạt train sớm nếu dự báo lệch > 15%
MAX_ACCEPTABLE_VAL_MAPE = 25.0 # Chốt chặn chất lượng trước khi lưu mô hình mới
ROBUST_Z_THRESHOLD = 2.70      # Ngưỡng F1.5 đã chọn trên Validation (F1 = 92%)

FEATURE_COLS = [
    "dow", "dom", "month", "is_weekend", "sin_doy", "cos_doy",
    "is_rent_day", "is_wage_day",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_7",
]


def _make_features(df_in: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = df_in[["date", target_col]].sort_values("date").copy()
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
    df["sin_doy"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    df["is_rent_day"] = (df["dom"] == 25).astype(int)
    df["is_wage_day"] = (df["dom"] == 28).astype(int)
    for lag in [1, 7, 14, 28]:
        df[f"lag_{lag}"] = df[target_col].shift(lag)
    df["roll_mean_7"] = df[target_col].shift(1).rolling(7).mean()
    df["roll_mean_28"] = df[target_col].shift(1).rolling(28).mean()
    df["roll_std_7"] = df[target_col].shift(1).rolling(7).std()
    return df


def _estimate_known_fixed(d: pd.Timestamp) -> float:
    if d.day == 25:
        return 22_500_000.0
    if d.day == 28:
        return 8_000_000.0
    return 0.0


def _recursive_predict(hist: pd.DataFrame, future_dates: pd.DatetimeIndex, models: list, target_col: str) -> np.ndarray:
    work = hist[["date", target_col]].sort_values("date").reset_index(drop=True).copy()
    preds = []
    for fd in future_dates:
        tmp = pd.concat([work, pd.DataFrame({"date": [fd], target_col: [np.nan]})], ignore_index=True)
        feat = _make_features(tmp, target_col)
        x_next = feat.iloc[[-1]][FEATURE_COLS].fillna(0.0)
        yhat = float(np.mean([m.predict(x_next)[0] for m in models]))
        preds.append(yhat)
        work = pd.concat([work, pd.DataFrame({"date": [fd], target_col: [yhat]})], ignore_index=True)
    return np.array(preds)


def _load_daily_from_db(conn: sqlite3.Connection) -> pd.DataFrame:
    s = pd.read_sql_query(
        "SELECT date, SUM(revenue_vnd) AS revenue, SUM(quantity) AS units FROM Daily_Sales GROUP BY date ORDER BY date",
        conn,
    )
    e = pd.read_sql_query(
        """
        SELECT date,
               SUM(CASE WHEN category='purchase' THEN amount_vnd ELSE 0 END) AS purchase,
               SUM(CASE WHEN category='fixed'    THEN amount_vnd ELSE 0 END) AS fixed,
               SUM(CASE WHEN category='other'    THEN amount_vnd ELSE 0 END) AS other
        FROM Expense_Logs GROUP BY date ORDER BY date
        """,
        conn,
    )
    df = pd.merge(s, e, on="date", how="outer").fillna(0.0).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df["op_cash_ex_fixed"] = df["revenue"] - df["purchase"] - df["other"]
    df["net_cash"] = df["op_cash_ex_fixed"] - df["fixed"]
    return df


def _normalize_item_code(item_text: str) -> str:
    t = item_text.lower()
    if any(k in t for k in ["coffee_beans", "cà phê hạt", "ca phe hat"]):
        return "coffee_beans"
    if any(k in t for k in ["milk", "sữa", "sua"]):
        return "milk"
    if any(k in t for k in ["cups", "ly", "nắp", "nap"]):
        return "cups"
    return item_text.strip()


def _check_drift(conn: sqlite3.Connection, daily: pd.DataFrame) -> float | None:
    """Đo sai số thực tế vs. dự báo gần nhất trên các ngày mới phát sinh để phát hiện Concept Drift."""
    fc = pd.read_sql_query(
        """
        SELECT forecast_date, pred_net_cash FROM Cashflow_Forecasts
        WHERE horizon = 14 AND model = ?
          AND origin_date = (SELECT MAX(origin_date) FROM Cashflow_Forecasts WHERE horizon = 14 AND model = ?)
        """,
        conn,
        params=(BEST_MODEL_NAME, BEST_MODEL_NAME),
    )
    if len(fc) == 0:
        return None
    fc["date"] = pd.to_datetime(fc["forecast_date"])
    merged = pd.merge(fc, daily[["date", "net_cash"]], on="date", how="inner")
    merged = merged[merged["net_cash"].abs() >= 100_000.0]
    if len(merged) < 3:
        return None
    return float(np.mean(np.abs((merged["net_cash"] - merged["pred_net_cash"]) / merged["net_cash"])) * 100.0)


def _scan_new_risk_alerts(conn: sqlite3.Connection, daily: pd.DataFrame) -> int:
    """Tầng 3: Luôn quét tức thì các phiếu nhập mới bằng Robust Rolling Z (MAD-60)."""
    cur = conn.cursor()
    exp_purch = pd.read_sql_query(
        "SELECT date, receipt_id, item, quantity, unit_cost_vnd, source FROM Expense_Logs WHERE category = 'purchase' ORDER BY date, id",
        conn,
    )
    new_alerts_added = 0
    if len(exp_purch) == 0:
        return 0

    exp_purch["item_norm"] = exp_purch["item"].map(_normalize_item_code)
    units_map = daily.set_index(daily["date"].dt.strftime("%Y-%m-%d"))["units"].to_dict()
    exp_purch["daily_units"] = exp_purch["date"].map(units_map).replace(0, np.nan)
    exp_purch["qty_per_unit"] = exp_purch["quantity"] / exp_purch["daily_units"]

    existing_ids = {r[0] for r in cur.execute("SELECT receipt_id FROM Risk_Alerts").fetchall()}
    uploaded_rows = exp_purch[(exp_purch["source"] == "uploaded") & (~exp_purch["receipt_id"].isin(existing_ids))]

    for _, row in uploaded_rows.iterrows():
        item_c = row["item_norm"]
        hist_item = exp_purch[(exp_purch["item_norm"] == item_c) & (exp_purch["date"] < row["date"])].tail(60)
        if len(hist_item) < 5:
            continue
        med_p = float(hist_item["unit_cost_vnd"].median())
        mad_p = float(np.median(np.abs(hist_item["unit_cost_vnd"] - med_p)))
        rz_p = (float(row["unit_cost_vnd"]) - med_p) / (1.4826 * mad_p + 1e-9)

        valid_q = hist_item["qty_per_unit"].dropna()
        if len(valid_q) >= 5 and pd.notna(row["qty_per_unit"]):
            med_w = float(valid_q.median())
            mad_w = float(np.median(np.abs(valid_q - med_w)))
            rz_w = (float(row["qty_per_unit"]) - med_w) / (1.4826 * mad_w + 1e-9)
        else:
            rz_w = 0.0

        flagged = int(max(rz_p, rz_w) >= ROBUST_Z_THRESHOLD)
        cause = "Đội giá nhập" if rz_p >= rz_w else "Hao hụt nguyên liệu"
        cur.execute(
            """
            INSERT INTO Risk_Alerts (date, receipt_id, item, unit_cost_vnd, rz_price, rz_waste, is_anomaly_gt, flagged_by_model, likely_cause)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """,
            (row["date"], row["receipt_id"], item_c, float(row["unit_cost_vnd"]), round(rz_p, 2), round(rz_w, 2), flagged, cause),
        )
        if flagged:
            new_alerts_added += 1
    return new_alerts_added


def run_auto_retrain_and_scan(db_path: Path = DB_PATH, force_retrain: bool = False) -> dict[str, Any]:
    """Chạy quét rủi ro tức thì + Kiểm tra điều kiện định kỳ/drift trước khi quyết định train lại Tầng 2."""
    t0 = time.time()
    conn = sqlite3.connect(db_path)
    try:
        daily = _load_daily_from_db(conn)
        n_days = len(daily)
        latest_date = daily["date"].max()
        latest_date_str = latest_date.strftime("%Y-%m-%d")

        # Luôn chạy Tầng 3 tức thì (< 0.05s) cho mọi phiếu nhập mới
        new_alerts_added = _scan_new_risk_alerts(conn, daily)

        # Kiểm tra lần train gần nhất trong Cashflow_Forecasts
        cur = conn.cursor()
        row_org = cur.execute(
            "SELECT MAX(origin_date) FROM Cashflow_Forecasts WHERE model = ?", (BEST_MODEL_NAME,)
        ).fetchone()
        last_origin_str = row_org[0] if row_org and row_org[0] else None
        days_since_last_train = (
            int((latest_date - pd.to_datetime(last_origin_str)).days) if last_origin_str else 999
        )
        # Mốc origin test cũ kết thúc 17/12/2025 (cách 31/12 14 ngày) -> so sánh theo số ngày mới vượt mốc 31/12 nếu chưa từng live-train
        drift_mape = _check_drift(conn, daily)

        # CỬA 1 & CỬA 2: Quyết định có cần train lại Tầng 2 không
        should_retrain = False
        trigger_reason = ""
        if n_days < MIN_DAYS_FOR_ML:
            trigger_reason = f"Chưa đủ {MIN_DAYS_FOR_ML} ngày lịch sử (hiện có {n_days} ngày — dùng dự phòng an toàn)"
        elif force_retrain:
            should_retrain = True
            trigger_reason = "Lịch định kỳ hàng tuần (Scheduled)"
        elif days_since_last_train >= RETRAIN_CADENCE_DAYS and latest_date_str > "2025-12-31":
            # Chỉ tự động retrain khi đã tích lũy đủ >= 7 ngày mới so với lần train trước (hoặc mốc gốc 31/12)
            days_past_baseline = int((latest_date - pd.Timestamp("2025-12-31")).days)
            if last_origin_str and last_origin_str > "2025-12-31":
                should_retrain = days_since_last_train >= RETRAIN_CADENCE_DAYS
            else:
                should_retrain = days_past_baseline >= RETRAIN_CADENCE_DAYS
            if should_retrain:
                trigger_reason = f"Đủ chu kỳ định kỳ {RETRAIN_CADENCE_DAYS} ngày mới"
            else:
                remain = RETRAIN_CADENCE_DAYS - days_past_baseline
                trigger_reason = f"Chưa đến kỳ huấn luyện tuần (còn {remain} ngày mới nữa)"
        elif drift_mape is not None and drift_mape > DRIFT_MAPE_THRESHOLD:
            should_retrain = True
            trigger_reason = f"Phát hiện biến động sai số Drift (MAPE thực tế = {drift_mape:.1f}% > {DRIFT_MAPE_THRESHOLD:.0f}%)"
        else:
            remain = max(1, RETRAIN_CADENCE_DAYS - max(0, days_since_last_train))
            trigger_reason = f"Mô hình dự báo vẫn ổn định (còn {remain} ngày nữa đến kỳ huấn luyện tuần)"

        retrained_applied = False
        val_mape_check = None

        if should_retrain:
            # CỬA 3: Validation Guardrail trên 14 ngày gần nhất trước khi cho lưu
            val_hist = daily.iloc[:-14].copy()
            val_fut = daily.iloc[-14:].copy()
            f_val = _make_features(val_hist, "op_cash_ex_fixed").dropna().reset_index(drop=True)
            m_r = Ridge(alpha=10.0, random_state=42).fit(f_val[FEATURE_COLS], f_val["op_cash_ex_fixed"])
            m_h = HistGradientBoostingRegressor(max_iter=100, max_depth=3, learning_rate=0.05, random_state=42).fit(
                f_val[FEATURE_COLS], f_val["op_cash_ex_fixed"]
            )
            val_pred_op = _recursive_predict(val_hist, pd.DatetimeIndex(val_fut["date"]), [m_r, m_h], "op_cash_ex_fixed")
            val_pred_net = val_pred_op - val_fut["fixed"].values
            # Baseline Champion (Mean28) trên cùng khung validation 14 ngày để so sánh Champion vs. Challenger
            base_m28_op = np.full(len(val_fut), float(val_hist["op_cash_ex_fixed"].tail(28).mean()))
            base_m28_net = base_m28_op - val_fut["fixed"].values
            mask = np.abs(val_fut["net_cash"].values) >= 100_000.0
            if mask.sum() > 0:
                val_mape_check = float(
                    np.mean(np.abs((val_fut["net_cash"].values[mask] - val_pred_net[mask]) / val_fut["net_cash"].values[mask])) * 100.0
                )
                base_mape_check = float(
                    np.mean(np.abs((val_fut["net_cash"].values[mask] - base_m28_net[mask]) / val_fut["net_cash"].values[mask])) * 100.0
                )
            else:
                val_mape_check, base_mape_check = 0.0, 0.0

            if val_mape_check <= MAX_ACCEPTABLE_VAL_MAPE and val_mape_check <= (base_mape_check + 2.0):
                # Đạt chốt kiểm định -> Huấn luyện trên toàn bộ dữ liệu đến ngày mới nhất và cập nhật CSDL
                feat_all = _make_features(daily, "op_cash_ex_fixed").dropna().reset_index(drop=True)
                X_tr, y_tr = feat_all[FEATURE_COLS], feat_all["op_cash_ex_fixed"]
                ridge = Ridge(alpha=10.0, random_state=42).fit(X_tr, y_tr)
                hgb = HistGradientBoostingRegressor(max_iter=100, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr, y_tr)

                cur.execute(
                    "DELETE FROM Cashflow_Forecasts WHERE origin_date = ? AND model = ?",
                    (latest_date_str, BEST_MODEL_NAME),
                )
                for horizon in (14, 30):
                    fut_dates = pd.date_range(latest_date + pd.Timedelta(days=1), periods=horizon, freq="D")
                    pred_op = _recursive_predict(daily, fut_dates, [ridge, hgb], "op_cash_ex_fixed")
                    for fd, op_hat in zip(fut_dates, pred_op):
                        fk = _estimate_known_fixed(fd)
                        pred_net = float(op_hat - fk)
                        cur.execute(
                            """
                            INSERT INTO Cashflow_Forecasts (horizon, origin_date, forecast_date, model, actual_net_cash, pred_net_cash, fixed_known)
                            VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (horizon, latest_date_str, fd.strftime("%Y-%m-%d"), BEST_MODEL_NAME, pred_net, pred_net, fk),
                        )
                retrained_applied = True
            else:
                trigger_reason = (
                    f"Từ chối cập nhật mô hình mới (Challenger MAPE={val_mape_check:.1f}% "
                    f"so với Baseline={base_mape_check:.1f}%, ngưỡng tối đa {MAX_ACCEPTABLE_VAL_MAPE:.0f}%)"
                )

        conn.commit()
        elapsed = round(time.time() - t0, 2)
        return {
            "status": "ok",
            "retrained": retrained_applied,
            "reason": trigger_reason,
            "val_mape_pct": round(val_mape_check, 2) if val_mape_check is not None else None,
            "days_in_db": n_days,
            "latest_origin_date": latest_date_str if retrained_applied else (last_origin_str or latest_date_str),
            "new_risk_alerts_flagged": new_alerts_added,
            "elapsed_seconds": elapsed,
            "updated_at": datetime.now().strftime("%H:%M:%S %d/%m/%Y"),
        }
    finally:
        conn.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy pipeline tự động MicroFin")
    parser.add_argument("--force", action="store_true", help="Ép chạy huấn luyện lại theo lịch định kỳ")
    args = parser.parse_args()
    print("Auto-pipeline result:", run_auto_retrain_and_scan(force_retrain=args.force))
