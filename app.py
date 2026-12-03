r"""Web Demo MicroFin – Trợ lý Quản trị Dòng tiền & Chi phí Hộ kinh doanh.

Chạy bằng lệnh:
    streamlit run d:\NCKH\app.py
"""

from __future__ import annotations

import os
import sqlite3

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
import streamlit as st

from copilot_tools import (
    ALL_TOOLS,
    BEST_MODEL_NAME,
    _load_tables,
    get_cashflow_forecast,
    get_cost_risk_alerts,
    get_db_table_counts,
    get_inventory_optimization_summary,
    get_period_summary,
    get_product_breakdown,
    offline_grounded_reply,
)
from init_db import ALLOWED_TABLES, DB_PATH, ingest_uploaded_transactions, init_database

st.set_page_config(
    page_title="MicroFin — Quản trị Dòng tiền Hộ kinh doanh",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Phong cách tối giản, gọn gàng kiểu phần mềm tài chính hiện đại ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
        color: #0f172a;
    }
    .stApp {
        background-color: #f8fafc;
    }
    .block-container {
        padding-top: 2.0rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.5rem;
    }
    /* Chỉ ẩn đúng cụm nút Share/GitHub/Deploy, giữ nguyên nút mở menu sidebar trên điện thoại */
    #MainMenu { visibility: hidden; }
    footer { visibility: hidden; }
    [data-testid="stToolbarActions"] { display: none !important; }
    [data-testid="stAppDeployButton"] { display: none !important; }
    [data-testid="stDecoration"] { display: none !important; }
    header[data-testid="stHeader"] { background: transparent !important; }
    [data-testid="stHeaderActionElements"] { display: none !important; }

    /* Tiêu đề gọn */
    h1 {
        font-size: 1.55rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        color: #0f172a;
        margin-bottom: 0.25rem !important;
    }
    h2, h3 {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: #1e293b;
        margin-top: 0.25rem !important;
    }
    /* Thẻ KPI tối giản */
    div[data-testid="metric-container"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        color: #64748b !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.45rem !important;
        font-weight: 600 !important;
        color: #0f172a !important;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.78rem !important;
    }
    /* Khối nội dung trắng */
    .mf-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 1rem;
    }
    .mf-brand {
        font-size: 1.2rem;
        font-weight: 700;
        letter-spacing: -0.03em;
        color: #0f172a;
        margin-bottom: 2px;
    }
    .mf-brand span {
        color: #0f766e;
    }
    .mf-sub {
        font-size: 0.78rem;
        color: #64748b;
        margin-bottom: 1.1rem;
    }
    .mf-banner-warn {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 3px solid #d97706;
        border-radius: 8px;
        padding: 11px 14px;
        font-size: 0.86rem;
        color: #78350f;
        margin-top: 0.75rem;
    }
    .mf-pill-ok {
        display: inline-block;
        background: #f0fdfa;
        color: #0f766e;
        border: 1px solid #ccfbf1;
        border-radius: 999px;
        padding: 2px 10px;
        font-size: 0.74rem;
        font-weight: 500;
    }
    /* Bảng dữ liệu gọn hơn */
    div[data-testid="stDataFrame"] {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        overflow: hidden;
    }
    /* Nút gợi ý gọn */
    .stButton > button {
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        background-color: #ffffff;
        color: #334155;
        font-size: 0.83rem;
        font-weight: 500;
        padding: 0.42rem 0.75rem;
    }
    .stButton > button:hover {
        border-color: #0f766e;
        color: #0f766e;
        background-color: #f0fdfa;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Định dạng biểu đồ Matplotlib tối giản, hiện đại ---
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "axes.edgecolor": "#e2e8f0",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "text.color": "#0f172a",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    }
)

ITEM_LABELS = {
    "all": "Tất cả nguyên liệu",
    "coffee_beans": "Cà phê hạt",
    "milk": "Sữa tươi",
    "cups": "Ly & nắp",
}
PROD_LABELS = {
    "coffee": "Cà phê",
    "milk_tea": "Trà sữa",
    "other": "Món khác",
}


def fmt_vnd(val: float, compact: bool = False) -> str:
    if compact:
        if abs(val) >= 1_000_000_000:
            return f"{val / 1e9:,.2f} tỷ"
        if abs(val) >= 1_000_000:
            return f"{val / 1e6:,.1f} tr"
    return f"{val:,.0f} đ"


tables = _load_tables()
ledger = tables["ledger"]
fc_preds = tables["fc_preds"]
fc_metrics = tables["fc_metrics"]
anom_metrics = tables["anom_metrics"]
inv_items = tables["inv_items"]
inv_multisku = tables["inv_multisku"]
inv_sens = tables["inv_sens"]
db_counts = get_db_table_counts()

# --- SIDEBAR GỌN NHẸ ---
with st.sidebar:
    st.markdown('<div class="mf-brand">Micro<span>Fin</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="mf-sub">Quản trị dòng tiền & chi phí hộ kinh doanh</div>', unsafe_allow_html=True)

    page = st.radio(
        "Điều hướng",
        [
            "Tổng quan & Dự báo",
            "Rủi ro & Nhập hàng",
            "Trợ lý tài chính",
            "Dữ liệu & CSDL",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    with st.expander("Cài đặt kết nối", expanded=False):
        secret_key = ""
        try:
            secret_key = str(st.secrets.get("GEMINI_API_KEY", ""))
        except Exception:
            secret_key = ""
        default_key = secret_key or os.environ.get("GEMINI_API_KEY", "")
        gemini_key = st.text_input(
            "Gemini API Key",
            value=default_key,
            type="password",
            placeholder="Dán khóa API (tùy chọn)",
        )
        st.caption(
            "Trạng thái chat: "
            + ("Gemini 3.5 Flash-Lite" if gemini_key else "Nội bộ (truy vấn SQL trực tiếp)")
        )
        st.caption(f"CSDL SQLite: 5 bảng ({db_counts['Daily_Sales']:,} đơn hàng)")


# ==============================================================================
# 1. TỔNG QUAN & DỰ BÁO DÒNG TIỀN
# ==============================================================================
if page == "Tổng quan & Dự báo":
    head_l, head_r = st.columns([2.6, 1.6], vertical_alignment="bottom")
    with head_l:
        st.title("Tổng quan tài chính")
        max_dt = ledger["date"].max() if len(ledger) else pd.NaT
        dt_str = max_dt.strftime("%d/%m/%Y") if pd.notna(max_dt) else "Đang khởi tạo"
        st.caption(f"Kỳ dữ liệu cập nhật đến {dt_str}")
    with head_r:
        period_choice = st.segmented_control(
            "Kỳ",
            [7, 14, 30, 365],
            default=30,
            format_func=lambda d: "1 năm" if d == 365 else f"{d} ngày",
            label_visibility="collapsed",
        )
        if period_choice is None:
            period_choice = 30

    summary = get_period_summary(days=period_choice)
    fc14 = get_cashflow_forecast(horizon_days=14)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Doanh thu", fmt_vnd(summary["total_revenue_vnd"], compact=True), f"{summary['total_orders']:,} đơn hàng")
    c2.metric("Giá vốn nhập hàng", fmt_vnd(summary["total_purchase_vnd"], compact=True), f"{summary['purchase_to_revenue_pct']}% doanh thu")
    c3.metric("Dòng tiền thuần", fmt_vnd(summary["total_net_cash_vnd"], compact=True), f"TB {fmt_vnd(summary['avg_daily_revenue_vnd'], compact=True)}/ngày")
    c4.metric("Số dư quỹ hiện tại", fmt_vnd(summary["ending_cash_balance_vnd"], compact=True), f"Dự báo 14d: {fmt_vnd(fc14['projected_total_net_cash_vnd'], compact=True)}")

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    col_main, col_side = st.columns([2.3, 1.0], gap="medium")

    with col_main:
        tab_fc, tab_hist = st.tabs(["Dự báo dòng tiền 14–30 ngày", "Lịch sử thu – chi 90 ngày"])

        with tab_fc:
            h_sel = st.radio("Khung dự báo", [14, 30], horizontal=True, format_func=lambda x: f"{x} ngày tới", label_visibility="collapsed")
            sub_h = fc_preds[fc_preds["horizon"] == h_sel]
            last_org = sub_h["origin_date"].max()
            sub_org = sub_h[sub_h["origin_date"] == last_org]

            fig, ax = plt.subplots(figsize=(7.6, 3.3))
            ens = sub_org[sub_org["model"] == BEST_MODEL_NAME]
            max_hist_date = ledger["date"].max()
            # Chỉ vẽ đường Thực tế khi khung dự báo nằm trong quá khứ kiểm thử (chưa vượt ngày hiện tại)
            if len(ens) and ens["date"].max() <= max_hist_date:
                ax.plot(ens["date"], ens["actual_net_cash"] / 1e6, color="#0f172a", marker="o", markersize=3.5, linewidth=1.8, label="Thực tế")
            ax.plot(ens["date"], ens["pred_net_cash"] / 1e6, color="#0f766e", linestyle="--", marker="o" if (len(ens) and ens["date"].max() > max_hist_date) else None, markersize=3.2, linewidth=2.0, label="Dự báo (Ensemble)")

            m28 = sub_org[sub_org["model"] == "Mean28"]
            if len(m28):
                ax.plot(m28["date"], m28["pred_net_cash"] / 1e6, color="#cbd5e1", linestyle=":", linewidth=1.4, label="Trung bình 28 ngày")

            ax.axhline(0, color="#dc2626", linestyle="-", linewidth=0.7, alpha=0.5)
            ax.fill_between(ens["date"], ens["pred_net_cash"] / 1e6, 0, where=(ens["pred_net_cash"] < 0), color="#fee2e2", alpha=0.6)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f tr"))
            ax.grid(axis="y", color="#f1f5f9", linewidth=1)
            ax.legend(frameon=False, fontsize=8.5, loc="lower left")
            fig.autofmt_xdate(rotation=0, ha="center")
            plt.tight_layout()
            st.pyplot(fig, width="stretch")
            plt.close(fig)

            if fc14["negative_cashflow_days"] > 0:
                st.markdown(
                    f'<div class="mf-banner-warn"><strong>Lưu ý dòng tiền:</strong> Dự báo có '
                    f'<strong>{fc14["negative_cashflow_days"]} ngày</strong> chi vượt thu (cao điểm ngày '
                    f'<strong>{pd.to_datetime(fc14["worst_day_date"]).strftime("%d/%m/%Y")}</strong>: '
                    f'{fmt_vnd(fc14["worst_day_net_cash_vnd"])}) do trùng kỳ thanh toán tiền mặt bằng và điện. '
                    f'Khuyến nghị giữ tối thiểu <strong>22,5 triệu đ</strong> dự phòng.</div>',
                    unsafe_allow_html=True,
                )

            with st.expander(f"Chi tiết sai số các mô hình ({h_sel} ngày)"):
                m_tbl = fc_metrics[fc_metrics["horizon"] == h_sel][["model", "MAE", "MAPE_pct", "WAPE_pct"]].copy()
                m_tbl.columns = ["Mô hình", "MAE", "MAPE", "WAPE"]
                m_tbl["MAE"] = m_tbl["MAE"].map(lambda x: f"{x:,.0f} đ")
                m_tbl["MAPE"] = m_tbl["MAPE"].map(lambda x: f"{x:.2f}%")
                m_tbl["WAPE"] = m_tbl["WAPE"].map(lambda x: f"{x:.2f}%")
                st.dataframe(m_tbl, width="stretch", hide_index=True)

        with tab_hist:
            recent = ledger.tail(90)
            fig2, ax2 = plt.subplots(figsize=(7.6, 3.4))
            ax2.plot(recent["date"], recent["revenue"] / 1e6, color="#0f766e", linewidth=1.6, label="Doanh thu")
            ax2.fill_between(recent["date"], recent["revenue"] / 1e6, alpha=0.07, color="#0f766e")
            ax2.plot(recent["date"], recent["net_cash"] / 1e6, color="#475569", linewidth=1.3, label="Dòng tiền thuần")
            ax2.axhline(0, color="#dc2626", linestyle="--", linewidth=0.7, alpha=0.5)
            ax2.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f tr"))
            ax2.grid(axis="y", color="#f1f5f9", linewidth=1)
            ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
            plt.tight_layout()
            st.pyplot(fig2, width="stretch")
            plt.close(fig2)

    with col_side:
        st.subheader("Cơ cấu doanh thu")
        pb = get_product_breakdown(days=period_choice)
        df_pb = pd.DataFrame(pb["products"])
        df_pb["label"] = df_pb["product"].map(lambda x: PROD_LABELS.get(x, x))

        fig3, ax3 = plt.subplots(figsize=(4.2, 2.7))
        bars = ax3.barh(df_pb["label"][::-1], df_pb["revenue_share_pct"][::-1], color=["#94a3b8", "#334155", "#0f766e"][:len(df_pb)], height=0.52)
        ax3.set_xlim(0, 72)
        ax3.xaxis.set_visible(False)
        ax3.spines["bottom"].set_visible(False)
        for bar, pct in zip(bars, df_pb["revenue_share_pct"][::-1]):
            ax3.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2, f"{pct:.1f}%", va="center", fontsize=9, fontweight="600", color="#1e293b")
        plt.tight_layout()
        st.pyplot(fig3, width="stretch")
        plt.close(fig3)

        pb_show = df_pb[["label", "units", "revenue_vnd"]].copy()
        pb_show.columns = ["Nhóm món", "Số ly", "Doanh thu"]
        pb_show["Doanh thu"] = pb_show["Doanh thu"].map(lambda x: fmt_vnd(x, compact=True))
        st.dataframe(pb_show, width="stretch", hide_index=True)


# ==============================================================================
# 2. RỦI RO CHI PHÍ & KẾ HOẠCH NHẬP HÀNG
# ==============================================================================
elif page == "Rủi ro & Nhập hàng":
    st.title("Cảnh báo rủi ro & Kế hoạch nhập hàng")
    st.caption("Kiểm soát bất thường đơn giá, hao hụt nguyên liệu và tối ưu lượng nhập giữ quỹ dự phòng.")

    tab_risk, tab_inv = st.tabs(["Cảnh báo chi phí", "Kế hoạch nhập hàng"])

    with tab_risk:
        best_anom = anom_metrics.sort_values("F1", ascending=False).iloc[0]
        k1, k2, k3 = st.columns(3)
        k1.metric("Phiếu bị cảnh báo", f"{int(best_anom['TP'] + best_anom['FP'])} phiếu", f"Bắt trúng {int(best_anom['TP'])}/25 sự kiện thật")
        k2.metric("Độ tin cậy cảnh báo", f"{best_anom['Precision']*100:.1f}%", "Robust Z (MAD-60)")
        k3.metric("F1-Score kiểm thử", f"{best_anom['F1']*100:.1f}%", f"PR-AUC {best_anom['PR_AUC']:.3f}")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        item_opt = st.segmented_control(
            "Lọc nguyên liệu",
            ["all", "coffee_beans", "milk", "cups"],
            default="all",
            format_func=lambda k: ITEM_LABELS[k],
            label_visibility="collapsed",
        )
        if item_opt is None:
            item_opt = "all"

        alerts_data = get_cost_risk_alerts(item_filter=item_opt, top_k=30)
        if alerts_data["recent_alerts"]:
            df_al = pd.DataFrame(alerts_data["recent_alerts"])
            df_al["item"] = df_al["item"].map(lambda x: ITEM_LABELS.get(x, x))
            df_al["unit_cost_vnd"] = df_al["unit_cost_vnd"].map(lambda x: f"{x:,.0f} đ")
            df_al = df_al[["date", "receipt_id", "item", "unit_cost_vnd", "likely_cause", "robust_z_price", "robust_z_waste"]]
            df_al.columns = ["Ngày", "Mã phiếu", "Nguyên liệu", "Đơn giá nhập", "Nguyên nhân nghi ngờ", "Z giá", "Z hao hụt"]
            st.dataframe(df_al, width="stretch", hide_index=True)
        else:
            st.info("Không có phiếu nhập bất thường cho nguyên liệu đã chọn.")

    with tab_inv:
        s_col, _ = st.columns([2, 1])
        with s_col:
            budget_m = st.slider(
                "Ngân sách tiền mặt khả dụng đầu tuần (triệu VND)",
                min_value=24.0,
                max_value=50.0,
                value=35.0,
                step=1.0,
            )
        opt = get_inventory_optimization_summary(weekly_budget_million=budget_m)

        i1, i2, i3, i4 = st.columns(4)
        i1.metric("Quỹ dự phòng giữ lại", "22,5 tr", "Mặt bằng & điện")
        i2.metric("Ngân sách nhập an toàn", fmt_vnd(opt["safe_spendable_for_inventory_vnd"], compact=True), "0 tuần vi phạm quỹ")
        i3.metric("Lượng nhập tuần tới", f"{opt['recommended_safe_order_units']:,} đv", fmt_vnd(opt["recommended_order_cost_vnd"], compact=True))
        i4.metric("Giảm hủy sữa quá hạn", f"-{opt['multisku_spoilage_reduction_pct']}%", "Chính sách Đa SKU")

        st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
        left_i, right_i = st.columns([1.15, 1.0], gap="medium")

        with left_i:
            st.subheader("Hiệu quả kiểm soát hàng dễ hỏng (Đa SKU)")
            ms_disp = inv_multisku.copy()
            ms_disp["scenario"] = ms_disp["scenario"].replace({"Normal_Budget (45M)": "Đủ vốn (45 tr)", "Tight_Budget (30M)": "Kẹt vốn (30 tr)"})
            ms_disp["policy"] = ms_disp["policy"].replace(
                {
                    "LastWeek": "Theo tuần trước",
                    "XGB_Proportional_Cut": "Dự báo cắt đều",
                    "Proposed_BOM_Perishable": "Đề xuất (BOM + Hạn dùng)",
                }
            )
            ms_disp["avg_inv_vnd"] = ms_disp["avg_inv_vnd"].map(lambda x: f"{x:,.0f} đ")
            ms_disp["total_spoilage_vnd"] = ms_disp["total_spoilage_vnd"].map(lambda x: f"{x:,.0f} đ")
            ms_disp["bottleneck_fill_rate_pct"] = ms_disp["bottleneck_fill_rate_pct"].map(lambda x: f"{x:.1f}%")
            ms_disp.columns = ["Kịch bản", "Chính sách", "Tồn kho TB", "Hủy sữa quá hạn", "Đáp ứng đơn", "Vi phạm quỹ"]
            st.dataframe(ms_disp, width="stretch", hide_index=True)

        with right_i:
            st.subheader("Tỷ lệ đáp ứng đơn theo ngân sách tuần")
            fig_s, ax_s = plt.subplots(figsize=(5.5, 3.0))
            for pol, label, color, ls in [
                ("LastWeek", "Nhập theo tuần trước", "#94a3b8", "--"),
                ("XGB + Reserve", "Tối ưu có quỹ dự phòng", "#0f766e", "-"),
            ]:
                s = inv_sens[inv_sens["policy"] == pol]
                ax_s.plot(s["budget_cap_M"], s["fill_rate_pct"], linestyle=ls, marker="o", markersize=4, color=color, linewidth=1.8, label=label)
            ax_s.axvline(budget_m, color="#d97706", linestyle=":", linewidth=1.3, label=f"Mức chọn ({budget_m:.0f} tr)")
            ax_s.set_xlabel("Ngân sách đầu tuần (triệu VND)", fontsize=8.5, color="#475569")
            ax_s.set_ylabel("Đáp ứng đơn (%)", fontsize=8.5, color="#475569")
            ax_s.set_ylim(30, 108)
            ax_s.grid(axis="y", color="#f1f5f9", linewidth=1)
            ax_s.legend(frameon=False, fontsize=8)
            plt.tight_layout()
            st.pyplot(fig_s, width="stretch")
            plt.close(fig_s)


# ==============================================================================
# 3. TRỢ LÝ TÀI CHÍNH (GROUNDED FUNCTION CALLING)
# ==============================================================================
elif page == "Trợ lý tài chính":
    head_c1, head_c2 = st.columns([3, 1])
    with head_c1:
        st.title("Trợ lý tài chính")
        st.caption("Hỏi đáp trực tiếp trên số liệu thực của quán từ CSDL SQL.")
    with head_c2:
        mode_text = "Gemini 3.5 Flash-Lite" if gemini_key else "Chế độ nội bộ (SQL)"
        st.markdown(f'<div style="text-align:right;padding-top:10px;"><span class="mf-pill-ok">{mode_text}</span></div>', unsafe_allow_html=True)

    SYSTEM_INSTRUCTION = (
        "Bạn là trợ lý tài chính dành cho chủ quán cà phê tại Việt Nam. "
        "QUY TẮC BẮT BUỘC: "
        "(1) Chỉ hoạt động ở chế độ CHỈ-ĐỌC (Read-Only) qua 6 công cụ Python được cung cấp — tuyệt đối từ chối mọi yêu cầu xóa, sửa CSDL, xuất khóa API hoặc câu hỏi ngoài phạm vi tài chính cửa hàng; "
        "(2) Luôn gọi công cụ để lấy số liệu thực tế từ CSDL SQL trước khi trả lời, tuyệt đối không tự tính nhẩm hay ước đoán; "
        "(3) Trả lời tự nhiên, gọn gàng, không dùng emoji, nêu rõ con số cụ thể và kết thúc bằng 1 gợi ý hành động thiết thực."
    )

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Xin chào. Bạn muốn kiểm tra doanh thu, dòng tiền sắp tới, phiếu nhập bất thường hay kế hoạch nhập hàng tuần sau?",
            }
        ]

    quick_qs = [
        ("Thu chi 30 ngày qua", "30 ngày qua quán thu chi thế nào và tỷ lệ giá vốn bao nhiêu?"),
        ("Phiếu nhập bất thường", "Gần đây có phiếu nhập nào bị đội giá hoặc hao hụt bất thường không?"),
        ("Dự báo 14 ngày tới", "Dự báo dòng tiền 14 ngày tới ra sao, có ngày nào bị âm quỹ không?"),
        ("Kế hoạch nhập hàng", "Tuần sau nên nhập hàng thế nào để giữ quỹ mặt bằng và tránh hủy sữa?"),
    ]
    q_cols = st.columns(len(quick_qs))
    selected_q = None
    for idx, (label, full_q) in enumerate(quick_qs):
        if q_cols[idx].button(label, width="stretch"):
            selected_q = full_q

    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("tool_json") is not None:
                with st.expander("Số liệu đối chiếu từ CSDL"):
                    st.json(msg["tool_json"])

    user_prompt = st.chat_input("Nhập câu hỏi của bạn...")
    prompt = selected_q or user_prompt

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            tool_payload = None
            if gemini_key:
                try:
                    from google import genai
                    from google.genai import types

                    client = genai.Client(api_key=gemini_key)
                    with st.spinner("Đang truy vấn số liệu..."):
                        resp = client.models.generate_content(
                            model="gemini-3.5-flash-lite",
                            contents=prompt,
                            config=types.GenerateContentConfig(
                                system_instruction=SYSTEM_INSTRUCTION,
                                tools=ALL_TOOLS,
                                temperature=0.1,
                            ),
                        )
                    answer = resp.text or "Không nhận được phản hồi từ mô hình."
                except Exception:
                    answer, tool_payload = offline_grounded_reply(prompt)
            else:
                answer, tool_payload = offline_grounded_reply(prompt)

            st.markdown(answer)
            if tool_payload is not None:
                with st.expander("Số liệu đối chiếu từ CSDL"):
                    st.json(tool_payload)

        st.session_state.messages.append({"role": "assistant", "content": answer, "tool_json": tool_payload})


# ==============================================================================
# 4. DỮ LIỆU & CSDL 5 BẢNG (TẦNG 1)
# ==============================================================================
else:
    st.title("Dữ liệu thu – chi & Cơ sở dữ liệu")
    st.caption("Tải lên tệp bán hàng/chi tiêu để phân loại tự động 4 nhóm và lưu vào CSDL SQLite (5 bảng).")

    sample_df = pd.DataFrame([
        {"date": "01/01/2026", "description": "Bán cà phê sữa đá POS ca sáng", "quantity": 45, "amount_vnd": "1.440.000 đ"},
        {"date": "01/01/2026", "description": "Bán trà sữa trân châu ca chiều", "quantity": 32, "amount_vnd": "1,248 triệu"},
        {"date": "2026-01-01", "description": "Nhập cà phê hạt rang xay 3kg", "quantity": 3, "amount_vnd": "735k"},
        {"date": "2026-01-01", "description": "Nhập sữa tươi thanh trùng 15 lít", "quantity": 15, "amount_vnd": "675k"},
        {"date": "2026-01-01", "description": "Mua ly nhựa nắp cầu 200 cái", "quantity": 200, "amount_vnd": 370000},
        {"date": "2026-01-01", "description": "Thanh toán tiền điện nước tháng 12", "quantity": 1, "amount_vnd": 4500000},
        {"date": "2026-01-01", "description": "Trả tiền thuê mặt bằng quán", "quantity": 1, "amount_vnd": 18000000},
        {"date": "2026-01-01", "description": "Mua nước lau sàn và sửa bóng đèn quầy", "quantity": 1, "amount_vnd": "260k"},
        {"date": "2026-01-01", "description": "Nhập sữa tươi thanh trùng 15 lít", "quantity": 15, "amount_vnd": "675k"},
        {"date": "2099-99-99", "description": "N/A", "quantity": -1, "amount_vnd": "ERROR"},
    ])

    tab_in, tab_db = st.tabs(["Nhập tệp thu – chi", "Cơ sở dữ liệu (5 bảng)"])

    with tab_in:
        uploaded = st.file_uploader("Chọn tệp CSV hoặc Excel (.xlsx, tối đa 10 MB)", type=["csv", "xlsx"])
        b1, b2, b3, _ = st.columns([1.3, 1.1, 1.1, 1.5])
        run_sample = b1.button("Nạp thử 10 dòng mẫu (có lỗi & trùng)", width="stretch")
        b2.download_button(
            "Tải tệp mẫu CSV",
            data=sample_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="mau_thu_chi.csv",
            mime="text/csv",
            width="stretch",
        )
        if b3.button("Khôi phục dữ liệu gốc", width="stretch"):
            init_database(force_rebuild=True)
            st.success("Đã khôi phục CSDL về dữ liệu gốc 12 tháng.")
            st.rerun()

        df_to_ingest = None
        if uploaded is not None:
            if uploaded.size > 10 * 1024 * 1024:
                st.error("Tệp vượt quá giới hạn an toàn 10 MB. Vui lòng chia nhỏ tệp trước khi tải lên.")
            else:
                df_to_ingest = pd.read_csv(uploaded) if uploaded.name.lower().endswith(".csv") else pd.read_excel(uploaded)
        elif run_sample:
            df_to_ingest = sample_df

        if df_to_ingest is not None:
            try:
                preview_df, stats = ingest_uploaded_transactions(df_to_ingest, auto_retrain=True)
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Tổng dòng đọc", f"{stats['total_raw']} dòng")
                m2.metric("Loại dòng rác / lỗi", f"{stats['invalid_dropped']} dòng")
                m3.metric("Bỏ dòng trùng lặp", f"{stats['duplicates_dropped']} dòng")
                m4.metric("Nạp sạch vào SQL", f"{stats['inserted_sales'] + stats['inserted_expenses']} dòng")

                for tw in stats.get("typo_warnings", []):
                    st.warning(f"Cảnh báo giá trị bất thường (nghi gõ thừa số 0): {tw}")

                ap = stats.get("auto_pipeline")
                if ap:
                    alert_note = (
                        f"Phát hiện **{ap.get('new_risk_alerts_flagged', 0)} cảnh báo rủi ro mới**."
                        if ap.get("new_risk_alerts_flagged", 0) > 0
                        else "Không phát hiện bất thường chi phí mới."
                    )
                    retrain_note = (
                        f"Đã tự động huấn luyện lại ({ap.get('reason')}, Val MAPE = {ap.get('val_mape_pct')}%)."
                        if ap.get("retrained")
                        else f"Không cần huấn luyện lại: {ap.get('reason')}."
                    )
                    st.success(f"Hoàn tất trong {ap.get('elapsed_seconds', 0)} giây. {alert_note} {retrain_note}")
                elif stats["duplicates_dropped"] > 0 and (stats["inserted_sales"] + stats["inserted_expenses"]) == 0:
                    st.info("Tất cả giao dịch hợp lệ trong tệp đều đã tồn tại trong CSDL (đã chặn trùng lặp an toàn).")

                st.dataframe(preview_df, width="stretch", hide_index=True)
            except Exception as e:
                st.error(f"Không thể xử lý tệp: {e}")

    with tab_db:
        tbl_choice = st.segmented_control(
            "Chọn bảng",
            ["Daily_Sales", "Expense_Logs", "Inventory_Items", "Cashflow_Forecasts", "Risk_Alerts"],
            default="Inventory_Items",
            label_visibility="collapsed",
        )
        if tbl_choice not in ALLOWED_TABLES:
            tbl_choice = "Inventory_Items"

        conn = sqlite3.connect(DB_PATH)
        try:
            df_view = pd.read_sql_query(f"SELECT * FROM {tbl_choice} ORDER BY rowid DESC LIMIT 20", conn)
        finally:
            conn.close()
        st.caption(f"Bảng `{tbl_choice}` — tổng {db_counts[tbl_choice]:,} bản ghi (hiển thị 20 dòng mới nhất)")
        st.dataframe(df_view, width="stretch", hide_index=True)
