-- ============================================================================
-- Micro-Business Financial Copilot (MicroFin-Copilot)
-- Lược đồ Cơ sở dữ liệu quan hệ 5 bảng (Mục 5.1 Báo cáo NCKH)
-- Tương thích: SQLite / PostgreSQL / MySQL
-- ============================================================================

CREATE TABLE IF NOT EXISTS Daily_Sales (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    order_id TEXT NOT NULL,
    product TEXT NOT NULL,
    quantity INTEGER NOT NULL,
    unit_price_vnd REAL NOT NULL,
    revenue_vnd REAL NOT NULL,
    source TEXT DEFAULT 'synthetic'
);
CREATE INDEX IF NOT EXISTS idx_daily_sales_date ON Daily_Sales(date);
CREATE INDEX IF NOT EXISTS idx_daily_sales_product ON Daily_Sales(product);

CREATE TABLE IF NOT EXISTS Expense_Logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    receipt_id TEXT NOT NULL,
    category TEXT NOT NULL,          -- purchase | fixed | other
    flow_group TEXT NOT NULL,        -- Giá vốn (COGS) | Chi cố định | Chi phát sinh
    item TEXT NOT NULL,
    quantity REAL NOT NULL,
    unit_cost_vnd REAL NOT NULL,
    amount_vnd REAL NOT NULL,
    is_anomaly INTEGER DEFAULT 0,
    price_event INTEGER DEFAULT 0,
    waste_event INTEGER DEFAULT 0,
    source TEXT DEFAULT 'synthetic'
);
CREATE INDEX IF NOT EXISTS idx_expense_logs_date ON Expense_Logs(date);
CREATE INDEX IF NOT EXISTS idx_expense_logs_item ON Expense_Logs(item);

CREATE TABLE IF NOT EXISTS Inventory_Items (
    item_id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_code TEXT UNIQUE NOT NULL,
    item_name TEXT NOT NULL,
    unit TEXT NOT NULL,
    bom_per_order REAL NOT NULL,
    std_unit_cost_vnd REAL NOT NULL,
    shelf_life_days INTEGER NOT NULL,
    is_perishable INTEGER DEFAULT 0,
    current_stock REAL DEFAULT 0.0,
    safety_stock_z REAL DEFAULT 1.28
);

CREATE TABLE IF NOT EXISTS Cashflow_Forecasts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    horizon INTEGER NOT NULL,
    origin_date TEXT NOT NULL,
    forecast_date TEXT NOT NULL,
    model TEXT NOT NULL,
    actual_net_cash REAL NOT NULL,
    pred_net_cash REAL NOT NULL,
    fixed_known REAL DEFAULT 0.0
);
CREATE INDEX IF NOT EXISTS idx_cf_model_horizon ON Cashflow_Forecasts(model, horizon, origin_date);

CREATE TABLE IF NOT EXISTS Risk_Alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    receipt_id TEXT NOT NULL,
    item TEXT NOT NULL,
    unit_cost_vnd REAL NOT NULL,
    rz_price REAL NOT NULL,
    rz_waste REAL NOT NULL,
    is_anomaly_gt INTEGER DEFAULT 0,
    flagged_by_model INTEGER DEFAULT 0,
    likely_cause TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_risk_alerts_flagged ON Risk_Alerts(flagged_by_model, item);
