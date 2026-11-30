import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False


# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="SmartBiz AI | Your Smart Store Assistant",
    page_icon="🏪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- MODERN OBSIDIAN DARK THEME CSS ---
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at top right, #111827 0%, #090D16 55%, #05070B 100%);
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #0B0F19 !important;
        border-right: 1px solid #1E293B;
    }

    /* Bar Hitam Paling Atas dengan Tajuk Platform Besar */
    header[data-testid="stHeader"] {
        background-color: rgba(9, 13, 22, 0.92) !important;
        border-bottom: 1px solid #1E293B;
        height: 4.2rem !important;
    }
    header[data-testid="stHeader"]::before {
        content: "⚡ SMARTBIZ AI  |  RETAIL INTELLIGENCE PLATFORM";
        position: absolute;
        left: 22rem;
        top: 50%;
        transform: translateY(-50%);
        font-size: 1.45rem;
        font-weight: 900;
        letter-spacing: 1.5px;
        background: linear-gradient(90deg, #34D399, #38BDF8, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        white-space: nowrap;
    }

    /* Main Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(15, 23, 42, 0.92) 50%, rgba(6, 182, 212, 0.14) 100%);
        border: 1px solid rgba(16, 185, 129, 0.35);
        border-radius: 16px;
        padding: 22px 26px;
        margin-top: 12px;
        margin-bottom: 18px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.5);
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 800;
        background: linear-gradient(90deg, #34D399, #38BDF8, #A78BFA);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hero-subtitle {
        color: #CBD5E1;
        font-size: 1rem;
        margin-top: 6px;
        margin-bottom: 0;
    }

    /* 3-Step Quick Guide Bar */
    .guide-bar {
        background-color: rgba(30, 41, 59, 0.55);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 12px 18px;
        margin-bottom: 20px;
        font-size: 0.92rem;
        color: #E2E8F0;
    }

    /* KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #111827, #0D1320);
        border: 1px solid #1E293B;
        border-left: 4px solid #10B981;
        border-radius: 14px;
        padding: 16px 20px;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.45);
    }
    div[data-testid="stMetric"] label {
        color: #94A3B8 !important;
        font-size: 0.88rem !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        color: #F8FAFC !important;
        font-size: 1.7rem !important;
        font-weight: 700 !important;
    }

    /* Navigation Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        background-color: #0E1422;
        padding: 8px;
        border-radius: 12px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: #94A3B8;
        font-weight: 600;
        padding: 8px 18px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #10B981, #059669) !important;
        color: #FFFFFF !important;
    }

    /* Stock Alert Banners */
    .alert-danger {
        background: rgba(239, 68, 68, 0.14);
        border: 1px solid rgba(239, 68, 68, 0.5);
        border-left: 6px solid #EF4444;
        padding: 16px 20px;
        border-radius: 12px;
        color: #FECACA;
        margin: 16px 0;
        font-size: 0.96rem;
        line-height: 1.5;
    }
    .alert-warning {
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.5);
        border-left: 6px solid #F59E0B;
        padding: 16px 20px;
        border-radius: 12px;
        color: #FDE68A;
        margin: 16px 0;
        font-size: 0.96rem;
        line-height: 1.5;
    }
    .alert-success {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.5);
        border-left: 6px solid #10B981;
        padding: 16px 20px;
        border-radius: 12px;
        color: #A7F3D0;
        margin: 16px 0;
        font-size: 0.96rem;
        line-height: 1.5;
    }

    /* AI Business Advisor Card */
    .ai-advisor-box {
        background: linear-gradient(145deg, rgba(17, 24, 39, 0.95), rgba(30, 27, 75, 0.8));
        border: 1px solid rgba(139, 92, 246, 0.45);
        border-left: 6px solid #8B5CF6;
        border-radius: 14px;
        padding: 20px 24px;
        margin: 18px 0 24px 0;
        box-shadow: 0 10px 28px rgba(139, 92, 246, 0.15);
    }
    .ai-advisor-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #DDD6FE;
        margin-bottom: 12px;
    }
    .ai-item {
        background: rgba(15, 23, 42, 0.78);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 10px;
        padding: 13px 16px;
        margin-bottom: 10px;
        color: #F1F5F9;
        font-size: 0.95rem;
        line-height: 1.55;
    }
    .ai-item:last-child {
        margin-bottom: 0;
    }
    .ai-badge {
        display: inline-block;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-right: 8px;
    }
    .badge-peak { background: rgba(56, 189, 248, 0.2); color: #38BDF8; border: 1px solid rgba(56, 189, 248, 0.4); }
    .badge-payday { background: rgba(16, 185, 129, 0.2); color: #34D399; border: 1px solid rgba(16, 185, 129, 0.4); }
    .badge-pricing { background: rgba(245, 158, 11, 0.2); color: #FBBF24; border: 1px solid rgba(245, 158, 11, 0.4); }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- HERO HEADER & QUICK START GUIDE ---
st.markdown(
    """
    <div class="hero-box">
        <p class="hero-title">🏪 SmartBiz AI — Smart Sales & Profit Assistant</p>
        <p class="hero-subtitle">
            An easy-to-use AI assistant that helps store owners predict customer demand, prevent stockouts or waste, and estimate net profit automatically.
        </p>
    </div>
    <div class="guide-bar">
        💡 <b>Quick Start Guide:</b> &nbsp;
        <b>1.</b> Pick a product on the left panel &nbsp;➔&nbsp;
        <b>2.</b> Choose how many days ahead to forecast &nbsp;➔&nbsp;
        <b>3.</b> View stock alerts, AI tips & profit estimates below.
    </div>
    """,
    unsafe_allow_html=True,
)


# --- FEATURE ENGINEERING & MODEL SETUP ---
def engineer_features(sku_df: pd.DataFrame) -> pd.DataFrame:
    data = sku_df.copy().sort_values("date").reset_index(drop=True)
    data["day_of_week"] = data["date"].dt.dayofweek
    data["month"] = data["date"].dt.month
    data["quarter"] = data["date"].dt.quarter
    data["week_of_year"] = data["date"].dt.isocalendar().week.astype(int)
    data["is_weekend"] = (data["day_of_week"] >= 5).astype(int)
    data["is_payday"] = ((data["date"].dt.day >= 25) | (data["date"].dt.day <= 3)).astype(int)

    data["lag_1"] = data["units_sold"].shift(1)
    data["lag_7"] = data["units_sold"].shift(7)
    data["lag_14"] = data["units_sold"].shift(14)
    data["lag_30"] = data["units_sold"].shift(30)

    data["rolling_mean_7"] = data["units_sold"].shift(1).rolling(window=7).mean()
    data["rolling_std_7"] = data["units_sold"].shift(1).rolling(window=7).std()
    data["rolling_mean_30"] = data["units_sold"].shift(1).rolling(window=30).mean()
    data["rolling_std_30"] = data["units_sold"].shift(1).rolling(window=30).std()

    return data.dropna().reset_index(drop=True)


def get_model(model_name: str):
    if "XGBoost" in model_name and HAS_XGB:
        return XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, subsample=0.8, random_state=42, verbosity=0)
    elif "LightGBM" in model_name and HAS_LGBM:
        return LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42, verbose=-1)
    else:
        return RandomForestRegressor(n_estimators=200, random_state=42)


# --- PLAIN-ENGLISH AI BUSINESS ADVISOR ---
def generate_ai_insights(sku_df: pd.DataFrame, forecast_df: pd.DataFrame, current_stock: int,
                         total_demand: int, sim_price: float, sim_cost: float, forecast_days: int):
    temp = sku_df.copy()
    temp["day_name"] = temp["date"].dt.day_name()
    temp["is_payday"] = (temp["date"].dt.day >= 25) | (temp["date"].dt.day <= 3)

    # 1. Busiest Day of the Week
    day_avg = temp.groupby("day_name")["units_sold"].mean()
    overall_avg = temp["units_sold"].mean()
    peak_day = day_avg.idxmax()
    peak_val = day_avg.max()
    peak_lift = ((peak_val - overall_avg) / overall_avg * 100) if overall_avg > 0 else 0

    peak_forecast_rows = forecast_df[forecast_df["date"].dt.day_name() == peak_day]
    next_peak_units = int(peak_forecast_rows["predicted_units"].max()) if not peak_forecast_rows.empty else int(round(peak_val))

    peak_insight = (
        f"<span class='ai-badge badge-peak'>📅 Busiest Sales Day</span>"
        f"Store records show <b>{peak_day}</b> is your busiest day, averaging <b>{peak_val:.0f} units/day</b> "
        f"(<b>+{peak_lift:.0f}% higher</b> than a regular day). Make sure to prepare at least <b>{next_peak_units} units</b> on upcoming {peak_day}s."
    )

    # 2. Payday Week Effect
    payday_avg = temp[temp["is_payday"]]["units_sold"].mean()
    normal_avg = temp[~temp["is_payday"]]["units_sold"].mean()
    payday_diff = ((payday_avg - normal_avg) / normal_avg * 100) if normal_avg > 0 else 0

    if payday_diff >= 5:
        payday_insight = (
            f"<span class='ai-badge badge-payday'>💰 Payday Week Boost</span>"
            f"Sales jump by <b>+{payday_diff:.0f}%</b> during payday week (25th to 3rd of the month, averaging <b>{payday_avg:.0f} units/day</b>). "
            f"Restock from your supplier 2 days before the 25th so you don't run out during the rush."
        )
    else:
        payday_insight = (
            f"<span class='ai-badge badge-payday'>🛒 Steady Daily Essential</span>"
            f"Customers buy this item consistently during both payday weeks (<b>{payday_avg:.0f} units/day</b>) and normal days (<b>{normal_avg:.0f} units/day</b>), "
            f"showing reliable everyday demand."
        )

    # 3. Pricing & Promotion Tip
    stock_balance = current_stock - total_demand
    max_safe_discount = max(0.0, ((sim_price - sim_cost) / sim_price) * 100) if sim_price > 0 else 0

    if stock_balance > total_demand * 0.4:
        suggested_disc = min(20, max(10, int(round(max_safe_discount * 0.45))))
        promo_price = sim_price * (1 - suggested_disc / 100)
        pricing_insight = (
            f"<span class='ai-badge badge-pricing'>🏷️ Clearance Promo Tip</span>"
            f"You have <b>{stock_balance:,} extra units</b> in stock. To clear this surplus within {forecast_days} days without losing money (item cost is RM {sim_cost:.2f}), "
            f"run a <b>{suggested_disc}% discount (sell at RM {promo_price:.2f})</b> or offer a <i>'Buy 3 Free 1'</i> bundle on slower weekdays."
        )
    elif stock_balance < 0:
        unit_profit = sim_price - sim_cost
        pricing_insight = (
            f"<span class='ai-badge badge-pricing'>📈 Maximum Profit Opportunity</span>"
            f"Customer demand is very strong with a profit of <b>RM {unit_profit:.2f} per unit</b>. "
            f"No discount is needed—focus on ordering <b>{abs(stock_balance):,} more units</b> right away so you don't miss out on sales."
        )
    else:
        breakeven_units = int(np.ceil((total_demand * sim_cost + 25.0) / sim_price)) if sim_price > 0 else 0
        pricing_insight = (
            f"<span class='ai-badge badge-pricing'>⚖️ Break-Even Target</span>"
            f"You only need to sell <b>{breakeven_units:,} units</b> out of the {total_demand:,} expected sales to cover all your item and store costs. "
            f"Every unit sold after that is pure profit!"
        )

    return peak_insight, payday_insight, pricing_insight


# --- LEFT CONTROL PANEL (SIMPLE & CLEAR) ---
st.sidebar.markdown("## 🎛️ Store Settings")
st.sidebar.caption("Adjust the options below to see how they affect your sales and profit.")
st.sidebar.markdown("---")

default_csv_path = "cleaned_bakery_smartbiz.csv"
data_mode = st.sidebar.radio(
    "📂 Choose Sales Data:",
    ["Use Sample Bakery Data", "Upload My Own Store CSV"],
)

if data_mode == "Upload My Own Store CSV":
    uploaded_file = st.sidebar.file_uploader("Select a .csv file from your computer", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        st.info("Please upload your store's CSV file on the left panel (must include columns: date, sku_id, units_sold, unit_price, unit_cost, current_stock).")
        st.stop()
else:
    if os.path.exists(default_csv_path):
        raw_df = pd.read_csv(default_csv_path)
    else:
        st.error("File 'cleaned_bakery_smartbiz.csv' was not found in the folder.")
        st.stop()

raw_df["date"] = pd.to_datetime(raw_df["date"])

st.sidebar.markdown("### 1. Product & Forecast Period")
sku_list = sorted(raw_df["sku_id"].unique())
selected_sku = st.sidebar.selectbox("🥖 Select Product:", sku_list)
forecast_days = st.sidebar.slider("📅 How Many Days Ahead to Forecast?", min_value=7, max_value=30, value=14)

sku_df = raw_df[raw_df["sku_id"] == selected_sku].sort_values("date").reset_index(drop=True)
default_price = float(sku_df["unit_price"].iloc[-1])
default_cost = float(sku_df["unit_cost"].iloc[-1])
current_stock = int(sku_df["current_stock"].iloc[-1])

st.sidebar.markdown("### 2. Price & Cost Simulator")
sim_price = st.sidebar.slider(
    "💵 Selling Price per Item (RM):",
    min_value=0.10,
    max_value=round(default_price * 2.5, 2),
    value=default_price,
    step=0.05,
    help="Move the slider to test raising or lowering your selling price.",
)
sim_cost = st.sidebar.slider(
    "📦 Cost per Item (RM):",
    min_value=0.05,
    max_value=round(default_price * 1.5, 2),
    value=default_cost,
    step=0.05,
    help="How much it costs you to buy or make 1 unit of this item.",
)
holding_cost = st.sidebar.number_input(
    "🏢 Store Bills / Storage Cost (RM):",
    min_value=0.0,
    value=25.0,
    step=5.0,
    help="Estimated electricity, packaging, or storage expenses over this period.",
)

with st.sidebar.expander("⚙️ Advanced Settings (AI Engine)"):
    available_models = []
    if HAS_XGB:
        available_models.append("XGBoost (Most Accurate)")
    if HAS_LGBM:
        available_models.append("LightGBM (Fastest)")
    available_models.append("Random Forest (Balanced)")
    selected_model_name = st.selectbox("Choose AI Engine:", available_models)


# --- AI TRAINING & FORECASTING ---
feature_cols = [
    "day_of_week", "month", "quarter", "week_of_year",
    "is_weekend", "is_payday",
    "lag_1", "lag_7", "lag_14", "lag_30",
    "rolling_mean_7", "rolling_std_7", "rolling_mean_30", "rolling_std_30",
]

feat_df = engineer_features(sku_df)
test_horizon = 30
train_df = feat_df.iloc[:-test_horizon]
test_df = feat_df.iloc[-test_horizon:]

val_model = get_model(selected_model_name)
val_model.fit(train_df[feature_cols], train_df["units_sold"].values)
val_preds = np.maximum(0, val_model.predict(test_df[feature_cols]))
y_val = test_df["units_sold"].values

mae = mean_absolute_error(y_val, val_preds)
rmse = np.sqrt(mean_squared_error(y_val, val_preds))
non_zero = y_val > 0
mape = np.mean(np.abs((y_val[non_zero] - val_preds[non_zero]) / y_val[non_zero])) * 100 if np.any(non_zero) else 0.0

prod_model = get_model(selected_model_name)
prod_model.fit(feat_df[feature_cols], feat_df["units_sold"].values)

history_sales = list(sku_df["units_sold"].values)
last_date = sku_df["date"].max()
future_rows = []

for step in range(1, forecast_days + 1):
    next_date = last_date + pd.Timedelta(days=step)
    row_features = pd.DataFrame([{
        "day_of_week": next_date.dayofweek,
        "month": next_date.month,
        "quarter": next_date.quarter,
        "week_of_year": int(next_date.isocalendar().week),
        "is_weekend": int(next_date.dayofweek >= 5),
        "is_payday": int(next_date.day >= 25 or next_date.day <= 3),
        "lag_1": history_sales[-1],
        "lag_7": history_sales[-7],
        "lag_14": history_sales[-14],
        "lag_30": history_sales[-30],
        "rolling_mean_7": np.mean(history_sales[-7:]),
        "rolling_std_7": np.std(history_sales[-7:], ddof=1),
        "rolling_mean_30": np.mean(history_sales[-30:]),
        "rolling_std_30": np.std(history_sales[-30:], ddof=1),
    }])
    pred_units = max(0, int(round(prod_model.predict(row_features)[0])))
    history_sales.append(pred_units)
    future_rows.append({"date": next_date, "predicted_units": pred_units})

forecast_df = pd.DataFrame(future_rows)
total_demand = int(forecast_df["predicted_units"].sum())

# --- FINANCIAL CALCULATIONS ---
gross_revenue = total_demand * sim_price
total_cost = (total_demand * sim_cost) + holding_cost
net_profit = gross_revenue - total_cost
roi_pct = (net_profit / total_cost) * 100 if total_cost > 0 else 0.0
recommended_order = max(0, total_demand - current_stock)


# --- MAIN NAVIGATION TABS ---
tab1, tab2, tab3 = st.tabs([
    "📊 Overview & AI Tips",
    "🔬 System Accuracy (For Evaluation)",
    "📋 Daily Sales Records",
])

with tab1:
    st.markdown(f"### Current Overview: **{selected_sku}**")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🛒 Expected Sales", f"{total_demand:,} units", f"Over the next {forecast_days} days")
    k2.metric("📦 Stock in Store", f"{current_stock:,} units", f"Need to order: {recommended_order:,} units")
    k3.metric("💵 Estimated Net Profit", f"RM {net_profit:,.2f}", f"Total sales: RM {gross_revenue:,.2f}")
    k4.metric("📈 Return on Cost (ROI)", f"{roi_pct:.1f}%", f"Total cost: RM {total_cost:,.2f}")

    # Plain-English Stock Status Alert
    stock_balance = current_stock - total_demand
    if stock_balance < 0:
        st.markdown(
            f"""
            <div class="alert-danger">
                <strong>🚨 LOW STOCK WARNING:</strong> You currently have <b>{current_stock:,} units</b> in store, but customers are expected to buy <b>{total_demand:,} units</b> in the next {forecast_days} days.<br>
                👉 <b>What to do:</b> Order at least <b>{abs(stock_balance):,} more units</b> from your supplier now so you don't run out.
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif stock_balance > total_demand * 0.65:
        st.markdown(
            f"""
            <div class="alert-warning">
                <strong>⚠️ EXTRA STOCK WARNING:</strong> Your store stock (<b>{current_stock:,} units</b>) is much higher than the {forecast_days}-day expected sales of <b>{total_demand:,} units</b> (<b>{stock_balance:,} extra units</b>).<br>
                👉 <b>What to do:</b> Pause new supplier orders for now and focus on selling existing stock so your cash isn't tied up.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="alert-success">
                <strong>✅ HEALTHY STOCK LEVEL:</strong> Your current stock (<b>{current_stock:,} units</b>) matches the {forecast_days}-day expected demand (<b>{total_demand:,} units</b>) with minimal waste.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # AI Business Advisor Card
    peak_msg, payday_msg, pricing_msg = generate_ai_insights(
        sku_df, forecast_df, current_stock, total_demand, sim_price, sim_cost, forecast_days
    )
    st.markdown(
        f"""
        <div class="ai-advisor-box">
            <div class="ai-advisor-header">🧠 AI Smart Strategy Tips for {selected_sku}</div>
            <div class="ai-item">{peak_msg}</div>
            <div class="ai-item">{payday_msg}</div>
            <div class="ai-item">{pricing_msg}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Past Sales vs Future Forecast Chart
    st.markdown(f"### 📈 Sales History & Future Forecast — `{selected_sku}`")
    st.caption("The blue line shows actual past sales, while the dashed green line shows AI predictions for upcoming days.")
    recent_df = sku_df.tail(60)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent_df["date"],
        y=recent_df["units_sold"],
        mode="lines+markers",
        name="Past Sales (Actual)",
        line=dict(color="#38BDF8", width=2.5),
        marker=dict(size=5, color="#38BDF8"),
        fill="tozeroy",
        fillcolor="rgba(56, 189, 248, 0.08)",
    ))
    fig.add_trace(go.Scatter(
        x=forecast_df["date"],
        y=forecast_df["predicted_units"],
        mode="lines+markers",
        name="AI Forecast (Upcoming)",
        line=dict(color="#10B981", width=3, dash="dash"),
        marker=dict(size=7, color="#34D399", symbol="diamond"),
        fill="tozeroy",
        fillcolor="rgba(16, 185, 129, 0.12)",
    ))
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.65)",
        plot_bgcolor="rgba(9, 13, 22, 0.85)",
        xaxis=dict(title="Date", gridcolor="#1E293B", showline=True, linecolor="#334155"),
        yaxis=dict(title="Units Sold", gridcolor="#1E293B", showline=True, linecolor="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        height=400,
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Profit Scenarios & Daily Forecast Table
    c_left, c_right = st.columns([1.3, 1])
    with c_left:
        st.markdown("### 💰 Profit Estimates by Customer Traffic")
        st.caption("Helps you plan ahead if customer turnout is higher or lower than expected.")
        scenario_rows = []
        for label, mult in [
            ("Slow Traffic (-15% Sales)", 0.85),
            ("Normal Expected Sales (AI Forecast)", 1.00),
            ("Busy Rush (+15% Sales)", 1.15),
        ]:
            s_units = int(round(total_demand * mult))
            s_rev = s_units * sim_price
            s_profit = s_rev - total_cost
            s_roi = (s_profit / total_cost) * 100 if total_cost > 0 else 0.0
            scenario_rows.append({
                "Sales Scenario": label,
                "Units Sold": f"{s_units:,} units",
                "Total Sales": f"RM {s_rev:,.2f}",
                "Net Profit": f"RM {s_profit:,.2f}",
                "ROI (%)": f"{s_roi:.1f}%",
            })
        st.dataframe(pd.DataFrame(scenario_rows), use_container_width=True, hide_index=True)

    with c_right:
        st.markdown("### 📅 Day-by-Day Forecast")
        st.caption("Estimated units sold for each upcoming day.")
        display_forecast = forecast_df.copy()
        display_forecast["Date"] = display_forecast["date"].dt.strftime("%d %b %Y (%a)")
        display_forecast["Expected Sales"] = display_forecast["predicted_units"].apply(lambda x: f"{x} units")
        st.dataframe(display_forecast[["Date", "Expected Sales"]], use_container_width=True, hide_index=True, height=215)

        csv_export = forecast_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Forecast Schedule (CSV)",
            data=csv_export,
            file_name=f"smartbiz_forecast_{selected_sku.replace(' ', '_')}.csv",
            mime="text/csv",
        )

with tab2:
    st.markdown("### 🔬 AI Model Accuracy & Key Sales Drivers")
    st.caption("This section compares different AI models and highlights what factors influence customer demand the most.")
    col_b1, col_b2 = st.columns([1.1, 1.2])

    with col_b1:
        st.markdown("#### Model Error Comparison (Lower = More Accurate)")
        benchmark_path = "model_benchmark_results.csv"
        if os.path.exists(benchmark_path):
            bench_df = pd.read_csv(benchmark_path)
            summary_bench = (
                bench_df.groupby("Model")[["MAE", "RMSE", "MAPE (%)"]]
                .mean()
                .round(2)
                .sort_values("RMSE")
                .reset_index()
            )
            st.dataframe(summary_bench, use_container_width=True, hide_index=True)

            fig_bar = px.bar(
                summary_bench,
                x="Model",
                y="RMSE",
                text="RMSE",
                color="RMSE",
                color_continuous_scale=["#10B981", "#38BDF8", "#8B5CF6"],
            )
            fig_bar.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(17, 24, 39, 0.65)",
                plot_bgcolor="rgba(9, 13, 22, 0.85)",
                coloraxis_showscale=False,
                height=310,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.warning("File 'model_benchmark_results.csv' was not found.")

    with col_b2:
        st.markdown(f"#### Top Factors Driving Sales ({selected_sku})")
        if hasattr(prod_model, "feature_importances_"):
            imp_df = pd.DataFrame({
                "Factor": feature_cols,
                "Importance": prod_model.feature_importances_,
            }).sort_values("Importance", ascending=True).tail(10)

            fig_imp = px.bar(
                imp_df,
                x="Importance",
                y="Factor",
                orientation="h",
                color="Importance",
                color_continuous_scale=["#0EA5E9", "#10B981"],
            )
            fig_imp.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(17, 24, 39, 0.65)",
                plot_bgcolor="rgba(9, 13, 22, 0.85)",
                coloraxis_showscale=False,
                height=420,
                margin=dict(l=10, r=10, t=20, b=10),
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        m1, m2, m3 = st.columns(3)
        m1.metric("Avg Error (MAE)", f"{mae:.2f} units")
        m2.metric("RMSE Score", f"{rmse:.2f}")
        m3.metric("Error Rate (MAPE)", f"{mape:.1f}%")

with tab3:
    st.markdown(f"### 📋 Daily Sales History — `{selected_sku}`")
    st.caption("These are the most recent 120 days of actual store sales records used to train the AI.")
    st.dataframe(sku_df.tail(120), use_container_width=True, hide_index=True)
