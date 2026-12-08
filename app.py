import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st
import yfinance as yf

# --- 1. DEFAULT INDIAN MARKET UNIVERSE (NSE ETFs & QUALITY STOCKS) ---
BASE_ASSETS = {
    "NIFTYBEES.NS": {"name": "Nippon Nifty 50 ETF", "type": "Large Cap ETF"},
    "JUNIORBEES.NS": {"name": "Nippon Nifty Next 50 ETF", "type": "Next 50 ETF"},
    "MID150BEES.NS": {"name": "Nippon Nifty Midcap 150 ETF", "type": "Midcap ETF"},
    "MON100.NS": {"name": "Motilal Nasdaq 100 ETF", "type": "Global Tech ETF"},
    "GOLDBEES.NS": {"name": "Nippon India Gold ETF", "type": "Gold Hedge ETF"},
    "LIQUIDBEES.NS": {"name": "Nippon Liquid ETF (Debt)", "type": "Debt / Cash"},
    "HDFCBANK.NS": {"name": "HDFC Bank", "type": "Stock - Banking"},
    "ICICIBANK.NS": {"name": "ICICI Bank", "type": "Stock - Banking"},
    "RELIANCE.NS": {"name": "Reliance Industries", "type": "Stock - Conglomerate"},
    "TCS.NS": {"name": "TCS", "type": "Stock - IT"},
    "LT.NS": {"name": "Larsen & Toubro", "type": "Stock - Infra"},
    "SUNPHARMA.NS": {"name": "Sun Pharma", "type": "Stock - Healthcare"},
}

PROFILES = {
    "Conservative (Low Drawdown)": {"min_def": 0.45, "max_single": 0.30, "obj": "min_vol"},
    "Balanced (Max Sharpe)": {"min_def": 0.15, "max_single": 0.25, "obj": "max_sharpe"},
    "Aggressive (Growth & Alpha)": {"min_def": 0.05, "max_single": 0.25, "obj": "max_ret"},
}

RISK_FREE = 0.068  # ~6.8% Indian 10Y G-Sec yield


# --- 2. DATA LOADER & WALK-FORWARD OPTIMIZER ---
@st.cache_data(ttl=3600)
def fetch_nse_prices(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    raw = yf.download(list(tickers), period=period, interval="1d", auto_adjust=True, progress=False)["Close"]
    if isinstance(raw, pd.Series):
        raw = raw.to_frame(name=tickers[0])
    raw = raw.dropna(how="all").ffill()
    valid_cols = raw.columns[raw.notna().mean() > 0.90]
    return raw[valid_cols].dropna()


def get_optimal_weights(prices: pd.DataFrame, profile_name: str, asset_meta: dict) -> pd.Series:
    cfg = PROFILES[profile_name]
    rets = prices.pct_change().dropna()
    mu = rets.mean() * 252
    cov = rets.cov() * 252
    tickers = list(prices.columns)
    n = len(tickers)

    def objective(w):
        ret = float(np.dot(w, mu))
        vol = float(np.sqrt(np.dot(w.T, np.dot(cov, w))))
        if cfg["obj"] == "min_vol":
            return vol
        elif cfg["obj"] == "max_sharpe":
            return -(ret - RISK_FREE) / (vol + 1e-9)
        return -(ret - 0.35 * vol)

    def_idx = [i for i, t in enumerate(tickers) if asset_meta.get(t, {}).get("type") in ("Gold Hedge ETF", "Debt / Cash")]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if def_idx and cfg["min_def"] > 0:
        constraints.append({"type": "ineq", "fun": lambda w: np.sum(w[def_idx]) - cfg["min_def"]})

    bounds = tuple((0.0, cfg["max_single"]) for _ in range(n))
    res = minimize(objective, [1.0 / n] * n, method="SLSQP", bounds=bounds, constraints=constraints)

    weights = pd.Series(res.x, index=tickers)
    weights[weights < 0.01] = 0.0
    return (weights / weights.sum()).sort_values(ascending=False)


def compute_xirr(cashflows: list[tuple[pd.Timestamp, float]]) -> float:
    t0 = cashflows[0][0]
    years = np.array([(d - t0).days / 365.25 for d, _ in cashflows])
    amounts = np.array([amt for _, amt in cashflows], dtype=float)
    rate = 0.12
    for _ in range(100):
        npv = np.sum(amounts / ((1.0 + rate) ** years))
        d_npv = np.sum(-years * amounts / ((1.0 + rate) ** (years + 1.0)))
        if abs(d_npv) < 1e-12:
            break
        new_rate = rate - npv / d_npv
        if abs(new_rate - rate) < 1e-7:
            return new_rate * 100
        rate = max(new_rate, -0.95)
    return rate * 100


# --- 3. WHOLE-SHARE, STEP-UP SIP & POST-TAX WALK-FORWARD BACKTESTER ---
def backtest_walk_forward(
    prices: pd.DataFrame,
    profile_name: str,
    asset_meta: dict,
    lump_sum: float,
    monthly_sip: float,
    step_up_pct: float,
    rebal: str,
    whole_shares: bool,
):
    lookback = min(252, max(60, len(prices) // 3))  # 1Y initial calibration window
    sim_prices = prices.iloc[lookback:]
    tickers = list(prices.columns)

    units = pd.Series(0.0, index=tickers)
    avg_cost = pd.Series(0.0, index=tickers)
    first_buy_date = {t: None for t in tickers}

    cash_ledger = 0.0
    total_tax_paid = 0.0
    fy_ltcg_realized = 0.0
    current_fy = None

    cashflows, history = [], []
    prev_m, prev_reb = None, None
    start_date = sim_prices.index[0]

    # Initial weights from lookback window
    weights = get_optimal_weights(prices.iloc[:lookback], profile_name, asset_meta)

    def buy_asset(t: str, amount_inr: float, price: float, dt: pd.Timestamp) -> float:
        if amount_inr <= 0 or price <= 0:
            return 0.0
        qty = np.floor(amount_inr / price) if whole_shares else (amount_inr / price)
        if qty <= 0:
            return 0.0
        spent = qty * price
        old_qty = units[t]
        units[t] = old_qty + qty
        avg_cost[t] = ((old_qty * avg_cost[t]) + spent) / units[t]
        if first_buy_date[t] is None:
            first_buy_date[t] = dt
        return spent

    def sell_asset(t: str, qty_to_sell: float, price: float, dt: pd.Timestamp) -> tuple[float, float]:
        nonlocal fy_ltcg_realized
        qty = min(units[t], np.floor(qty_to_sell) if whole_shares else qty_to_sell)
        if qty <= 0:
            return 0.0, 0.0
        proceeds = qty * price
        gain = qty * (price - avg_cost[t])
        units[t] -= qty
        if units[t] <= 1e-6:
            units[t] = 0.0
            avg_cost[t] = 0.0
            first_buy_date[t] = None

        tax = 0.0
        if gain > 0 and t != "LIQUIDBEES.NS":
            held_days = (dt - first_buy_date[t]).days if first_buy_date[t] else 0
            if held_days >= 365:
                # 12.5% LTCG above ₹1,25,000 annual exemption
                taxable_ltcg = max(0.0, (fy_ltcg_realized + gain) - 125000.0) - max(0.0, fy_ltcg_realized - 125000.0)
                fy_ltcg_realized += gain
                tax = 0.125 * taxable_ltcg
            else:
                # 20% STCG under 1 year
                tax = 0.20 * gain
        return proceeds, tax

    for i, (dt, row) in enumerate(sim_prices.iterrows()):
        # Indian Financial Year reset (April 1)
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if fy != current_fy:
            fy_ltcg_realized = 0.0
            current_fy = fy

        # Annual SIP Step-Up calculation
        years_elapsed = (dt - start_date).days // 365
        active_sip = monthly_sip * ((1.0 + step_up_pct / 100.0) ** years_elapsed)

        # Periodic Walk-Forward Re-Optimization & Rebalancing
        reb_key = (dt.year, (dt.month - 1) // 3) if rebal == "Q" else dt.year
        if prev_reb is not None and reb_key != prev_reb:
            full_idx = lookback + i
            weights = get_optimal_weights(prices.iloc[max(0, full_idx - 504):full_idx], profile_name, asset_meta)

            # Liquidate idle LIQUIDBEES sweep before rebalancing if not explicitly weighted
            if "LIQUIDBEES.NS" in tickers and weights.get("LIQUIDBEES.NS", 0.0) == 0 and units["LIQUIDBEES.NS"] > 0:
                p_liq, t_liq = sell_asset("LIQUIDBEES.NS", units["LIQUIDBEES.NS"], float(row["LIQUIDBEES.NS"]), dt)
                cash_ledger += p_liq - t_liq
                total_tax_paid += t_liq

            port_equity_val = float((units * row).sum()) + cash_ledger
            if port_equity_val > 0:
                # First sell overweight positions
                for t in tickers:
                    target_val = port_equity_val * weights.get(t, 0.0)
                    curr_val = units[t] * float(row[t])
                    if curr_val > target_val + float(row[t]):
                        excess_qty = (curr_val - target_val) / float(row[t])
                        proc, tax = sell_asset(t, excess_qty, float(row[t]), dt)
                        cash_ledger += proc - tax
                        total_tax_paid += tax

                # Then buy underweight positions using available cash ledger
                for t, w in weights[weights > 0].items():
                    target_val = port_equity_val * w
                    curr_val = units[t] * float(row[t])
                    if target_val > curr_val and cash_ledger > 0:
                        buy_amt = min(cash_ledger, target_val - curr_val)
                        cash_ledger -= buy_asset(t, buy_amt, float(row[t]), dt)
        prev_reb = reb_key

        # Capital Inflows (Day 1 Lump Sum + Monthly Step-Up SIP)
        inv_today = 0.0
        if i == 0 and lump_sum > 0:
            inv_today += lump_sum
        if prev_m != dt.month and active_sip > 0:
            inv_today += active_sip
            prev_m = dt.month

        if inv_today > 0:
            cashflows.append((dt, -inv_today))
            cash_ledger += inv_today
            # Deploy across target weights
            deploy_pool = cash_ledger
            for t, w in weights[weights > 0].items():
                spent = buy_asset(t, deploy_pool * w, float(row[t]), dt)
                cash_ledger -= spent

            # Sweep leftover whole-share change into LIQUIDBEES.NS if available
            if whole_shares and "LIQUIDBEES.NS" in tickers and cash_ledger >= float(row["LIQUIDBEES.NS"]):
                cash_ledger -= buy_asset("LIQUIDBEES.NS", cash_ledger, float(row["LIQUIDBEES.NS"]), dt)

        total_val = float((units * row).sum()) + cash_ledger
        history.append({
            "Date": dt,
            "Invested": -sum(c[1] for c in cashflows),
            "Value": total_val,
            "Idle_Cash": cash_ledger,
        })

    df = pd.DataFrame(history).set_index("Date")
    df["DD"] = ((df["Value"] - df["Value"].cummax()) / df["Value"].cummax()) * 100

    # Estimate terminal exit tax if liquidated today
    final_row = sim_prices.iloc[-1]
    exit_tax = 0.0
    for t in tickers:
        if units[t] > 0 and t != "LIQUIDBEES.NS":
            gain = units[t] * (float(final_row[t]) - avg_cost[t])
            if gain > 0:
                held_days = (sim_prices.index[-1] - first_buy_date[t]).days if first_buy_date[t] else 0
                if held_days >= 365:
                    taxable = max(0.0, (fy_ltcg_realized + gain) - 125000.0) - max(0.0, fy_ltcg_realized - 125000.0)
                    exit_tax += 0.125 * taxable
                else:
                    exit_tax += 0.20 * gain

    # Nifty 50 Step-Up SIP Benchmark
    b_units, b_cash, b_m = 0.0, 0.0, None
    for i, (dt, row) in enumerate(sim_prices.iterrows()):
        b_px = float(row["NIFTYBEES.NS"])
        years_elapsed = (dt - start_date).days // 365
        active_sip = monthly_sip * ((1.0 + step_up_pct / 100.0) ** years_elapsed)
        if i == 0 and lump_sum > 0:
            b_cash += lump_sum
        if b_m != dt.month and active_sip > 0:
            b_cash += active_sip
            b_m = dt.month
        if b_cash > 0:
            qty = np.floor(b_cash / b_px) if whole_shares else (b_cash / b_px)
            b_units += qty
            b_cash -= qty * b_px
    bench_final = b_units * float(sim_prices["NIFTYBEES.NS"].iloc[-1]) + b_cash

    final_val = df["Value"].iloc[-1]
    post_tax_final = final_val - exit_tax
    total_inv = df["Invested"].iloc[-1]
    daily_ret = df["Value"].pct_change().dropna()
    sharpe = ((daily_ret.mean() * 252) - RISK_FREE) / (daily_ret.std() * np.sqrt(252) + 1e-9)

    # Current forward-looking weights (calibrated on most recent 2Y window)
    latest_weights = get_optimal_weights(prices.iloc[-504:], profile_name, asset_meta)

    return df, latest_weights, {
        "invested": total_inv,
        "final": final_val,
        "post_tax_final": post_tax_final,
        "total_tax": total_tax_paid + exit_tax,
        "profit": final_val - total_inv,
        "xirr": compute_xirr(cashflows + [(df.index[-1], final_val)]),
        "post_tax_xirr": compute_xirr(cashflows + [(df.index[-1], post_tax_final)]),
        "dd": float(df["DD"].min()),
        "sharpe": float(sharpe),
        "alpha": final_val - bench_final,
        "idle_cash": cash_ledger,
    }


# --- 4. STREAMLIT UI ---
st.set_page_config(page_title="India Quant Portfolio & SIP Backtester v2.0", page_icon="🇮🇳", layout="wide")
st.title("🇮🇳 Indian Market Quant Portfolio Advisor & SIP Backtester v2.0")
st.caption("Rolling Walk-Forward Optimizer • NSE Whole-Share Execution • Annual Step-Up SIP & Post-Tax Modeling")

with st.sidebar:
    st.header("1. Capital & Step-Up Settings")
    profile = st.selectbox("Risk Profile", list(PROFILES.keys()), index=1)
    lump_sum = st.number_input("Initial Lump Sum (₹)", 0, 10000000, 50000, step=10000)
    monthly_sip = st.number_input("Starting Monthly SIP (₹)", 1000, 500000, 10000, step=1000)
    step_up_pct = st.slider("Annual SIP Step-Up (%)", 0, 25, 10, step=5)

    st.header("2. Execution & Backtest Rules")
    period = st.selectbox("History Window", ["3y", "5y", "10y"], index=1)
    rebal = st.radio("Walk-Forward Rebalancing", ["Y", "Q"], format_func=lambda x: "Annual (Tax-Efficient)" if x == "Y" else "Quarterly")
    whole_shares = st.toggle("Enforce NSE Whole Shares + Liquid Sweep", value=True)

    st.header("3. Custom NSE Tickers (Optional)")
    custom_raw = st.text_input("Add NSE Symbols (comma-separated)", placeholder="e.g. TATAMOTORS, TRENT, CPSEETF")

# Build dynamic asset universe
asset_meta = dict(BASE_ASSETS)
if custom_raw.strip():
    for sym in custom_raw.split(","):
        clean = sym.strip().upper()
        if clean:
            ticker = clean if clean.endswith(".NS") else f"{clean}.NS"
            if ticker not in asset_meta:
                asset_meta[ticker] = {"name": clean.replace(".NS", ""), "type": "Custom NSE"}

prices = fetch_nse_prices(tuple(asset_meta.keys()), period)
hist, latest_weights, m = backtest_walk_forward(
    prices, profile, asset_meta, lump_sum, monthly_sip, step_up_pct, rebal, whole_shares
)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Invested", f"₹{m['invested']:,.0f}")
c2.metric("Pre-Tax Corpus", f"₹{m['final']:,.0f}", f"+₹{m['profit']:,.0f}")
c3.metric("Post-Tax Corpus", f"₹{m['post_tax_final']:,.0f}", f"-₹{m['total_tax']:,.0f} Est. Tax")
c4.metric("Post-Tax XIRR", f"{m['post_tax_xirr']:.2f}%", f"vs Nifty50: ₹{m['alpha']:+,.0f}")
c5.metric("Max DD / Sharpe", f"{m['dd']:.1f}% | {m['sharpe']:.2f}")

left, right = st.columns([1.45, 1])
with left:
    st.subheader(f"Walk-Forward SIP Growth ({hist.index[0].strftime('%b %Y')} – {hist.index[-1].strftime('%b %Y')})")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Value"], name="Portfolio Value (₹)", line=dict(color="#10B981", width=2.4)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Invested"], name="Cumulative Principal (₹)", line=dict(color="#94A3B8", width=1.6, dash="dash")))
    fig.update_layout(height=400, template="plotly_dark", hovermode="x unified", yaxis_title="INR (₹)")
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Current Optimal SIP Allocation")
    latest_px = prices.iloc[-1]
    rows = []
    for t, w in latest_weights[latest_weights > 0].items():
        alloc_inr = w * monthly_sip
        unit_px = float(latest_px[t])
        est_units = int(alloc_inr // unit_px)
        rows.append({
            "Ticker": t.replace(".NS", ""),
            "Asset": asset_meta[t]["name"],
            "Category": asset_meta[t]["type"],
            "Weight (%)": round(w * 100, 1),
            "Monthly SIP (₹)": round(alloc_inr, 0),
            "Live Price (₹)": round(unit_px, 1),
            "Est. Units/Mo": est_units,
        })
    alloc_df = pd.DataFrame(rows)
    pie = px.pie(alloc_df, values="Weight (%)", names="Ticker", hole=0.45, template="plotly_dark")
    pie.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(pie, width="stretch")

st.subheader("Actionable Execution Plan (Calibrated on Trailing 2-Year NSE Regime)")
st.dataframe(alloc_df, width="stretch", hide_index=True)