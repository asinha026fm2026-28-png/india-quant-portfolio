import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
import streamlit as st
import yfinance as yf

# --- 1. INDIAN MARKET UNIVERSE (NSE ETFs & QUALITY STOCKS) ---
ASSETS = {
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


# --- 2. QUANTITATIVE OPTIMIZER & SIP BACKTEST ENGINE ---
@st.cache_data(ttl=3600)
def fetch_nse_prices(period: str) -> pd.DataFrame:
    raw = yf.download(list(ASSETS.keys()), period=period, interval="1d", auto_adjust=True, progress=False)["Close"]
    raw = raw.dropna(how="all").ffill()
    # Exclude tickers with incomplete history so one short-lived ETF doesn't clip the full backtest window
    valid_cols = raw.columns[raw.notna().mean() > 0.90]
    return raw[valid_cols].dropna()


def get_optimal_weights(prices: pd.DataFrame, profile_name: str) -> pd.Series:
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

    def_idx = [i for i, t in enumerate(tickers) if ASSETS[t]["type"] in ("Gold Hedge ETF", "Debt / Cash")]
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if def_idx:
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


def backtest_sip(prices: pd.DataFrame, weights: pd.Series, lump_sum: float, monthly_sip: float, rebal: str):
    w = weights[weights > 0]
    px = prices[w.index]
    units = pd.Series(0.0, index=w.index)
    cashflows, history = [], []
    prev_m, prev_reb = None, None

    for i, (dt, row) in enumerate(px.iterrows()):
        inv_today = 0.0
        if i == 0 and lump_sum > 0:
            units += (lump_sum * w) / row
            inv_today += lump_sum
        if prev_m != dt.month and monthly_sip > 0:
            units += (monthly_sip * w) / row
            inv_today += monthly_sip
            prev_m = dt.month
        if inv_today > 0:
            cashflows.append((dt, -inv_today))

        val = float((units * row).sum())
        reb_key = (dt.year, (dt.month - 1) // 3) if rebal == "Q" else dt.year
        if prev_reb is not None and reb_key != prev_reb and val > 0:
            units = (val * w) / row
        prev_reb = reb_key

        history.append({"Date": dt, "Invested": -sum(c[1] for c in cashflows), "Value": val})

    df = pd.DataFrame(history).set_index("Date")
    df["DD"] = ((df["Value"] - df["Value"].cummax()) / df["Value"].cummax()) * 100

    # Nifty 50 SIP Benchmark
    b_units, b_m = 0.0, None
    for i, (dt, row) in enumerate(prices.iterrows()):
        b_px = float(row["NIFTYBEES.NS"])
        if i == 0 and lump_sum > 0:
            b_units += lump_sum / b_px
        if b_m != dt.month and monthly_sip > 0:
            b_units += monthly_sip / b_px
            b_m = dt.month
    bench_final = b_units * float(prices["NIFTYBEES.NS"].iloc[-1])

    final_val = df["Value"].iloc[-1]
    total_inv = df["Invested"].iloc[-1]
    daily_ret = df["Value"].pct_change().dropna()
    sharpe = ((daily_ret.mean() * 252) - RISK_FREE) / (daily_ret.std() * np.sqrt(252) + 1e-9)

    return df, {
        "invested": total_inv,
        "final": final_val,
        "profit": final_val - total_inv,
        "xirr": compute_xirr(cashflows + [(df.index[-1], final_val)]),
        "dd": float(df["DD"].min()),
        "sharpe": float(sharpe),
        "alpha": final_val - bench_final,
    }


# --- 3. STREAMLIT UI ---
st.set_page_config(page_title="India Quant Portfolio & SIP Backtester", page_icon="🇮🇳", layout="wide")
st.title("🇮🇳 Indian Market Portfolio Advisor & SIP Backtester")
st.caption("Out-of-sample backtested asset allocation across NSE Stocks, Index ETFs, Gold & Debt")

with st.sidebar:
    st.header("Capital & Risk Settings")
    profile = st.selectbox("Risk Profile", list(PROFILES.keys()), index=1)
    lump_sum = st.number_input("Initial Lump Sum (₹)", 0, 10000000, 50000, step=10000)
    monthly_sip = st.number_input("Monthly SIP (₹)", 1000, 500000, 10000, step=1000)
    period = st.selectbox("Total History Window", ["2y", "3y", "5y", "10y"], index=2)
    rebal = st.radio("Rebalancing", ["Q", "Y"], format_func=lambda x: "Quarterly" if x == "Q" else "Annual")

prices = fetch_nse_prices(period)
split = int(len(prices) * 0.4)  # 40% calibration, 60% unseen out-of-sample backtest
weights = get_optimal_weights(prices.iloc[:split], profile)
hist, m = backtest_sip(prices.iloc[split:], weights, lump_sum, monthly_sip, rebal)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Invested", f"₹{m['invested']:,.0f}")
c2.metric("Backtested Corpus", f"₹{m['final']:,.0f}", f"+₹{m['profit']:,.0f}")
c3.metric("Portfolio XIRR", f"{m['xirr']:.2f}%", f"vs Nifty50: ₹{m['alpha']:+,.0f}")
c4.metric("Max Drawdown", f"{m['dd']:.2f}%")
c5.metric("Sharpe Ratio", f"{m['sharpe']:.2f}")

left, right = st.columns([1.45, 1])
with left:
    st.subheader(f"Out-of-Sample SIP Growth ({hist.index[0].strftime('%b %Y')} – {hist.index[-1].strftime('%b %Y')})")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Value"], name="Portfolio Value (₹)", line=dict(color="#10B981", width=2.4)))
    fig.add_trace(go.Scatter(x=hist.index, y=hist["Invested"], name="Invested Principal (₹)", line=dict(color="#94A3B8", width=1.6, dash="dash")))
    fig.update_layout(height=400, template="plotly_dark", hovermode="x unified", yaxis_title="INR (₹)")
    st.plotly_chart(fig, width="stretch")

with right:
    st.subheader("Recommended Monthly SIP Split")
    rows = [
        {
            "Ticker": t.replace(".NS", ""),
            "Asset": ASSETS[t]["name"],
            "Category": ASSETS[t]["type"],
            "Weight (%)": round(w * 100, 1),
            "Monthly SIP (₹)": round(w * monthly_sip, 0),
        }
        for t, w in weights[weights > 0].items()
    ]
    alloc_df = pd.DataFrame(rows)
    pie = px.pie(alloc_df, values="Weight (%)", names="Ticker", hole=0.45, template="plotly_dark")
    pie.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(pie, width="stretch")

st.subheader("Actionable SIP & Lump-Sum Execution Plan")
st.dataframe(alloc_df, width="stretch", hide_index=True)