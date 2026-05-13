"""
QuantBeta — Walk-Forward HMM Market Regime Classifier
Dark-themed Streamlit dashboard with 2D + 3D visualizations.
No future leakage: features are shifted by 1 bar before any model sees them.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from scipy.stats import skew, kurtosis
import datetime

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="QuantBeta — Regime Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

DARK_BG   = "#0e1117"
CARD_BG   = "#1a1d27"
ACCENT1   = "#00d4ff"   # cyan  — low vol
ACCENT2   = "#ffd700"   # gold  — medium vol
ACCENT3   = "#ff4b4b"   # red   — high vol
TEXT      = "#e0e0e0"

REGIME_COLORS = {0: ACCENT1, 1: ACCENT2, 2: ACCENT3}
REGIME_NAMES  = {0: "Low Vol", 1: "Medium Vol", 2: "High Vol"}

_LAYOUT_BASE = dict(
    paper_bgcolor=DARK_BG,
    plot_bgcolor=CARD_BG,
    font=dict(color=TEXT, family="monospace"),
    xaxis=dict(gridcolor="#2a2d3a", zerolinecolor="#2a2d3a", showgrid=True),
    yaxis=dict(gridcolor="#2a2d3a", zerolinecolor="#2a2d3a", showgrid=True),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="#333"),
    colorway=[ACCENT1, ACCENT2, ACCENT3, "#a78bfa", "#34d399"],
)

def dark_layout(**overrides) -> dict:
    """Return base dark layout dict merged with caller overrides."""
    layout = dict(_LAYOUT_BASE)
    layout.update(overrides)
    return layout

st.markdown(f"""
<style>
    html, body, [class*="css"] {{
        background-color: {DARK_BG};
        color: {TEXT};
    }}
    .block-container {{ padding-top: 1rem; }}
    .metric-card {{
        background: {CARD_BG};
        border-radius: 10px;
        padding: 1rem 1.5rem;
        border-left: 4px solid {ACCENT1};
        margin-bottom: 0.5rem;
    }}
    .stMetric label {{ color: #888 !important; }}
    .stMetric [data-testid="stMetricValue"] {{ color: {ACCENT1} !important; font-size: 1.6rem; }}
    h1, h2, h3 {{ color: {ACCENT1}; }}
    .stSidebar {{ background-color: {CARD_BG}; }}
    div[data-testid="stSidebar"] .stSelectbox label,
    div[data-testid="stSidebar"] .stSlider label {{ color: {TEXT}; }}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR CONTROLS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## QuantBeta")
    st.markdown("<small style='color:#888'>Walk-Forward HMM Regime Classifier</small>", unsafe_allow_html=True)
    st.markdown("---")

    ticker = st.selectbox("Ticker", ["SPY", "QQQ", "IWM", "GLD", "TLT"], index=0)

    interval = st.selectbox(
        "Bar Interval",
        ["5m", "15m", "30m", "1h"],
        index=3,
        help="Use 1h for the full 2023 backtest window. Sub-hour bars are capped at 60 days by yfinance.",
    )
    yf_interval = interval

    st.markdown("**Backtest Window**")
    data_start = st.date_input("Start date", value=datetime.date(2024, 4, 1),
                               min_value=datetime.date(2010, 1, 1),
                               max_value=datetime.date(2030, 1, 1))
    data_end   = st.date_input("End date",   value=datetime.date.today(),
                               min_value=datetime.date(2010, 1, 1),
                               max_value=datetime.date(2030, 1, 1))

    if data_end <= data_start:
        st.error("End date must be after start date.")

    # 3-month training window in bars (63 trading days × bars per day)
    _bars_per_day = {"5m": 78, "15m": 26, "30m": 13, "1h": 7}
    train_window  = 30 * _bars_per_day.get(interval, 7)   # 30 trading days ≈ 6 weeks

    st.info(
        f"Training window: 6 weeks = {train_window:,} bars at {interval}"
    )

    st.markdown("---")
    st.markdown("**HMM Settings**")
    n_states      = st.slider("States", 2, 5, 3)
    retrain_every = st.slider("Retrain every N bars", 50, 2000, 200, step=50)

    st.markdown("---")
    st.markdown("**Strategy Settings**")
    regime_trade = st.multiselect(
        "Regimes to be LONG in",
        options=[0, 1, 2],
        format_func=lambda x: REGIME_NAMES[x],
        default=[0, 1],
    )
    transaction_cost_bps = st.slider("Transaction cost (bps)", 0, 20, 2)

    run_btn = st.button("Run Analysis", use_container_width=True, type="primary")

st.markdown("# QuantBeta — Market Regime Dashboard")
st.markdown(f"<small style='color:#888'>Walk-forward HMM · No-leakage feature engineering · {ticker}</small>", unsafe_allow_html=True)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def safe_step(length: int, target: int) -> int:
    """Downsample step that never divides by zero."""
    return max(1, length // max(1, target))

# Trading bars per year by interval (252 trading days)
BARS_PER_YEAR = {
    "1m":  252 * 390,
    "2m":  252 * 195,
    "5m":  252 * 78,
    "15m": 252 * 26,
    "30m": 252 * 13,
    "1h":  252 * 7,
}

def hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert '#rrggbb' to 'rgba(r,g,b,a)' — plotly doesn't accept 8-digit hex."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

# yfinance hard limits per interval (days of history available from today)
_YF_DAY_LIMIT = {"1m": 7, "2m": 60, "5m": 60, "15m": 60, "30m": 60, "1h": 730}

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_data(ticker: str, interval: str, start: str, end: str) -> pd.DataFrame:
    today = datetime.date.today()

    # Clamp start to what yfinance actually holds
    max_days     = _YF_DAY_LIMIT.get(interval, 60)
    earliest     = today - datetime.timedelta(days=max_days - 1)
    start_dt     = max(datetime.date.fromisoformat(start), earliest)
    end_dt       = datetime.date.fromisoformat(end)

    if start_dt >= end_dt:
        # Requested window is entirely beyond yfinance's limit
        return pd.DataFrame()

    # yfinance end is exclusive — add 1 day to include the chosen end date
    end_exclusive = (end_dt + datetime.timedelta(days=1)).isoformat()

    df = yf.download(ticker,
                     start=start_dt.isoformat(),
                     end=end_exclusive,
                     interval=interval,
                     auto_adjust=True,
                     progress=False)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    if df.empty:
        return df

    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df.sort_index(inplace=True)
    df.index = pd.to_datetime(df.index)

    # Strip timezone for consistent tz-naive comparisons everywhere
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)

    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer features using ONLY past data.
    Every feature is shifted by 1 bar — no future leakage.
    """
    c = df["Close"].copy()
    v = df["Volume"].copy()

    log_ret    = np.log(c / c.shift(1))
    vol_10     = log_ret.rolling(10).std()
    vol_50     = log_ret.rolling(50).std()
    vol_200    = log_ret.rolling(200).std()
    hl_vol     = np.log(df["High"] / df["Low"])
    vol_ratio  = vol_10 / (vol_50 + 1e-10)
    vol_regime = (vol_10 - vol_50) / (vol_200 + 1e-10)
    vol_norm   = (v - v.rolling(50).mean()) / (v.rolling(50).std() + 1e-10)
    price_mom  = c / c.rolling(20).mean() - 1

    feat = pd.DataFrame({
        "log_ret":    log_ret,
        "vol_10":     vol_10,
        "vol_50":     vol_50,
        "vol_200":    vol_200,
        "hl_vol":     hl_vol,
        "vol_ratio":  vol_ratio,
        "vol_regime": vol_regime,
        "vol_norm":   vol_norm,
        "price_mom":  price_mom,
    }, index=df.index)

    # CRITICAL: shift ALL features by 1 to avoid any future leakage
    feat = feat.shift(1)
    feat.dropna(inplace=True)
    return feat


def sort_states_by_volatility(model: GaussianHMM, n_states: int) -> dict:
    vols  = [np.sqrt(model.covars_[s][0, 0]) for s in range(n_states)]
    order = np.argsort(vols)
    return {int(order[i]): i for i in range(n_states)}


def walk_forward_hmm(
    feat: pd.DataFrame,
    train_window: int,
    retrain_every: int,
    n_states: int,
) -> pd.Series:
    regimes   = pd.Series(index=feat.index, dtype=float)
    scaler    = StandardScaler()
    model     = None
    state_map = {}
    cols      = feat.columns.tolist()
    total     = len(feat)

    progress_bar = st.progress(0, text="Walk-forward training...")

    for i in range(train_window, total):
        if (i - train_window) % retrain_every == 0 or model is None:
            train_slice  = feat.iloc[i - train_window : i][cols].values
            scaled_train = scaler.fit_transform(train_slice)
            try:
                model = GaussianHMM(
                    n_components=n_states,
                    covariance_type="full",
                    n_iter=100,
                    random_state=42,
                    tol=1e-3,
                )
                model.fit(scaled_train)
                state_map = sort_states_by_volatility(model, n_states)
            except Exception:
                pass

        if model is not None:
            bar        = feat.iloc[i][cols].values.reshape(1, -1)
            bar_scaled = scaler.transform(bar)
            raw_state  = model.predict(bar_scaled)[0]
            regimes.iloc[i] = state_map.get(int(raw_state), 0)

        if i % 200 == 0:
            pct = int((i - train_window) / (total - train_window) * 100)
            progress_bar.progress(min(pct, 99), text=f"Walk-forward training... {pct}%")

    progress_bar.progress(100, text="Done!")
    progress_bar.empty()
    return regimes.dropna().astype(int)


def compute_strategy(
    close: pd.Series,
    regimes: pd.Series,
    long_regimes: list,
    cost_bps: float,
) -> pd.DataFrame:
    cost = cost_bps / 10_000
    df   = pd.DataFrame({"close": close, "regime": regimes}).dropna()
    df["ret"]        = np.log(df["close"] / df["close"].shift(1))
    df["position"]   = df["regime"].isin(long_regimes).astype(float)
    df["trade"]      = df["position"].diff().abs()
    df["strat_ret"]  = df["position"].shift(1) * df["ret"] - df["trade"] * cost
    df["bh_equity"]  = np.exp(df["ret"].cumsum())
    df["strat_equity"]   = np.exp(df["strat_ret"].fillna(0).cumsum())
    df["drawdown_bh"]    = df["bh_equity"]    / df["bh_equity"].cummax()    - 1
    df["drawdown_strat"] = df["strat_equity"] / df["strat_equity"].cummax() - 1
    df.dropna(inplace=True)
    return df


def annualise(ret_series: pd.Series, bars_per_year: int = 252 * 7) -> dict:
    r = ret_series.dropna()
    n = len(r)
    if n < 2:
        return {}
    total_ret = np.exp(r.sum()) - 1
    ann_ret   = (1 + total_ret) ** (bars_per_year / n) - 1
    ann_vol   = r.std() * np.sqrt(bars_per_year)
    sharpe    = ann_ret / ann_vol if ann_vol > 0 else 0
    eq        = np.exp(r.cumsum())
    max_dd    = (eq / eq.cummax() - 1).min()
    calmar    = ann_ret / abs(max_dd) if max_dd < 0 else np.nan
    wins      = (r > 0).sum() / n
    return dict(
        total_ret=total_ret, ann_ret=ann_ret, ann_vol=ann_vol,
        sharpe=sharpe, max_dd=max_dd, calmar=calmar,
        win_rate=wins, n_bars=n, skewness=skew(r), kurt=kurtosis(r),
    )

# ─────────────────────────────────────────────────────────────────────────────
# MAIN EXECUTION
# ─────────────────────────────────────────────────────────────────────────────
if not run_btn:
    st.markdown("""
    <div style='text-align:center; padding: 5rem 2rem; color:#555'>
        <h2 style='color:#555'>Configure parameters in the sidebar and click Run Analysis</h2>
        <p>Walk-forward HMM · Zero future leakage · Dark dashboard</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

start_str = data_start.isoformat()
end_str   = data_end.isoformat()

with st.spinner(f"Fetching {ticker} {yf_interval} | {start_str} to {end_str}..."):
    raw = fetch_data(ticker, yf_interval, start_str, end_str)

if raw.empty:
    max_days = _YF_DAY_LIMIT.get(yf_interval, 60)
    earliest = (datetime.date.today() - datetime.timedelta(days=max_days - 1)).isoformat()
    st.error(
        f"No data returned for {ticker} / {yf_interval}. "
        f"The {yf_interval} interval only holds the last {max_days} days of history "
        f"(earliest available: {earliest}). "
        f"Your end date {end_str} may also be beyond that limit — try moving it closer to today."
    )
    st.stop()

MIN_PREDICT_BARS = 50
if len(raw) < train_window + MIN_PREDICT_BARS:
    old_tw       = train_window
    train_window = max(50, len(raw) - MIN_PREDICT_BARS)
    st.warning(
        f"Only {len(raw):,} bars available for `{yf_interval}` in the selected window. "
        f"Training window auto-reduced from {old_tw} to **{train_window}** bars. "
        f"Use 1h interval for a multi-year backtest."
    )

st.success(
    f"Loaded {len(raw):,} bars for {ticker}  |  "
    f"{raw.index[0].strftime('%Y-%m-%d %H:%M')} to {raw.index[-1].strftime('%Y-%m-%d %H:%M')}"
)

with st.spinner("Engineering features (no leakage)..."):
    feat = build_features(raw)

regimes       = walk_forward_hmm(feat, train_window, retrain_every, n_states)
strat_df      = compute_strategy(raw["Close"], regimes, regime_trade, transaction_cost_bps)
_bpy          = BARS_PER_YEAR.get(yf_interval, 252 * 7)
bh_stats      = annualise(strat_df["ret"],       bars_per_year=_bpy)
str_stats     = annualise(strat_df["strat_ret"], bars_per_year=_bpy)
regime_counts = regimes.value_counts().sort_index()

# ─────────────────────────────────────────────────────────────────────────────
# TAB LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Price & Regimes",
    "3D Market Map",
    "Volatility Surface",
    "Feature Space",
    "Strategy vs B&H",
    "Detailed Results",
])

# ═══════════════════════════════════════════════════════════════════════════
# TAB 1 — PRICE & REGIMES
# ═══════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Price Chart with Regime Overlay")

    plot_df = strat_df.copy()
    plot_df["regime"] = regimes.reindex(plot_df.index)

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.25, 0.20],
        vertical_spacing=0.04,
        subplot_titles=("Price + Regimes", "Volatility (10-bar rolling)", "Volume"),
    )

    # Regime background shading
    prev_r, prev_t = None, None
    for ts, r in regimes.items():
        if r != prev_r:
            if prev_r is not None:
                fig.add_vrect(
                    x0=prev_t, x1=ts,
                    fillcolor=REGIME_COLORS.get(int(prev_r), "#333"),
                    opacity=0.12, line_width=0,
                    row=1, col=1,
                )
            prev_r, prev_t = r, ts
    if prev_r is not None and prev_t is not None:
        fig.add_vrect(
            x0=prev_t, x1=regimes.index[-1],
            fillcolor=REGIME_COLORS.get(int(prev_r), "#333"),
            opacity=0.12, line_width=0,
            row=1, col=1,
        )

    fig.add_trace(go.Candlestick(
        x=raw.index,
        open=raw["Open"], high=raw["High"],
        low=raw["Low"],   close=raw["Close"],
        increasing_line_color=ACCENT1,
        decreasing_line_color=ACCENT3,
        name="OHLC",
    ), row=1, col=1)

    log_ret  = np.log(raw["Close"] / raw["Close"].shift(1))
    vol_line = log_ret.rolling(10).std().reindex(plot_df.index)
    fig.add_trace(go.Scatter(
        x=vol_line.index, y=vol_line * 100,
        mode="lines", line=dict(color=ACCENT2, width=1),
        name="Vol %",
    ), row=2, col=1)

    bar_colors = [ACCENT1 if c >= o else ACCENT3
                  for o, c in zip(raw["Open"], raw["Close"])]
    fig.add_trace(go.Bar(
        x=raw.index, y=raw["Volume"],
        marker_color=bar_colors, opacity=0.6, name="Volume",
    ), row=3, col=1)

    fig.update_layout(
        **dark_layout(
        height=700,
        xaxis_rangeslider_visible=False,
        title=dict(text=f"{ticker} — Walk-Forward HMM Regimes", font=dict(size=16, color=ACCENT1)),
        showlegend=False,
    )
    )
    st.plotly_chart(fig, use_container_width=True)

    # Regime timeline heatmap
    st.markdown("### Regime Timeline Heatmap")
    regime_arr   = regimes.values.reshape(1, -1)
    custom_scale = [[0, ACCENT1], [0.5, ACCENT2], [1.0, ACCENT3]]

    fig_heat = go.Figure(go.Heatmap(
        z=regime_arr,
        x=regimes.index,
        colorscale=custom_scale,
        showscale=True,
        colorbar=dict(tickvals=[0, 1, 2], ticktext=["Low", "Med", "High"], title="Regime"),
        zmin=0, zmax=n_states - 1,
    ))
    fig_heat.update_layout(
        **dark_layout(
        height=130,
        yaxis=dict(visible=False),
        title=dict(text="Regime Label Through Time", font=dict(color=ACCENT1, size=13)),
        margin=dict(l=10, r=10, t=40, b=10),
    )
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("### Regime Distribution")
        labels  = [REGIME_NAMES.get(int(k), str(k)) for k in regime_counts.index]
        fig_pie = go.Figure(go.Pie(
            labels=labels,
            values=regime_counts.values,
            hole=0.45,
            marker=dict(colors=[REGIME_COLORS.get(int(k), "#888") for k in regime_counts.index]),
            textinfo="label+percent",
        ))
        fig_pie.update_layout(
            **dark_layout(
            height=320, showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
        )
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.markdown("### Avg Return per Regime")
        ret_by_regime = strat_df.groupby(regimes.reindex(strat_df.index))["ret"].mean() * 1e4
        fig_bar = go.Figure(go.Bar(
            x=[REGIME_NAMES.get(int(k), str(k)) for k in ret_by_regime.index],
            y=ret_by_regime.values,
            marker_color=[REGIME_COLORS.get(int(k), "#888") for k in ret_by_regime.index],
            text=[f"{v:.2f} bps" for v in ret_by_regime.values],
            textposition="outside",
        ))
        fig_bar.update_layout(
            **dark_layout(
            height=320,
            yaxis_title="Mean Return (bps / bar)",
            margin=dict(l=10, r=10, t=10, b=10),
        )
        )
        st.plotly_chart(fig_bar, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 2 — 3D MARKET MAP
# A full 3D trajectory: X=time, Y=price, Z=volatility, color=regime
# ═══════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### 3D Market Map — Price · Volatility · Time")
    st.markdown(
        "<small style='color:#888'>Each point is one bar. "
        "The path traces the market's journey through price and volatility space over time. "
        "Color = predicted regime.</small>",
        unsafe_allow_html=True,
    )

    # Build aligned dataframe for the map
    log_r_map  = np.log(raw["Close"] / raw["Close"].shift(1))
    vol10_map  = log_r_map.rolling(10).std() * 100
    vol50_map  = log_r_map.rolling(50).std() * 100

    map_df = pd.DataFrame({
        "price":   raw["Close"],
        "vol10":   vol10_map,
        "vol50":   vol50_map,
        "log_ret": log_r_map * 100,
    }).reindex(regimes.index).copy()
    map_df["regime"] = regimes
    map_df.dropna(inplace=True)

    # Downsample for browser performance
    step   = safe_step(len(map_df), 3000)
    mp     = map_df.iloc[::step].copy()
    mp["t_idx"] = np.arange(len(mp))

    fig_map = go.Figure()

    # Plot each regime as its own trace for clean legend
    for rid in sorted(mp["regime"].unique()):
        sub = mp[mp["regime"] == rid]
        fig_map.add_trace(go.Scatter3d(
            x=sub["t_idx"],
            y=sub["price"],
            z=sub["vol10"],
            mode="markers",
            marker=dict(
                size=2.8,
                color=REGIME_COLORS.get(int(rid), "#888"),
                opacity=0.75,
                line=dict(width=0),
            ),
            name=REGIME_NAMES.get(int(rid), str(rid)),
            text=[
                f"Time: {ts.strftime('%m-%d %H:%M')}<br>"
                f"Price: {row.price:.2f}<br>"
                f"Vol10: {row.vol10:.4f}%<br>"
                f"Regime: {REGIME_NAMES.get(int(row.regime), str(int(row.regime)))}"
                for ts, row in sub.iterrows()
            ],
            hoverinfo="text",
        ))

    # Overlay a thin line tracing the full path (neutral color)
    fig_map.add_trace(go.Scatter3d(
        x=mp["t_idx"],
        y=mp["price"],
        z=mp["vol10"],
        mode="lines",
        line=dict(color="rgba(255,255,255,0.08)", width=1),
        name="Path",
        showlegend=False,
        hoverinfo="skip",
    ))

    fig_map.update_layout(
        **dark_layout(
        height=680,
        scene=dict(
            xaxis=dict(
                title="Bar Index (time)",
                backgroundcolor=CARD_BG,
                gridcolor="#2a2d3a",
                color=TEXT,
            ),
            yaxis=dict(
                title="Price",
                backgroundcolor=CARD_BG,
                gridcolor="#2a2d3a",
                color=TEXT,
            ),
            zaxis=dict(
                title="10-bar Vol %",
                backgroundcolor=CARD_BG,
                gridcolor="#2a2d3a",
                color=TEXT,
            ),
            bgcolor=DARK_BG,
            camera=dict(eye=dict(x=1.6, y=-1.6, z=0.8)),
        ),
        title=dict(
            text=f"{ticker} — 3D Market State Map (Time x Price x Volatility)",
            font=dict(color=ACCENT1, size=16),
        ),
        legend=dict(font=dict(color=TEXT, size=12)),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # ── 3D Log-Return Trajectory ──
    st.markdown("### 3D Return Trajectory — Consecutive Bar Returns")
    st.markdown(
        "<small style='color:#888'>X = return(t-2), Y = return(t-1), Z = return(t). "
        "Lag-embedded phase space reveals regime structure in return dynamics.</small>",
        unsafe_allow_html=True,
    )

    ret_arr = (log_r_map * 100).reindex(regimes.index).dropna()
    lag_df  = pd.DataFrame({
        "r0": ret_arr.shift(2),
        "r1": ret_arr.shift(1),
        "r2": ret_arr,
    }).dropna()
    lag_df["regime"] = regimes.reindex(lag_df.index)
    lag_df.dropna(inplace=True)

    step_lag = safe_step(len(lag_df), 3000)
    lag_s    = lag_df.iloc[::step_lag]

    fig_lag = go.Figure()
    for rid in sorted(lag_s["regime"].unique()):
        sub = lag_s[lag_s["regime"] == rid]
        fig_lag.add_trace(go.Scatter3d(
            x=sub["r0"], y=sub["r1"], z=sub["r2"],
            mode="markers",
            marker=dict(
                size=2.5,
                color=REGIME_COLORS.get(int(rid), "#888"),
                opacity=0.65,
                line=dict(width=0),
            ),
            name=REGIME_NAMES.get(int(rid), str(rid)),
        ))

    fig_lag.update_layout(
        **dark_layout(
        height=580,
        scene=dict(
            xaxis=dict(title="Return t-2 (%)", backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            yaxis=dict(title="Return t-1 (%)", backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            zaxis=dict(title="Return t   (%)", backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            bgcolor=DARK_BG,
            camera=dict(eye=dict(x=1.4, y=1.4, z=1.0)),
        ),
        title=dict(
            text="Lag-Embedded Return Phase Space — Regime Separation",
            font=dict(color=ACCENT1, size=15),
        ),
        legend=dict(font=dict(color=TEXT, size=12)),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    )
    st.plotly_chart(fig_lag, use_container_width=True)

    # ── 3D Regime Probability Landscape ──
    st.markdown("### 3D Regime Density Landscape")
    st.markdown(
        "<small style='color:#888'>Kernel-estimated density of each regime in "
        "(vol10, vol50) space, shown as stacked surfaces.</small>",
        unsafe_allow_html=True,
    )

    from scipy.stats import gaussian_kde

    grid_n = 40
    v10_range = np.linspace(map_df["vol10"].quantile(0.02), map_df["vol10"].quantile(0.98), grid_n)
    v50_range = np.linspace(map_df["vol50"].quantile(0.02), map_df["vol50"].quantile(0.98), grid_n)
    GX, GY   = np.meshgrid(v10_range, v50_range)
    grid_pts  = np.vstack([GX.ravel(), GY.ravel()])

    fig_dens = go.Figure()
    z_offset  = 0.0
    for rid in sorted(map_df["regime"].unique()):
        sub = map_df[map_df["regime"] == rid][["vol10", "vol50"]].dropna()
        if len(sub) < 10:
            continue
        try:
            kde = gaussian_kde(sub.values.T, bw_method=0.3)
            Z   = kde(grid_pts).reshape(grid_n, grid_n)
            Z   = Z / Z.max()   # normalise to [0, 1]
        except Exception:
            continue

        fig_dens.add_trace(go.Surface(
            x=GX, y=GY, z=Z + z_offset,
            colorscale=[[0,   "rgba(0,0,0,0)"],
                        [0.4, hex_to_rgba(REGIME_COLORS.get(int(rid), "#888888"), 0.4)],
                        [1.0, REGIME_COLORS.get(int(rid), "#888")]],
            showscale=False,
            opacity=0.70,
            name=REGIME_NAMES.get(int(rid), str(rid)),
            showlegend=True,
            contours=dict(z=dict(show=False)),
        ))
        z_offset += 0.1   # vertical separation between surfaces

    fig_dens.update_layout(
        **dark_layout(
        height=560,
        scene=dict(
            xaxis=dict(title="Vol-10 %", backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            yaxis=dict(title="Vol-50 %", backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            zaxis=dict(title="Density",  backgroundcolor=CARD_BG, gridcolor="#2a2d3a", color=TEXT),
            bgcolor=DARK_BG,
            camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2)),
        ),
        title=dict(
            text="Regime KDE Density Landscape (Vol-10 x Vol-50)",
            font=dict(color=ACCENT1, size=15),
        ),
        legend=dict(font=dict(color=TEXT, size=12)),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    )
    st.plotly_chart(fig_dens, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 3 — VOLATILITY SURFACE
# ═══════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Volatility Surface — Multi-Window Rolling Std over Time")

    aligned  = feat.reindex(regimes.index).dropna()
    sample   = aligned.iloc[:: safe_step(len(aligned), 800)]

    t_idx   = np.arange(len(sample))
    windows = [10, 25, 50, 100, 200]
    log_r   = np.log(raw["Close"] / raw["Close"].shift(1))

    Z_rows = []
    for w in windows:
        row = log_r.rolling(w).std().reindex(sample.index).values * 100
        Z_rows.append(row)

    Z    = np.array(Z_rows)
    X, Y = np.meshgrid(t_idx, windows)

    fig_surf = go.Figure(go.Surface(
        x=X, y=Y, z=Z,
        colorscale=[[0, ACCENT1], [0.5, ACCENT2], [1.0, ACCENT3]],
        opacity=0.88,
        contours=dict(z=dict(show=True, usecolormap=True, highlightcolor=ACCENT1, project_z=True)),
        colorbar=dict(title="Vol %", tickfont=dict(color=TEXT)),
    ))
    fig_surf.update_layout(
        **dark_layout(
        height=580,
        scene=dict(
            xaxis=dict(title="Bar Index",      backgroundcolor=CARD_BG, gridcolor="#333", color=TEXT),
            yaxis=dict(title="Rolling Window", backgroundcolor=CARD_BG, gridcolor="#333",
                       tickvals=windows, color=TEXT),
            zaxis=dict(title="Volatility %",   backgroundcolor=CARD_BG, gridcolor="#333", color=TEXT),
            bgcolor=DARK_BG,
        ),
        title=dict(text="Multi-Window Volatility Surface", font=dict(color=ACCENT1, size=16)),
        margin=dict(l=0, r=0, t=60, b=0),
    )
    )
    st.plotly_chart(fig_surf, use_container_width=True)

    st.markdown("### Volatility Distribution by Regime")
    vol10 = (log_r.rolling(10).std() * 100).reindex(regimes.index)
    cols_vol = st.columns(min(n_states, 3))
    for col_v, reg_id in zip(cols_vol, sorted(regime_counts.index)):
        mask   = regimes == reg_id
        v_data = vol10[mask].dropna()
        fig_v  = go.Figure(go.Histogram(
            x=v_data, nbinsx=60,
            marker_color=REGIME_COLORS[int(reg_id)], opacity=0.85,
        ))
        fig_v.update_layout(
            **dark_layout(
            height=250,
            title=dict(text=f"{REGIME_NAMES[int(reg_id)]} — Vol Distribution",
                       font=dict(color=REGIME_COLORS[int(reg_id)], size=12)),
            xaxis_title="10-bar Vol %",
            yaxis_title="Count",
            margin=dict(l=10, r=10, t=40, b=10),
            showlegend=False,
        )
        )
        col_v.plotly_chart(fig_v, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 4 — 3D FEATURE SPACE
# ═══════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown("### 3D Feature Space — Regime Clusters")

    aligned3d = feat[["vol_10", "vol_50", "log_ret"]].reindex(regimes.index).copy()
    aligned3d["regime"] = regimes
    aligned3d.dropna(inplace=True)

    step = safe_step(len(aligned3d), 2000)
    s    = aligned3d.iloc[::step]

    fig_3d = go.Figure()
    for rid in sorted(s["regime"].unique()):
        sub = s[s["regime"] == rid]
        fig_3d.add_trace(go.Scatter3d(
            x=sub["log_ret"] * 100,
            y=sub["vol_10"]  * 100,
            z=sub["vol_50"]  * 100,
            mode="markers",
            marker=dict(size=2.5, color=REGIME_COLORS.get(int(rid), "#888"),
                        opacity=0.70, line=dict(width=0)),
            name=REGIME_NAMES.get(int(rid), str(rid)),
        ))

    fig_3d.update_layout(
        **dark_layout(
        height=580,
        scene=dict(
            xaxis=dict(title="Log Return %", backgroundcolor=CARD_BG, gridcolor="#333", color=TEXT),
            yaxis=dict(title="Vol-10 %",     backgroundcolor=CARD_BG, gridcolor="#333", color=TEXT),
            zaxis=dict(title="Vol-50 %",     backgroundcolor=CARD_BG, gridcolor="#333", color=TEXT),
            bgcolor=DARK_BG,
        ),
        title=dict(text="3D Regime Clusters (vol-10 x vol-50 x log-return)",
                   font=dict(color=ACCENT1, size=15)),
        legend=dict(font=dict(color=TEXT)),
    )
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    st.markdown("### Feature Correlation Matrix")
    feat_sample = feat.dropna().iloc[:: safe_step(len(feat.dropna()), 3000)]
    corr        = feat_sample.corr()

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values,
        x=corr.columns, y=corr.index,
        colorscale=[[0, ACCENT3], [0.5, DARK_BG], [1.0, ACCENT1]],
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=9),
        colorbar=dict(title="rho", tickfont=dict(color=TEXT)),
    ))
    fig_corr.update_layout(
        **dark_layout(
        height=420,
        title=dict(text="Feature Correlation Heatmap", font=dict(color=ACCENT1, size=14)),
        margin=dict(l=10, r=10, t=50, b=10),
    )
    )
    st.plotly_chart(fig_corr, use_container_width=True)

    st.markdown("### Parallel Coordinates — Regime Separation")
    pc_cols = ["log_ret", "vol_10", "vol_50", "vol_ratio", "vol_norm"]
    pc_df   = feat[pc_cols].reindex(regimes.index).copy()
    pc_df["regime"] = regimes
    pc_df.dropna(inplace=True)
    pc_s = pc_df.iloc[:: safe_step(len(pc_df), 1500)]

    fig_pc = go.Figure(go.Parcoords(
        line=dict(
            color=pc_s["regime"],
            colorscale=[[0, ACCENT1], [0.5, ACCENT2], [1.0, ACCENT3]],
            showscale=True,
            cmin=0, cmax=n_states - 1,
            colorbar=dict(
                tickvals=list(range(n_states)),
                ticktext=[REGIME_NAMES.get(i, str(i)) for i in range(n_states)],
                title="Regime",
                tickfont=dict(color=TEXT),
            ),
        ),
        dimensions=[dict(label=c, values=pc_s[c]) for c in pc_cols],
    ))
    fig_pc.update_layout(
        **dark_layout(
        height=400,
        title=dict(text="Parallel Coordinates — Feature Profiles by Regime",
                   font=dict(color=ACCENT1, size=14)),
    )
    )
    st.plotly_chart(fig_pc, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════
# TAB 5 — STRATEGY VS BUY & HOLD
# ═══════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown("### Equity Curves — Strategy vs Buy & Hold")

    fig_eq = go.Figure()
    fig_eq.add_trace(go.Scatter(
        x=strat_df.index, y=strat_df["bh_equity"],
        mode="lines", line=dict(color=ACCENT2, width=1.5),
        name="Buy & Hold",
        fill="tozeroy", fillcolor="rgba(255,215,0,0.05)",
    ))
    fig_eq.add_trace(go.Scatter(
        x=strat_df.index, y=strat_df["strat_equity"],
        mode="lines", line=dict(color=ACCENT1, width=2),
        name="HMM Strategy",
        fill="tozeroy", fillcolor="rgba(0,212,255,0.05)",
    ))
    fig_eq.update_layout(
        **dark_layout(
        height=360,
        yaxis_title="Equity (1 = start)",
        title=dict(text="Cumulative Equity", font=dict(color=ACCENT1, size=15)),
    )
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    st.markdown("### Drawdown")
    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=strat_df.index, y=strat_df["drawdown_bh"] * 100,
        mode="lines", line=dict(color=ACCENT2, width=1),
        fill="tozeroy", fillcolor="rgba(255,215,0,0.08)",
        name="B&H DD",
    ))
    fig_dd.add_trace(go.Scatter(
        x=strat_df.index, y=strat_df["drawdown_strat"] * 100,
        mode="lines", line=dict(color=ACCENT1, width=1.5),
        fill="tozeroy", fillcolor="rgba(0,212,255,0.08)",
        name="Strategy DD",
    ))
    fig_dd.update_layout(
        **dark_layout(
        height=300,
        yaxis_title="Drawdown %",
        title=dict(text="Drawdown Comparison", font=dict(color=ACCENT1, size=14)),
    )
    )
    st.plotly_chart(fig_dd, use_container_width=True)

    st.markdown("### Rolling 200-bar Sharpe")
    rs_window = 200
    rs_strat  = strat_df["strat_ret"].rolling(rs_window).mean() / strat_df["strat_ret"].rolling(rs_window).std()
    rs_bh     = strat_df["ret"].rolling(rs_window).mean()       / strat_df["ret"].rolling(rs_window).std()

    fig_rs = go.Figure()
    fig_rs.add_trace(go.Scatter(
        x=strat_df.index, y=rs_bh,
        mode="lines", line=dict(color=ACCENT2, width=1), name="B&H Sharpe",
    ))
    fig_rs.add_trace(go.Scatter(
        x=strat_df.index, y=rs_strat,
        mode="lines", line=dict(color=ACCENT1, width=1.5), name="Strategy Sharpe",
    ))
    fig_rs.add_hline(y=0, line_color="#555", line_dash="dash")
    fig_rs.update_layout(
        **dark_layout(
        height=280,
        yaxis_title="Sharpe (rolling)",
        title=dict(text=f"Rolling {rs_window}-bar Sharpe", font=dict(color=ACCENT1, size=14)),
    )
    )
    st.plotly_chart(fig_rs, use_container_width=True)

    st.markdown("### Return Distributions")
    fig_rd = go.Figure()
    fig_rd.add_trace(go.Histogram(
        x=strat_df["ret"] * 1e4, nbinsx=120,
        marker_color=ACCENT2, opacity=0.55, name="Buy & Hold",
    ))
    fig_rd.add_trace(go.Histogram(
        x=strat_df["strat_ret"] * 1e4, nbinsx=120,
        marker_color=ACCENT1, opacity=0.55, name="Strategy",
    ))
    fig_rd.update_layout(
        **dark_layout(
        height=300,
        barmode="overlay",
        xaxis_title="Return (bps)",
        title=dict(text="Return Distribution Overlay", font=dict(color=ACCENT1, size=14)),
    )
    )
    st.plotly_chart(fig_rd, use_container_width=True)

    st.markdown("### Monthly Returns Heatmap")

    def monthly_heatmap(ret_series: pd.Series, title: str, color: str) -> go.Figure:
        monthly = np.exp(ret_series.resample("ME").sum()) - 1
        monthly = monthly.dropna()
        if monthly.empty:
            return go.Figure()
        df_m = pd.DataFrame({
            "year":  monthly.index.year,
            "month": monthly.index.month,
            "ret":   monthly.values * 100,
        })
        pivot = df_m.pivot(index="year", columns="month", values="ret")
        month_labels  = ["Jan","Feb","Mar","Apr","May","Jun",
                         "Jul","Aug","Sep","Oct","Nov","Dec"]
        cols_present  = [month_labels[c - 1] for c in pivot.columns]
        fig_m = go.Figure(go.Heatmap(
            z=pivot.values,
            x=cols_present,
            y=[str(y) for y in pivot.index],
            colorscale=[[0, ACCENT3], [0.5, CARD_BG], [1.0, ACCENT1]],
            zmid=0,
            text=np.round(pivot.values, 1),
            texttemplate="%{text}%",
            textfont=dict(size=9),
            colorbar=dict(title="Ret %", tickfont=dict(color=TEXT)),
        ))
        fig_m.update_layout(
            **dark_layout(
            height=220,
            title=dict(text=title, font=dict(color=color, size=13)),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        )
        return fig_m

    col_bh, col_st = st.columns(2)
    fig_bh_m = monthly_heatmap(strat_df["ret"],       "Buy & Hold Monthly Returns %", ACCENT2)
    fig_st_m = monthly_heatmap(strat_df["strat_ret"], "Strategy Monthly Returns %",   ACCENT1)
    if fig_bh_m.data:
        col_bh.plotly_chart(fig_bh_m, use_container_width=True)
    if fig_st_m.data:
        col_st.plotly_chart(fig_st_m, use_container_width=True)
    if not fig_bh_m.data:
        st.info("Monthly heatmap requires data spanning at least 2 calendar months.")


# ═══════════════════════════════════════════════════════════════════════════
# TAB 6 — DETAILED RESULTS
# ═══════════════════════════════════════════════════════════════════════════
with tab6:
    st.markdown("## Detailed Results & Statistics")

    cols     = st.columns(4)
    metrics_bh  = bh_stats
    metrics_str = str_stats

    def fmt(v, pct=True):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v*100:.2f}%" if pct else f"{v:.3f}"

    with cols[0]:
        st.markdown(
            f"<div class='metric-card'><b style='color:{ACCENT2}'>Buy & Hold</b><br>"
            f"Total Return: <b>{fmt(metrics_bh.get('total_ret'))}</b><br>"
            f"Ann. Return: <b>{fmt(metrics_bh.get('ann_ret'))}</b><br>"
            f"Ann. Vol: <b>{fmt(metrics_bh.get('ann_vol'))}</b><br>"
            f"Sharpe: <b>{fmt(metrics_bh.get('sharpe'), False)}</b><br>"
            f"Max DD: <b>{fmt(metrics_bh.get('max_dd'))}</b>"
            "</div>", unsafe_allow_html=True
        )
    with cols[1]:
        st.markdown(
            f"<div class='metric-card'><b style='color:{ACCENT1}'>HMM Strategy</b><br>"
            f"Total Return: <b>{fmt(metrics_str.get('total_ret'))}</b><br>"
            f"Ann. Return: <b>{fmt(metrics_str.get('ann_ret'))}</b><br>"
            f"Ann. Vol: <b>{fmt(metrics_str.get('ann_vol'))}</b><br>"
            f"Sharpe: <b>{fmt(metrics_str.get('sharpe'), False)}</b><br>"
            f"Max DD: <b>{fmt(metrics_str.get('max_dd'))}</b>"
            "</div>", unsafe_allow_html=True
        )
    with cols[2]:
        excess_sharpe  = (metrics_str.get("sharpe", 0) or 0) - (metrics_bh.get("sharpe", 0) or 0)
        dd_improvement = (metrics_bh.get("max_dd", 0) or 0) - (metrics_str.get("max_dd", 0) or 0)
        st.markdown(
            f"<div class='metric-card'><b style='color:#a78bfa'>Alpha / Edge</b><br>"
            f"Excess Sharpe: <b>{excess_sharpe:.3f}</b><br>"
            f"DD Improvement: <b>{dd_improvement*100:.2f}%</b><br>"
            f"Win Rate: <b>{fmt(metrics_str.get('win_rate'))}</b><br>"
            f"Calmar: <b>{fmt(metrics_str.get('calmar'), False)}</b><br>"
            f"Skew: <b>{metrics_str.get('skewness', 0):.3f}</b>"
            "</div>", unsafe_allow_html=True
        )
    with cols[3]:
        n_trades = int(strat_df["trade"].sum())
        time_in  = strat_df["position"].mean()
        avg_dur  = len(strat_df) / max(n_trades, 1)
        st.markdown(
            f"<div class='metric-card'><b style='color:{ACCENT3}'>Trade Metrics</b><br>"
            f"Trades: <b>{n_trades}</b><br>"
            f"Time in Market: <b>{time_in*100:.1f}%</b><br>"
            f"Avg Trade Dur: <b>{avg_dur:.0f} bars</b><br>"
            f"Cost (bps): <b>{transaction_cost_bps}</b><br>"
            f"N Bars: <b>{metrics_str.get('n_bars', 0):,}</b>"
            "</div>", unsafe_allow_html=True
        )

    st.markdown("---")
    st.markdown("### Per-Regime Statistics")
    regime_stats_rows = []
    for rid in sorted(regime_counts.index):
        mask = regimes.reindex(strat_df.index) == rid
        r    = strat_df.loc[mask, "ret"]
        s    = annualise(r, bars_per_year=_bpy)
        regime_stats_rows.append({
            "Regime":         REGIME_NAMES.get(int(rid), str(rid)),
            "Count":          int(regime_counts.get(rid, 0)),
            "% of Time":      f"{regime_counts.get(rid, 0) / len(regimes) * 100:.1f}%",
            "Mean Ret (bps)": f"{r.mean() * 1e4:.3f}",
            "Ann. Vol":       f"{s.get('ann_vol', 0) * 100:.2f}%",
            "Sharpe":         f"{s.get('sharpe', 0):.3f}",
            "Max DD":         f"{s.get('max_dd', 0) * 100:.2f}%",
            "Win Rate":       f"{s.get('win_rate', 0) * 100:.1f}%",
            "Skewness":       f"{s.get('skewness', 0):.3f}",
            "Kurtosis":       f"{s.get('kurt', 0):.3f}",
        })
    if regime_stats_rows:
        st.dataframe(
            pd.DataFrame(regime_stats_rows).set_index("Regime"),
            use_container_width=True,
        )
    else:
        st.warning("No regime predictions available — training window may be too large for the data range.")

    st.markdown("### Full Performance Comparison")
    comparison = pd.DataFrame({
        "Metric": [
            "Total Return", "Annualised Return", "Annualised Volatility",
            "Sharpe Ratio", "Max Drawdown", "Calmar Ratio",
            "Win Rate", "Skewness", "Excess Kurtosis",
        ],
        "Buy & Hold": [
            fmt(metrics_bh.get("total_ret")),
            fmt(metrics_bh.get("ann_ret")),
            fmt(metrics_bh.get("ann_vol")),
            fmt(metrics_bh.get("sharpe"), False),
            fmt(metrics_bh.get("max_dd")),
            fmt(metrics_bh.get("calmar"), False),
            fmt(metrics_bh.get("win_rate")),
            f"{metrics_bh.get('skewness', 0):.3f}",
            f"{metrics_bh.get('kurt', 0):.3f}",
        ],
        "HMM Strategy": [
            fmt(metrics_str.get("total_ret")),
            fmt(metrics_str.get("ann_ret")),
            fmt(metrics_str.get("ann_vol")),
            fmt(metrics_str.get("sharpe"), False),
            fmt(metrics_str.get("max_dd")),
            fmt(metrics_str.get("calmar"), False),
            fmt(metrics_str.get("win_rate")),
            f"{metrics_str.get('skewness', 0):.3f}",
            f"{metrics_str.get('kurt', 0):.3f}",
        ],
    }).set_index("Metric")
    st.dataframe(comparison, use_container_width=True)

    if len(regimes) == 0:
        st.warning("No regime data to display.")
        st.stop()

    st.markdown("### Regime Transition Matrix")
    reg_arr   = regimes.values
    trans_mat = np.zeros((n_states, n_states))
    for i in range(len(reg_arr) - 1):
        trans_mat[int(reg_arr[i]), int(reg_arr[i + 1])] += 1
    row_sums   = trans_mat.sum(axis=1, keepdims=True)
    trans_prob = np.where(row_sums > 0, trans_mat / row_sums, 0)

    fig_trans = go.Figure(go.Heatmap(
        z=trans_prob,
        x=[REGIME_NAMES.get(i, str(i)) for i in range(n_states)],
        y=[REGIME_NAMES.get(i, str(i)) for i in range(n_states)],
        colorscale=[[0, DARK_BG], [1.0, ACCENT1]],
        text=np.round(trans_prob, 3),
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorbar=dict(title="P(transition)", tickfont=dict(color=TEXT)),
    ))
    fig_trans.update_layout(
        **dark_layout(
        height=320,
        title=dict(text="Empirical Regime Transition Probabilities",
                   font=dict(color=ACCENT1, size=14)),
        xaxis_title="To",
        yaxis_title="From",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    )
    st.plotly_chart(fig_trans, use_container_width=True)

    st.markdown("### Forward Return Distribution by Predicted Regime")
    fwd_ret = strat_df["ret"].shift(-1)
    fwd_df  = pd.DataFrame({
        "regime":      regimes.reindex(strat_df.index),
        "fwd_ret_bps": fwd_ret * 1e4,
    }).dropna()

    fig_scat = go.Figure()
    for rid in sorted(fwd_df["regime"].unique()):
        sub = fwd_df[fwd_df["regime"] == rid]
        fig_scat.add_trace(go.Violin(
            y=sub["fwd_ret_bps"].clip(-20, 20),
            name=REGIME_NAMES.get(int(rid), str(rid)),
            box_visible=True,
            meanline_visible=True,
            fillcolor=REGIME_COLORS.get(int(rid), "#888"),
            opacity=0.7,
            line_color="#222",
        ))
    fig_scat.update_layout(
        **dark_layout(
        height=360,
        yaxis_title="Next-bar Return (bps, clipped +/-20)",
        title=dict(text="Forward Return Distribution by Predicted Regime",
                   font=dict(color=ACCENT1, size=14)),
        showlegend=False,
    )
    )
    st.plotly_chart(fig_scat, use_container_width=True)

    st.markdown("### Feature Variance by Regime")
    feat_aligned = feat.reindex(regimes.index).dropna()
    var_rows = {}
    for rid in sorted(regime_counts.index):
        mask = regimes.reindex(feat_aligned.index) == rid
        sub  = feat_aligned[mask]
        var_rows[REGIME_NAMES.get(int(rid), str(rid))] = sub.var()

    var_df  = pd.DataFrame(var_rows)
    fig_var = go.Figure()
    for col_name in var_df.columns:
        fig_var.add_trace(go.Bar(
            name=col_name,
            x=var_df.index,
            y=var_df[col_name],
            marker_color=REGIME_COLORS.get(
                [k for k, v in REGIME_NAMES.items() if v == col_name][0], "#888"
            ),
        ))
    fig_var.update_layout(
        **dark_layout(
        height=360,
        barmode="group",
        xaxis_tickangle=-30,
        yaxis_title="Feature Variance",
        title=dict(text="Feature Variance per Regime", font=dict(color=ACCENT1, size=14)),
    )
    )
    st.plotly_chart(fig_var, use_container_width=True)

    with st.expander("Raw Regime Table (last 200 bars)"):
        preview = pd.DataFrame({
            "Close":    raw["Close"],
            "Regime":   regimes.map(lambda x: REGIME_NAMES.get(int(x), str(int(x)))),
            "Vol-10 %": (np.log(raw["Close"] / raw["Close"].shift(1))
                         .rolling(10).std() * 100).round(4),
        }).reindex(regimes.index).tail(200)
        st.dataframe(preview[::-1], use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    f"<small style='color:#444'>QuantBeta · Walk-Forward HMM · "
    f"Zero future leakage · Data via yfinance · "
    f"GaussianHMM ({n_states} states) · "
    f"Retrain every {retrain_every} bars · "
    f"Train window {train_window} bars</small>",
    unsafe_allow_html=True,
)
