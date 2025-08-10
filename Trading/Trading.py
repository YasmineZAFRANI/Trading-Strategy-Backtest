# rsi_sma_backtest.py
import math
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from dataclasses import dataclass
from typing import Tuple, Optional

# ---------- Config ----------
@dataclass
class Config:
    ticker: str = "AAPL"
    start: str = "2015-01-01"
    end: Optional[str] = None      # None = up to latest
    sma_fast: int = 20
    sma_slow: int = 50
    rsi_len: int = 14
    rsi_buy: float = 30.0
    rsi_sell: float = 70.0
    initial_cash: float = 10_000.0
    risk_free_rate: float = 0.0    # annual (decimal). e.g., 0.04 for 4%
    fee_bps: float = 5.0           # round-trip cost in bps (5 = 0.05%)
    allow_short: bool = False
    position_size: float = 1.0     # fraction of equity when entering (1.0 = all-in)
    seed: int = 42

# ---------- Indicators ----------
def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = series.diff()
    up = delta.clip(lower=0.0)
    down = -delta.clip(upper=0.0)
    roll_up = up.ewm(alpha=1/length, adjust=False).mean()
    roll_down = down.ewm(alpha=1/length, adjust=False).mean()
    rs = roll_up / (roll_down.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)

def compute_indicators(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    df = df.copy()
    df["SMA_fast"] = df["Close"].rolling(cfg.sma_fast).mean()
    df["SMA_slow"] = df["Close"].rolling(cfg.sma_slow).mean()
    df["RSI"] = rsi(df["Close"], cfg.rsi_len)
    return df

# ---------- Signals (no look-ahead) ----------
def generate_signals(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """
    Long entry when RSI < rsi_buy and SMA_fast > SMA_slow.
    Exit when RSI > rsi_sell.
    Executions happen at NEXT session's Open.
    """
    df = df.copy()
    long_entry = (df["RSI"] < cfg.rsi_buy) & (df["SMA_fast"] > df["SMA_slow"])
    long_exit = (df["RSI"] > cfg.rsi_sell)

    position = 0
    entries, exits = [], []
    for i in range(len(df)):
        if position == 0:
            if long_entry.iloc[i]:
                entries.append(True); exits.append(False); position = 1
            else:
                entries.append(False); exits.append(False)
        else:
            if long_exit.iloc[i]:
                entries.append(False); exits.append(True); position = 0
            else:
                entries.append(False); exits.append(False)

    df["ENTRY_SIGNAL"] = pd.Series(entries, index=df.index)
    df["EXIT_SIGNAL"] = pd.Series(exits, index=df.index)
    return df

# ---------- Backtest ----------
def backtest(df: pd.DataFrame, cfg: Config) -> Tuple[pd.DataFrame, dict]:
    """
    Backtest with next-open fills and proportional fees (half each leg).
    """
    df = df.copy()

    # Clean potential leftovers to avoid duplicate columns later
    for col in ("Shares", "Equity", "Fill", "ExecPrice_ENTRY", "ExecPrice_EXIT"):
        if col in df.columns:
            df = df.drop(columns=col)

    # Execution prices: next day Open
    df["ExecPrice_ENTRY"] = df["Open"].shift(-1)
    df["ExecPrice_EXIT"] = df["Open"].shift(-1)

    cash = cfg.initial_cash
    shares = 0.0
    equity_curve, positions, fills_side = [], [], []

    fee_frac_round_trip = cfg.fee_bps / 10_000.0
    fee_frac_half = fee_frac_round_trip / 2.0

    for i in range(len(df)):
        price_close = df["Close"].iloc[i]
        equity = cash + shares * price_close
        filled = ""

        # Exit
        if shares > 0 and df["EXIT_SIGNAL"].iloc[i]:
            px = df["ExecPrice_EXIT"].iloc[i]
            if pd.notna(px):
                proceeds = shares * px
                fee = proceeds * fee_frac_half
                cash += proceeds - fee
                shares = 0.0
                filled = "S"
                equity = cash  # after selling we're flat

        # Entry
        if shares == 0 and df["ENTRY_SIGNAL"].iloc[i]:
            px = df["ExecPrice_ENTRY"].iloc[i]
            if pd.notna(px):
                alloc = cash * cfg.position_size
                if alloc > 0:
                    fee = alloc * fee_frac_half
                    net_alloc = max(alloc - fee, 0.0)
                    shares = math.floor(net_alloc / px)  # integer shares
                    spent = shares * px
                    cash = cash - spent - fee
                    filled = "B"
                    equity = cash + shares * price_close

        positions.append(shares)
        equity_curve.append(equity)
        fills_side.append(filled)

    df["Shares"] = positions
    df["Equity"] = equity_curve
    df["Fill"] = fills_side

    metrics = performance_metrics(df, cfg)
    return df, metrics

# ---------- Performance ----------
def performance_metrics(df: pd.DataFrame, cfg: Config) -> dict:
    # Ensure "Equity" is a single numeric Series
    eq = df.loc[:, "Equity"]
    if isinstance(eq, pd.DataFrame):
        eq = eq.iloc[:, 0]
    eq = pd.to_numeric(eq, errors="coerce").dropna()

    if len(eq) < 2:
        trades = int((df["Fill"] == "B").sum()) if "Fill" in df else 0
        return {"CAGR": np.nan, "MaxDrawdown": np.nan, "Sharpe": np.nan, "Trades": trades}

    daily_ret = eq.pct_change().fillna(0.0)
    ann = 252

    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1 / max(years, 1e-9)) - 1

    roll_max = eq.cummax()
    drawdown = eq / roll_max - 1.0
    max_dd = float(drawdown.min())

    rf_daily = (1 + cfg.risk_free_rate) ** (1/ann) - 1
    excess = daily_ret - rf_daily
    sharpe = float(np.sqrt(ann) * (excess.mean() / (excess.std(ddof=1) + 1e-12)))

    trades = int((df["Fill"] == "B").sum()) if "Fill" in df else 0
    return {"CAGR": float(cagr), "MaxDrawdown": max_dd, "Sharpe": sharpe, "Trades": trades}

# ---------- Plotting ----------
def plot_results(df: pd.DataFrame, cfg: Config):
    plt.figure(figsize=(12, 6))
    plt.title(f"{cfg.ticker} Price with SMA and Signals")
    plt.plot(df.index, df["Close"], label="Close")
    plt.plot(df.index, df["SMA_fast"], label=f"SMA{cfg.sma_fast}", linewidth=1)
    plt.plot(df.index, df["SMA_slow"], label=f"SMA{cfg.sma_slow}", linewidth=1)
    buys = df[df["Fill"] == "B"]
    sells = df[df["Fill"] == "S"]
    plt.scatter(buys.index, buys["Close"], marker="^", s=60, label="Buy", zorder=3)
    plt.scatter(sells.index, sells["Close"], marker="v", s=60, label="Sell", zorder=3)
    plt.legend()
    plt.xlabel("Date"); plt.ylabel("Price")
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 4))
    plt.title("Equity Curve")
    plt.plot(df.index, df["Equity"], label="Equity")
    plt.xlabel("Date"); plt.ylabel("Equity (USD)")
    plt.tight_layout()
    plt.show()

# ---------- Run ----------
def run(cfg: Config):
    np.random.seed(cfg.seed)
    data = yf.download(cfg.ticker, start=cfg.start, end=cfg.end,
                       auto_adjust=False, progress=False)
    if data.empty:
        raise ValueError("No data downloaded. Check ticker or dates.")

    data = data.dropna().copy()
    data = compute_indicators(data, cfg)
    data = generate_signals(data, cfg)
    bt, metrics = backtest(data, cfg)

    print(f"\n=== {cfg.ticker} | {cfg.start} -> {cfg.end or 'latest'} ===")
    print(f"Trades: {metrics['Trades']}")
    print(f"Sharpe: {metrics['Sharpe']:.2f}")
    print(f"Max Drawdown: {metrics['MaxDrawdown']:.2%}")
    print(f"CAGR: {metrics['CAGR']:.2%}")

    plot_results(bt, cfg)
    return bt, metrics

if __name__ == "__main__":
    cfg = Config(
        ticker="AAPL",
        start="2015-01-01",
        end=None,
        sma_fast=20,
        sma_slow=50,
        rsi_len=14,
        rsi_buy=30,
        rsi_sell=70,
        initial_cash=10_000.0,
        risk_free_rate=0.0,
        fee_bps=10.0,        # tweak to your market assumptions
        position_size=1.0,
    )
    run(cfg)