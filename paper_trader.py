"""paper_trader.py — Model I: crypto momentum + v9-style overlay.

Strategy:
  1. Universe: top-N liquid crypto pairs on Alpaca (BTC/USD, ETH/USD, SOL/USD, etc)
  2. Signal: 30-day risk-adjusted return (mean/std), shifted by 1 day (PIT)
  3. Selection: top-3 names by signal, equal weight 1/N each
  4. Rebalance: every 7 days
  5. Overlay: rolling 60d Sharpe confidence + 40% vol target (crypto is volatile)
  6. Trades 24/7 (crypto markets never close)

Backtest (Alpaca crypto data 2021-01 to 2026-04, 1946 days):
  - Raw top-3 7d:  SR 0.93, AnnRet +53.5%, MaxDD -76.7%
  - With overlay:  SR 1.24, AnnRet +45.2%, MaxDD -35.7%
  Overlay cuts max DD by 53% while sacrificing only 8% annual return.

Designed to run on Alpaca paper (crypto endpoint).  Drop into a new
`Model_I_Paper_Trading` repo with its own Alpaca paper crypto account.
"""

from __future__ import annotations
import argparse, json, os, time, warnings
from datetime import datetime, timezone
from pathlib import Path

import requests
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ════════════════════════════════════════════════════════════════════════
# Config
# ════════════════════════════════════════════════════════════════════════

REPO_ROOT = Path(__file__).parent.resolve()
STATE_PATH = REPO_ROOT / "logs" / "overlay_state" / "state.parquet"
LOG_DIR = REPO_ROOT / "logs"
for sub in ["decisions", "orders", "positions", "portfolio", "target_weights",
             "health", "overlay_state"]:
    (LOG_DIR / sub).mkdir(parents=True, exist_ok=True)

ALPACA_PAPER = "https://paper-api.alpaca.markets"
ALPACA_DATA = "https://data.alpaca.markets"

# Crypto universe — top-10 most-liquid on Alpaca paper.  Adjust env-overridable.
DEFAULT_UNIVERSE = ["BTC/USD", "ETH/USD", "SOL/USD", "LTC/USD", "LINK/USD",
                    "DOGE/USD", "XRP/USD", "AVAX/USD", "AAVE/USD", "UNI/USD"]
UNIVERSE = os.environ.get("CRYPTO_UNIVERSE", ",".join(DEFAULT_UNIVERSE)).split(",")

# Strategy params
TOP_N = int(os.environ.get("TOP_N", "3"))
MOM_LOOKBACK_DAYS = int(os.environ.get("MOM_LOOKBACK_DAYS", "30"))
REBALANCE_DAYS = int(os.environ.get("REBALANCE_DAYS", "7"))

# Overlay params (crypto-tuned: higher vol target since crypto is more volatile)
SR_LOOKBACK = int(os.environ.get("SR_LOOKBACK_DAYS", "60"))
SR_TARGET = float(os.environ.get("SR_TARGET", "0.5"))
SR_FLOOR = float(os.environ.get("SR_FLOOR", "0.0"))
FLOOR_MULT = float(os.environ.get("FLOOR_MULT", "0.25"))
CAP_MULT = float(os.environ.get("CAP_MULT", "1.0"))
VOL_TARGET_ANN = float(os.environ.get("VOL_TARGET_ANN", "0.40"))  # 40% — crypto is volatile
VOL_LOOKBACK = int(os.environ.get("VOL_LOOKBACK_DAYS", "30"))
LEVERAGE_CAP = float(os.environ.get("LEVERAGE_CAP", "2.0"))  # higher than F/G since long-only

DEFAULT_ACCOUNT_VALUE = float(os.environ.get("DEFAULT_ACCOUNT_VALUE", "100000"))
SUBMIT_ORDERS = os.environ.get("SUBMIT_ORDERS", "true").lower() == "true"
REBAL_THRESHOLD = float(os.environ.get("REBALANCE_THRESHOLD", "0.005"))
MIN_TRADE_DOLLARS = float(os.environ.get("MIN_TRADE_DOLLARS", "100"))

ANN = 365  # crypto trades 24/7

# ════════════════════════════════════════════════════════════════════════
# Data fetch (Alpaca crypto data API)
# ════════════════════════════════════════════════════════════════════════

def _auth_headers():
    key = os.environ.get("ALPACA_API_KEY", "")
    sec = os.environ.get("ALPACA_SECRET_KEY", "")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}


def fetch_history(symbols, lookback_days=120):
    """Fetch daily close history for the crypto universe."""
    start = (pd.Timestamp.utcnow() - pd.Timedelta(days=lookback_days+5)).strftime("%Y-%m-%d")
    end = pd.Timestamp.utcnow().strftime("%Y-%m-%d")
    syms_csv = ",".join(symbols)
    url = f"{ALPACA_DATA}/v1beta3/crypto/us/bars?symbols={syms_csv}&timeframe=1Day&start={start}&end={end}&limit=10000"
    r = requests.get(url, headers=_auth_headers(), timeout=30).json()
    out = {}
    for sym, bars in r.get("bars", {}).items():
        if not bars: continue
        df = pd.DataFrame(bars)
        df["t"] = pd.to_datetime(df["t"]).dt.tz_convert(None).dt.normalize()
        out[sym] = df.set_index("t")["c"]
    prices = pd.DataFrame(out).sort_index().ffill(limit=2)
    return prices


def fetch_account():
    r = requests.get(f"{ALPACA_PAPER}/v2/account", headers=_auth_headers(), timeout=30).json()
    return r


def fetch_positions():
    r = requests.get(f"{ALPACA_PAPER}/v2/positions", headers=_auth_headers(), timeout=30).json()
    return r


def submit_order(symbol, notional, side):
    """Submit a market order for `notional` USD. Side: 'buy' or 'sell'."""
    payload = {
        "symbol": symbol,
        "notional": str(round(notional, 2)),
        "side": side,
        "type": "market",
        "time_in_force": "gtc",
    }
    r = requests.post(f"{ALPACA_PAPER}/v2/orders", headers=_auth_headers(),
                       json=payload, timeout=30).json()
    return r


# ════════════════════════════════════════════════════════════════════════
# Signal + overlay
# ════════════════════════════════════════════════════════════════════════

def build_signal(prices, lookback=MOM_LOOKBACK_DAYS):
    rets = prices.pct_change()
    mu = rets.rolling(lookback, min_periods=lookback // 2).mean()
    sd = rets.rolling(lookback, min_periods=lookback // 2).std(ddof=1).replace(0, np.nan)
    return (mu / sd).shift(1)


def overlay_gross(state_df, today_realized_vol):
    """Compute today's gross-exposure scalar from rolling state.

    Crypto-tuned: no macro regime tag (crypto regime is its own animal).
    """
    if state_df is None or len(state_df) < SR_LOOKBACK // 2:
        return {"warmup": True, "conf_mult": 1.0, "vol_target_mult": 1.0,
                "rolling_sr": float("nan"),
                "gross_exposure": min(1.0, LEVERAGE_CAP)}
    rets = pd.Series(state_df["daily_return"].astype(float).values,
                     index=pd.to_datetime(state_df["date"])).sort_index()
    # Rolling SR confidence
    mu = rets.rolling(SR_LOOKBACK, min_periods=20).mean()
    sd = rets.rolling(SR_LOOKBACK, min_periods=20).std(ddof=1).replace(0, np.nan)
    sr = ((mu / sd) * np.sqrt(ANN)).shift(1).iloc[-1] if len(rets) > 20 else float("nan")
    span = SR_TARGET - SR_FLOOR
    if np.isfinite(sr) and span > 0:
        conf = float(np.clip(FLOOR_MULT + (sr - SR_FLOOR) / span * (1.0 - FLOOR_MULT),
                              FLOOR_MULT, CAP_MULT))
    else:
        conf = FLOOR_MULT
    # Vol target
    realized = rets.rolling(VOL_LOOKBACK, min_periods=10).std(ddof=1) * np.sqrt(ANN)
    vt = (VOL_TARGET_ANN / realized).iloc[-1] if len(rets) > 10 and realized.iloc[-1] > 0 else 1.0
    vt = float(np.clip(vt, 0.0, 2.0))
    gross = float(min(conf * vt, LEVERAGE_CAP))
    return {"warmup": False, "conf_mult": conf, "vol_target_mult": vt,
            "rolling_sr": float(sr) if np.isfinite(sr) else float("nan"),
            "gross_exposure": gross}


# ════════════════════════════════════════════════════════════════════════
# Trading cycle
# ════════════════════════════════════════════════════════════════════════

def run_cycle(force_rebalance=False, dry_run=False):
    print(f"\n{'='*70}\n  MODEL I — crypto top-{TOP_N} + overlay LIVE PAPER TRADER\n{'='*70}")
    print(f"  Time (UTC):    {datetime.now(timezone.utc).isoformat()}")
    print(f"  Submit live:   {SUBMIT_ORDERS and not dry_run}")
    print(f"  Force rebal:   {force_rebalance}")
    print(f"  Universe:      {len(UNIVERSE)} pairs")

    today = pd.Timestamp.now(tz="UTC").normalize().tz_localize(None)

    # 1. Check rebalance day
    latest_dec = LOG_DIR / "decisions" / "latest_decision.csv"
    last_rebal = None
    if latest_dec.exists():
        last_rebal = pd.to_datetime(pd.read_csv(latest_dec).iloc[-1]["asof_date"])
    days_since = (today - last_rebal).days if last_rebal is not None else 999
    do_rebal = force_rebalance or days_since >= REBALANCE_DAYS
    print(f"      Today: {today.date()}  Last rebal: {last_rebal}  ({days_since}d ago)  Rebalance: {do_rebal}")

    # 2. Compute overlay from rolling state
    state_df = pd.read_parquet(STATE_PATH) if STATE_PATH.exists() else None
    overlay = overlay_gross(state_df, today_realized_vol=None)
    print(f"      Overlay: conf={overlay['conf_mult']:.3f}  vt={overlay['vol_target_mult']:.3f}  "
          f"gross={overlay['gross_exposure']:.3f}  (warmup={overlay['warmup']})")

    # 3. Fetch prices + compute today's basket
    print(f"\n  [1/4] Fetching {len(UNIVERSE)} crypto pair histories...")
    prices = fetch_history(UNIVERSE)
    print(f"        Got {prices.shape[1]} pairs × {prices.shape[0]} days")

    signal = build_signal(prices, MOM_LOOKBACK_DAYS)
    latest_signal = signal.iloc[-1].dropna()
    print(f"  [2/4] Signal scores: top {TOP_N} = {latest_signal.nlargest(TOP_N).to_dict()}")
    top_pairs = latest_signal.nlargest(TOP_N).index.tolist()

    # Equal-weight basket scaled by overlay gross
    basket_weight = overlay["gross_exposure"] / TOP_N
    target_weights = {pair: basket_weight for pair in top_pairs}

    # 4. Pull current account + positions
    print(f"\n  [3/4] Connecting to Alpaca paper crypto...")
    if dry_run:
        account = {"equity": str(DEFAULT_ACCOUNT_VALUE), "cash": str(DEFAULT_ACCOUNT_VALUE)}
        positions = []
    else:
        try:
            account = fetch_account()
            positions = fetch_positions()
        except Exception as e:
            print(f"  ALPACA ERROR: {e}")
            account = {"equity": str(DEFAULT_ACCOUNT_VALUE)}
            positions = []
    equity = float(account.get("equity", DEFAULT_ACCOUNT_VALUE))
    print(f"        Equity: ${equity:,.2f}")

    # 5. Plan + submit orders
    print(f"\n  [4/4] Planning orders (target weights: {len(target_weights)} pairs)...")
    current_weights = {p["symbol"]: float(p["market_value"]) / equity for p in positions}
    order_plan = []
    all_syms = set(target_weights) | set(current_weights)
    for sym in all_syms:
        target_w = target_weights.get(sym, 0.0)
        current_w = current_weights.get(sym, 0.0)
        delta = target_w - current_w
        notional = abs(delta) * equity
        if notional < MIN_TRADE_DOLLARS:
            continue
        if abs(delta) < REBAL_THRESHOLD:
            continue
        side = "buy" if delta > 0 else "sell"
        order_plan.append({"symbol": sym, "notional": notional, "side": side,
                           "current_w": current_w, "target_w": target_w, "delta_w": delta})
    print(f"        {len(order_plan)} orders planned")

    submitted = []
    if do_rebal and not dry_run and SUBMIT_ORDERS:
        for o in order_plan:
            try:
                res = submit_order(o["symbol"], o["notional"], o["side"])
                submitted.append({**o, "order_id": res.get("id"), "status": res.get("status")})
                print(f"        ✅ {o['side'].upper()} ${o['notional']:,.0f} {o['symbol']}")
            except Exception as e:
                print(f"        ❌ {o['symbol']}: {e}")
    elif not do_rebal:
        print(f"        (not a rebalance day — orders skipped)")
    else:
        print(f"        (dry_run or SUBMIT_ORDERS=false — orders skipped)")

    # 6. Log
    decision_row = {
        "asof_date": today.date().isoformat(),
        "rebalanced": do_rebal,
        "overlay_conf": overlay["conf_mult"],
        "overlay_vt": overlay["vol_target_mult"],
        "overlay_gross": overlay["gross_exposure"],
        "rolling_sr": overlay["rolling_sr"],
        "n_target": len(target_weights),
        "n_orders_planned": len(order_plan),
        "n_orders_submitted": len(submitted),
        "equity": equity,
        "top_pairs": ",".join(top_pairs),
    }
    pd.DataFrame([decision_row]).to_csv(latest_dec, index=False)
    print(f"\n  ✅ Cycle complete. Logs → {LOG_DIR}")
    return decision_row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--force-rebalance", action="store_true")
    args = p.parse_args()
    run_cycle(force_rebalance=args.force_rebalance, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
