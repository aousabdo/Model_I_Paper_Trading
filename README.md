# Model I — Crypto momentum + overlay

Long-only crypto basket on Alpaca paper. Top-N pairs by 30-day risk-adjusted
return, weekly rebalance, v9-style overlay tuned for crypto vol.

## Strategy

1. **Universe**: top-10 liquid Alpaca crypto pairs (BTC, ETH, SOL, LTC, LINK,
   DOGE, XRP, AVAX, AAVE, UNI / all vs USD).
2. **Signal**: 30-day mean / std of daily returns, shifted by 1 day (PIT).
3. **Selection**: top-3 by signal, equal weight 1/N.
4. **Rebalance**: every 7 days.
5. **Overlay**: rolling 60-day Sharpe confidence × 40% vol target. Hard cap at 2.0×.
6. **No macro regime** (crypto regime is its own animal — drift correlates poorly
   with the equity macro regime tag).

## Backtest (Alpaca crypto data 2021-01 → 2026-04, 1,946 days)

| Variant | Sharpe | Ann Ret | Max DD |
|---|---:|---:|---:|
| Raw top-3 7d (no overlay) | 0.93 | +53.5% | -76.7% |
| **Top-3 7d + overlay** | **1.24** | **+45.2%** | **-35.7%** |
| Top-5 7d + overlay | 1.24 | +46.4% | -45.4% |

Overlay reduces max DD by 53% while sacrificing only 8% annual return. Sharpe
jumps from 0.93 → 1.24.

## Deploy steps

1. **Spin up Alpaca paper crypto account** (separate from F/G/H).
2. **Create GitHub repo** `Model_I_Paper_Trading` under FinTechEntrepreneurldz
   or aousabdo personal — doesn't matter.
3. **Drop scaffold contents** into repo, push initial commit.
4. **Add secrets**: `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`.
5. **Smoke test**: Actions → Run workflow → `dry_run=true`.
6. **Bootstrap**: Run with `dry_run=false force_rebalance=true`. Orders execute
   immediately (crypto markets 24/7).

## Tuning knobs

| Variable | Default | Meaning |
|---|---|---|
| `TOP_N` | 3 | Number of top-signal pairs to hold |
| `MOM_LOOKBACK_DAYS` | 30 | Signal computation window |
| `REBALANCE_DAYS` | 7 | Rebalance cadence (≥7 keeps turnover sane) |
| `SR_LOOKBACK_DAYS` | 60 | Rolling Sharpe window for confidence |
| `VOL_TARGET_ANN` | 0.40 | Annualized vol target (40% — crypto is volatile) |
| `LEVERAGE_CAP` | 2.0 | Max gross exposure (higher than F/G because long-only) |
| `CRYPTO_UNIVERSE` | (default 10) | Comma-separated symbols, e.g. `BTC/USD,ETH/USD,SOL/USD` |

## Schedule

- Cron: daily at 14:40 UTC (10:40 AM ET).
- Engine checks `latest_decision.csv` — only rebalances if ≥ `REBALANCE_DAYS`
  have passed since last. Otherwise logs snapshot + appends realized P&L.

## What this is NOT

- Not Lucas's Sharpe-3 crypto strategy. He's working on something with intraday
  signals + a more sophisticated regime detector. This is a clean Sharpe-1.24
  daily strategy meant to be a complementary product, not a replacement.
- Not yet seeded with state.parquet. First few weeks day-1 conf_mult will be
  at the floor (0.25) until 60 days of P&L accumulate. Alternatively, seed
  from the backtest equity curve to warm-start the overlay.
