# nba_ml

Personal NBA win-probability model and betting-value tracker, packaged as an
installable web app (PWA) for Android.

## The honest pitch

- The Elo model identifies **high-confidence favorites** well: picks where the
  model says ≥67% have historically hit at **72–75%** (see
  `backtest_picks.py`).
- But high confidence alone is **not** a betting edge: at market prices those
  picks return roughly **minus the bookmaker's vig (~4–5%)**. See the vig
  simulation in `backtest_picks.py`.
- The app therefore focuses on **value**: it compares the model probability
  against de-vigged bookmaker odds (best quote across books) and only flags a
  bet when the model's number is meaningfully higher. Every flagged bet is
  logged with a flat stake so the track record stays honest.

## How it works

1. **Data** (`fetch_nba_games.py`) — game results from the NBA stats API
   (free, no key). Incremental: reruns fetch only new games.
2. **Model** (`elo_backtest.py`) — Elo with per-team home advantage,
   margin-of-victory scaling, and 1/3 regression to the mean between seasons.
   Every prediction uses only pre-game information (no leakage).
3. **Export** (`update_ratings.py`) — replays history and writes
   `data/ratings.json`: team ratings, recent form, a recalibration table
   (the raw model is overconfident below ~80%; the app shows calibrated
   probabilities), and the ≥67% backtest summary.
4. **Gate** (`backtest_picks.py`) — reproducible report: hit rate of
   ≥67% picks per season, calibration by bucket, and the cost of the vig.
5. **App** (`web/`) — PWA: daily game list with probability bars and quotes,
   value-bet screen (max 3 picks/day, flat stake), track record with ROI.

A GitHub Action (`.github/workflows/update.yml`) refreshes data and ratings
every night.

## Setup

```bash
pip install -r requirements.txt   # Python 3.10+
python fetch_nba_games.py --full  # first run: full history
python update_ratings.py
```

## Usage

```bash
python backtest_picks.py --json data/picks_report.json   # the money gate
python predict_games.py --date 2026-12-02                # terminal preview
```

The app needs one external key: The Odds API (free tier) for bookmaker
quotes. Set it as `ODDS_API_KEY` where the app is deployed — never in the
frontend code.

## Disclaimer

Personal research tool. Nothing here is betting advice; past hit rates do not
guarantee future results; only bet what you can afford to lose.
