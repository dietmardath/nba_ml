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

1. **Data** (`fetch_nba_games.py`) — game results from the public ESPN
   scoreboard API (no key; works from CI, unlike stats.nba.com). Incremental:
   reruns fetch only new days.
2. **Model** (`elo_backtest.py`) — Elo with per-team home advantage,
   margin-of-victory scaling, and 1/3 regression to the mean between seasons.
   Every prediction uses only pre-game information (no leakage).
3. **Export** (`update_ratings.py`) — replays history and writes
   `data/ratings.json`: team ratings, recent form, a recalibration table
   (the raw model is overconfident below ~80%; the app shows calibrated
   probabilities), and the ≥67% backtest summary.
4. **Gate** (`backtest_picks.py`) — reproducible report: hit rate of
   ≥67% picks per season, calibration by bucket, and the cost of the vig.
5. **App** (`web/`) — installable PWA: daily game list with calibrated
   probability bars and best-of bookmaker quotes, a value-bet screen
   (max 3 picks/day, flat stake), and a track record with ROI that
   auto-settles against final scores.
6. **Proxy** (`api/odds.js`) — serverless function that forwards The Odds API
   so the key never reaches the browser.

A GitHub Action (`.github/workflows/update.yml`) refreshes data and ratings
every night; the app reads `data/ratings.json` straight from this repo.

## Model setup (Python)

```bash
pip install pandas numpy joblib requests   # Python 3.10+ (no requirements.txt on purpose)
python fetch_nba_games.py --full  # first run: full history (~30 min)
python update_ratings.py
python backtest_picks.py --json data/picks_report.json   # the money gate
```

`predict_games.py` (terminal preview of today's games) additionally needs
`pip install nba_api` and works only from networks that stats.nba.com doesn't
block (e.g. your home connection).

## App: run locally

```bash
ODDS_API_KEY=<your key> node test-server.mjs
# open http://localhost:4317
```

`test-server.mjs` serves `web/` and proxies `/api/odds`. For the schedule it
serves cached snapshots from `test-data/` when present and fetches+caches
them from ESPN otherwise, so local development works offline too
(`test-data/` is git-ignored).

## App: deploy to Vercel (free)

1. Sign in at [vercel.com](https://vercel.com) with your GitHub account →
   **Add New Project** → import `dietmardath/nba_ml`.
2. **Do not change any build settings** — no root directory, no framework,
   no build command overrides. `vercel.json` pins static output (`web/`)
   and disables framework auto-detection so Vercel ignores the Python model
   files. `api/odds.js` becomes the `/api/odds` function automatically.
3. **Settings → Environment Variables** → add `ODDS_API_KEY` with your
   The Odds API key.
4. **Deploy.** Every push to `main` goes live automatically.
5. On your Android phone: open the deployed URL in Chrome → menu →
   **Add to Home screen**. The app installs and works full-screen.

> One project per repo. If you accidentally create a second Vercel project
> linked to the same GitHub repo, delete it — duplicate projects double-build
> every push and it's easy to check the wrong one's logs.

## Disclaimer

Personal research tool. Nothing here is betting advice; past hit rates do not
guarantee future results; only bet what you can afford to lose.
