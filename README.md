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
5. **App** (`web/`) — installable PWA: daily game list with calibrated
   probability bars and best-of bookmaker quotes, a value-bet screen
   (max 3 picks/day, flat stake), and a track record with ROI that
   auto-settles against final scores.
6. **Proxy** (`web/api/odds.js`) — serverless function that forwards The Odds
   API so the key never reaches the browser.

A GitHub Action (`.github/workflows/update.yml`) refreshes data and ratings
every night; the app reads `data/ratings.json` straight from this repo.

## Model setup (Python)

```bash
pip install -r model/requirements.txt   # Python 3.10+
python fetch_nba_games.py --full  # first run: full history
python update_ratings.py
python backtest_picks.py --json data/picks_report.json   # the money gate
python predict_games.py --date 2026-12-02                # terminal preview
```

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

The deployable app lives entirely in `web/` — including its API function at
`web/api/odds.js`. The Python model files stay outside Vercel's view.

1. Push this repo to GitHub (done).
2. Sign in at [vercel.com](https://vercel.com) with your GitHub account →
   **Add New Project** → import `dietmardath/nba_ml`.
3. In the project configuration, set **Root Directory** to `web`. Vercel then
   serves the folder as a static site and turns `web/api/odds.js` into the
   `/api/odds` function automatically. No build command, no framework, no
   output-directory overrides — defaults only.
4. **Settings → Environment Variables** → add `ODDS_API_KEY` with your
   The Odds API key.
5. **Deploy.** Every push to `main` goes live automatically.
6. On your Android phone: open the deployed URL in Chrome → menu →
   **Add to Home screen**. The app installs and works full-screen.

> If you already created the project without a root directory: **Settings →
> General → Root Directory** → set it to `web` → Save, then trigger a **new**
> deployment (a fresh build of the latest commit — not "Redeploy" on an old
> one).

> Note: the Python files (`*.py`, `model/requirements.txt`) deliberately stay
> outside `web/`. They only run locally and in the nightly GitHub Action, and
> keeping them out of the Vercel root directory stops it from trying to build
> them.

## Disclaimer

Personal research tool. Nothing here is betting advice; past hit rates do not
guarantee future results; only bet what you can afford to lose.
