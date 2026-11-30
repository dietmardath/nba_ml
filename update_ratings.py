from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from elo_backtest import simulate, season_label, season_start

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "nba_season.csv"
DEFAULT_OUTPUT = ROOT / "data" / "ratings.json"
CONFIDENCE_THRESHOLD = 0.67
CALIBRATION_BINS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 1.0001]


def build_ratings_export(games: pd.DataFrame) -> dict:
    predictions, state = simulate(games)

    predictions["fav_prob"] = np.maximum(
        predictions["home_win_probability"], 1 - predictions["home_win_probability"]
    )
    predictions["fav_win"] = (
        predictions["predicted_home_win"]
        == predictions["actual_home_win"].astype(bool)
    )

    today = pd.Timestamp(date.today())
    season = season_label(season_start(today))

    recent_form = {}
    for team, history in state.recent_form.items():
        if not history:
            continue
        wins = [win for win, _ in history]
        margins = [margin for _, margin in history]
        recent_form[team] = {
            "games": len(history),
            "win_rate": round(sum(wins) / len(wins), 3),
            "avg_margin": round(sum(margins) / len(margins), 1),
        }

    ratings = {
        team: {
            "elo": round(rating, 1),
            "home_advantage": round(state.advantages.advantage(team), 1),
            "recent": recent_form.get(team),
        }
        for team, rating in sorted(
            state.ratings.items(), key=lambda item: item[1], reverse=True
        )
    }

    # Empirical recalibration: bucket raw probabilities, record actual hit rates.
    calibration = []
    buckets = pd.cut(predictions["fav_prob"], bins=CALIBRATION_BINS)
    for bucket, group in predictions.groupby(buckets, observed=True):
        if len(group) < 20:
            continue
        calibration.append(
            {
                "range": [round(float(bucket.left), 3), round(float(bucket.right), 3)],
                "games": int(len(group)),
                "actual_win_rate": round(float(group["fav_win"].mean()), 4),
                "avg_model_prob": round(float(group["fav_prob"].mean()), 4),
            }
        )

    # Backtest summary for the app's confidence threshold, per season.
    picks = predictions[predictions["fav_prob"] >= CONFIDENCE_THRESHOLD]
    picks_by_season = []
    for season_name, group in predictions.groupby("season", sort=True):
        season_picks = group[group["fav_prob"] >= CONFIDENCE_THRESHOLD]
        if len(season_picks) < 20:
            continue
        picks_by_season.append(
            {
                "season": season_name,
                "games": int(len(group)),
                "picks": int(len(season_picks)),
                "hit_rate": round(float(season_picks["fav_win"].mean()), 4),
            }
        )

    return {
        "generated_at": pd.Timestamp.utcnow().isoformat(),
        "season": season,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "initial_rating": 1500.0,
        "teams": ratings,
        "calibration": calibration,
        "backtest_picks": {
            "threshold": CONFIDENCE_THRESHOLD,
            "total_picks": int(len(picks)),
            "overall_hit_rate": round(float(picks["fav_win"].mean()), 4)
            if len(picks)
            else None,
            "by_season": picks_by_season,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rebuild Elo ratings and export data/ratings.json for the app."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    games = pd.read_csv(args.input)
    export = build_ratings_export(games)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(export, indent=2))
    print(f"Wrote {args.output}")
    print(f"  Season: {export['season']}, teams: {len(export['teams'])}")
    print(f"  Picks >= {export['confidence_threshold']:.0%}: "
          f"{export['backtest_picks']['total_picks']} "
          f"(hit rate {export['backtest_picks']['overall_hit_rate']:.1%})")


if __name__ == "__main__":
    main()
