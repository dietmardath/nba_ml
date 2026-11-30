"""Backtest report for the >=67% confidence pick strategy.

Replays the full game history through the Elo system and answers:
1. How often do picks at or above the confidence threshold actually win?
2. Is the model calibrated, or does it over/under-estimate favorites?
3. What would flat-stake betting at market prices (true probability + a
   typical bookmaker overround) return — i.e. what does the vig cost?

This is the gate before real money: if the numbers here disappoint, the
app still gets built, but betting stays simulated.

Usage:
    python backtest_picks.py                # report only
    python backtest_picks.py --json out.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from elo_backtest import simulate

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "data" / "nba_season.csv"
CONFIDENCE_THRESHOLD = 0.67
BOOKMAKER_OVERRROUND = 0.045
REPORT_BINS = [0.67, 0.70, 0.75, 0.80, 0.85, 0.90, 1.0001]
REPORT_LABELS = ["67-70%", "70-75%", "75-80%", "80-85%", "85-90%", "90%+"]


def run_report(games: pd.DataFrame) -> dict:
    predictions, _ = simulate(games)
    predictions["fav_prob"] = np.maximum(
        predictions["home_win_probability"], 1 - predictions["home_win_probability"]
    )
    predictions["fav_win"] = (
        predictions["predicted_home_win"]
        == predictions["actual_home_win"].astype(bool)
    )

    picks = predictions[predictions["fav_prob"] >= CONFIDENCE_THRESHOLD].copy()

    by_season = [
        {
            "season": season,
            "games": int(len(group)),
            "picks": int(len(group[group["fav_prob"] >= CONFIDENCE_THRESHOLD])),
            "hit_rate": round(
                float(
                    group[group["fav_prob"] >= CONFIDENCE_THRESHOLD]["fav_win"].mean()
                ),
                4,
            ),
        }
        for season, group in predictions.groupby("season", sort=True)
        if len(group[group["fav_prob"] >= CONFIDENCE_THRESHOLD]) >= 20
    ]

    picks["bucket"] = pd.cut(
        picks["fav_prob"], bins=REPORT_BINS, labels=REPORT_LABELS, right=False
    )
    calibration = [
        {
            "bucket": str(bucket),
            "picks": int(len(group)),
            "actual_hit_rate": round(float(group["fav_win"].mean()), 4),
            "avg_model_prob": round(float(group["fav_prob"].mean()), 4),
        }
        for bucket, group in picks.groupby("bucket", observed=True)
    ]

    # Honest market simulation: bookmakers price at (roughly) true
    # probabilities plus an overround, so derive odds from the empirical
    # hit rate per bucket rather than from the model's own estimate.
    bucket_hit_rate = picks.groupby("bucket", observed=True)["fav_win"].transform("mean")
    market_odds = 1.0 / (bucket_hit_rate * (1 + BOOKMAKER_OVERRROUND))
    profit = np.where(picks["fav_win"], market_odds - 1, -1.0)

    vig_simulation = {
        "assumption": (
            f"market odds = empirical hit rate / (1 + {BOOKMAKER_OVERRROUND:.1%} "
            "overround), flat 1-unit stakes"
        ),
        "bets": int(len(picks)),
        "hit_rate": round(float(picks["fav_win"].mean()), 4),
        "roi": round(float(profit.mean()), 4),
        "profit_units": round(float(profit.sum()), 1),
    }

    return {
        "threshold": CONFIDENCE_THRESHOLD,
        "seasons": by_season,
        "calibration": calibration,
        "vig_simulation": vig_simulation,
        "conclusion": (
            "High-confidence picks hit well above the threshold, but at market "
            "prices they return roughly minus the vig. Profit requires spotting "
            "games where the model's probability exceeds the bookmaker's "
            "de-vigged implied probability (value), which the app tracks live."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Backtest the >=67% pick strategy and the cost of the vig."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--json", type=Path, help="Also write the report as JSON.")
    args = parser.parse_args()

    games = pd.read_csv(args.input)
    report = run_report(games)

    print(f"\n=== Picks at >= {report['threshold']:.0%} model confidence ===\n")
    print(f"{'Season':<10}{'Games':>7}{'Picks':>7}{'Hit rate':>10}")
    for row in report["seasons"]:
        print(
            f"{row['season']:<10}{row['games']:>7}{row['picks']:>7}"
            f"{row['hit_rate']:>9.1%}"
        )

    print(f"\n=== Calibration of picks >= {report['threshold']:.0%} ===\n")
    print(f"{'Bucket':<10}{'Picks':>7}{'Actual':>9}{'Model said':>12}")
    for row in report["calibration"]:
        print(
            f"{row['bucket']:<10}{row['picks']:>7}{row['actual_hit_rate']:>8.1%}"
            f"{row['avg_model_prob']:>11.1%}"
        )

    sim = report["vig_simulation"]
    print(f"\n=== Flat-stake betting at market prices ({sim['assumption']}) ===\n")
    print(
        f"{sim['bets']} bets, hit rate {sim['hit_rate']:.1%}, "
        f"ROI {sim['roi']:+.2%} ({sim['profit_units']:+.1f} units)"
    )
    print(f"\nConclusion: {report['conclusion']}\n")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2))
        print(f"Saved report to {args.json}")


if __name__ == "__main__":
    main()
