from __future__ import annotations

import argparse
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import scoreboardv3

from elo_backtest import INITIAL_RATING, home_win_probability, simulate
from fetch_nba_games import OUTPUT_PATH, update_dataset

ROOT = Path(__file__).resolve().parent
CONFIDENCE_THRESHOLD = 0.67


def default_game_date() -> date:
    try:
        from zoneinfo import ZoneInfo

        nba_today = datetime.now(ZoneInfo("America/New_York")).date()
    except Exception:
        nba_today = date.today()
    return nba_today + timedelta(days=1)


def fetch_schedule(game_date: date) -> pd.DataFrame:
    for attempt in range(3):
        try:
            board = scoreboardv3.ScoreboardV3(
                game_date=game_date.strftime("%m/%d/%Y"), timeout=60
            )
            frames = board.get_data_frames()
            header, teams = frames[1], frames[2]
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    else:
        raise RuntimeError("NBA schedule could not be fetched")

    games = []
    for game in header.itertuples(index=False):
        try:
            away_tricode, home_tricode = (
                game.gameCode.split("/")[1][:3],
                game.gameCode.split("/")[1][3:],
            )
            game_teams = teams[teams["gameId"] == game.gameId]

            def full_name(tricode: str) -> str:
                row = game_teams[game_teams["teamTricode"] == tricode].iloc[0]
                return f"{row['teamCity']} {row['teamName']}"

            home, away = full_name(home_tricode), full_name(away_tricode)
        except (IndexError, KeyError):
            continue
        games.append(
            {"home_team": home, "away_team": away, "status": game.gameStatusText}
        )
    return pd.DataFrame(games, columns=["home_team", "away_team", "status"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict winners and probabilities for upcoming NBA games."
    )
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="NBA game date, YYYY-MM-DD (default: tomorrow, US Eastern time).",
    )
    parser.add_argument(
        "--no-update",
        action="store_true",
        help="Skip refreshing the game history from the NBA API.",
    )
    args = parser.parse_args()

    game_date = args.date or default_game_date()

    games = pd.read_csv(OUTPUT_PATH) if args.no_update else update_dataset()
    _, state = simulate(games)

    schedule = fetch_schedule(game_date)
    if schedule.empty:
        print(f"No NBA games on {game_date:%Y-%m-%d}.")
        return

    rows = []
    for game in schedule.itertuples(index=False):
        home_rating = state.ratings.get(game.home_team, INITIAL_RATING)
        away_rating = state.ratings.get(game.away_team, INITIAL_RATING)
        advantage = state.advantages.advantage(game.home_team)
        probability = home_win_probability(home_rating, away_rating, advantage)
        favorite = game.home_team if probability >= 0.5 else game.away_team
        confidence = max(probability, 1 - probability)
        rows.append(
            {
                "matchup": f"{game.away_team} @ {game.home_team}",
                "status": game.status,
                "favorite": favorite,
                "confidence": confidence,
                "pick": confidence >= CONFIDENCE_THRESHOLD,
            }
        )

    print(f"\nNBA games on {game_date:%Y-%m-%d} ({len(rows)} games):\n")
    width = max(len(row["matchup"]) for row in rows)
    for row in rows:
        flag = "PICK >=67%" if row["pick"] else ""
        print(
            f"{row['matchup']:<{width}}  {row['status']:<12}"
            f"{row['favorite']} {row['confidence']:6.1%}  {flag}"
        )


if __name__ == "__main__":
    main()
