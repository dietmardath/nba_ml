from __future__ import annotations

import argparse
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
OUTPUT_PATH = ROOT / "data" / "nba_season.csv"
START_DATE = date(2015, 1, 1)

GAME_COLUMNS = ["date", "home_team", "away_team", "homescore", "awayscore", "type"]

# ESPN uses "LA Clippers"; the rest of the pipeline uses canonical NBA names.
TEAM_ALIASES = {"LA Clippers": "Los Angeles Clippers"}

ESPN_SCOREBOARD = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)
SEASON_TYPE_BY_SLUG = {
    "regular-season": "regular",
    "post-season": "playoffs",
}
HEADERS = {"User-Agent": "Mozilla/5.0 (nba_ml personal research tool)"}


def normalize_team_name(name: str) -> str:
    return TEAM_ALIASES.get(name, name)


def fetch_day(day: date) -> list[dict[str, object]]:
    """Fetch final scores for one day from the ESPN scoreboard API."""
    for attempt in range(3):
        try:
            r = requests.get(
                ESPN_SCOREBOARD,
                params={"dates": day.strftime("%Y%m%d")},
                headers=HEADERS,
                timeout=30,
            )
            r.raise_for_status()
            events = r.json().get("events", [])
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 ** (attempt + 1))
    else:
        raise RuntimeError(f"ESPN scoreboard unreachable for {day}")

    games = []
    for event in events:
        game_type = SEASON_TYPE_BY_SLUG.get(event.get("season", {}).get("slug", ""))
        if game_type is None:
            continue
        competition = event["competitions"][0]
        status = competition.get("status", {}).get("type", {})
        if status.get("state") != "post" or not status.get("completed", False):
            continue

        home = away = None
        for competitor in competition.get("competitors", []):
            if competitor.get("homeAway") == "home":
                home = competitor
            elif competitor.get("homeAway") == "away":
                away = competitor
        if home is None or away is None:
            continue
        try:
            home_score = int(home["score"])
            away_score = int(away["score"])
        except (KeyError, TypeError, ValueError):
            continue

        games.append(
            {
                "date": day.isoformat(),
                "home_team": normalize_team_name(home["team"]["displayName"]),
                "away_team": normalize_team_name(away["team"]["displayName"]),
                "homescore": home_score,
                "awayscore": away_score,
                "type": game_type,
            }
        )
    return games


def daterange(start: date, end: date):
    day = start
    while day <= end:
        yield day
        day += timedelta(days=1)


def fetch_games(start: date, end: date, progress: bool = False) -> pd.DataFrame:
    games: list[dict[str, object]] = []
    for i, day in enumerate(daterange(start, end)):
        if progress and i % 100 == 0:
            print(f"  ...{day} ({i + 1} days)")
        games.extend(fetch_day(day))
        time.sleep(0.25)  # be polite to the public API
    return pd.DataFrame(games, columns=GAME_COLUMNS)


def update_dataset(path: Path = OUTPUT_PATH, full: bool = False) -> pd.DataFrame:
    today = date.today()
    existing = None
    if not full and path.exists():
        existing = pd.read_csv(path, dtype=str)
        if not existing.empty:
            existing["homescore"] = existing["homescore"].astype(int)
            existing["awayscore"] = existing["awayscore"].astype(int)

    start = START_DATE if existing is None or existing.empty else pd.to_datetime(
        existing["date"]
    ).max().date()

    print(f"Fetching games from {start} to {today}...")
    fresh = fetch_games(start, today, progress=full)
    combined = (
        fresh
        if existing is None or existing.empty
        else pd.concat([existing, fresh], ignore_index=True)
    )
    combined = combined.drop_duplicates(
        subset=["date", "home_team", "away_team"], keep="last"
    ).sort_values(["date", "home_team", "away_team"], kind="stable")

    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(path, index=False)
    print(f"Saved {len(combined)} games to {path} ({len(fresh)} rows fetched)")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch NBA game results (ESPN scoreboard API, no key needed)."
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Refetch all days since 2015-01-01 instead of incrementally updating.",
    )
    args = parser.parse_args()
    update_dataset(args.output, full=args.full)


if __name__ == "__main__":
    main()
