import argparse

from .download import download
from .elo_history import build_elo_history
from .league_table import build_table
from .predict import predict_next_matchweek
from .season import build_season_projection
from .tracker import build_tracker
from .train import train

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weekly EPL prediction update")
    parser.add_argument("--all", action="store_true", help="download every season (first run only)")
    parser.add_argument("--skip-download", action="store_true", help="use the CSV files already in data/raw")
    args = parser.parse_args()

    if not args.skip_download:
        download(only_current=not args.all)
    train()
    predict_next_matchweek()
    build_table()
    build_elo_history()
    build_season_projection()
    build_tracker()
    print("\nweekly update finished.")
