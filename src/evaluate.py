"""Compare models on development seasons: train on earlier seasons, predict the next one."""
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from build_player_games import regular_season
from config import PROCESSED, TEST_SEASONS, VALIDATION_SEASONS
from models import MODELS


def load_development():
    table = regular_season(pd.read_parquet(PROCESSED / "features.parquet"))
    return table[table.season < min(TEST_SEASONS)]


def walk_forward(table, models=MODELS):
    """Predictions for each validation season from models trained only on earlier seasons."""
    results = []
    for season in VALIDATION_SEASONS:
        train, valid = table[table.season < season], table[table.season == season].copy()
        for name, model in models.items():
            valid[name] = model().fit(train).predict(valid)
        results.append(valid)
    return pd.concat(results, ignore_index=True)


def score(predictions, names):
    """Average log loss and Brier score. Lower is better for both."""
    return pd.DataFrame({n: {"log loss": log_loss(predictions.scored, predictions[n]),
                             "brier": brier_score_loss(predictions.scored, predictions[n])}
                         for n in names}).T


def calibration(predictions, name):
    """Group predictions by size and compare with how often those players scored."""
    bins = pd.cut(predictions[name], [0, .05, .1, .2, .3, .4, .5, .6, 1])
    return predictions.groupby(bins, observed=True).agg(
        player_games=("scored", "size"), predicted=(name, "mean"), actual=("scored", "mean"))


def main():
    predictions = walk_forward(load_development())
    names = list(MODELS)
    print(score(predictions, names).round(4), "\n")
    by_season = {s: score(p, names)["log loss"] for s, p in predictions.groupby("season")}
    print("Log loss by season\n", pd.DataFrame(by_season).round(4), "\n", sep="")
    by_position = {k: score(p, names)["log loss"] for k, p in predictions.groupby("position")}
    print("Log loss by position\n", pd.DataFrame(by_position).round(4), "\n", sep="")
    print("Calibration, touchdown model\n",
          calibration(predictions, "touchdown model").round(3), sep="")

    availability = regular_season(pd.read_parquet(PROCESSED / "availability.parquet"))
    regulars = availability[availability.season.isin(VALIDATION_SEASONS)
                            & (availability.games_played_share >= 0.6)
                            & (availability.recent_snaps >= 15)]
    print("\nWill he play? Regular players, by injury label\n",
          regulars.groupby("label").agg(player_games=("played", "size"),
                                        predicted=("play_chance", "mean"),
                                        actual=("played", "mean")).round(3), sep="")


if __name__ == "__main__":
    main()
