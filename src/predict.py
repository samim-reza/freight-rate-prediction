"""Train on all ten labelled months and write the two prediction files."""

from __future__ import annotations

from pathlib import Path

from data import clean, daily_market_index, flag_bad_rates, load
from features import add_features
from model import RateModel

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    train, future, december = load("train_test.csv"), load("validation.csv"), load("december_chart_inputs.csv")
    market = daily_market_index(train, future)
    fill = train["weight"].abs().median()
    good = train[~flag_bad_rates(train)]
    model = RateModel().fit(add_features(clean(good, fill), market))

    future["predicted_rate"] = model.predict(add_features(clean(future, fill), market)).round(2)
    template = load_template()
    answers = template[["load_id"]].merge(future[["load_id", "predicted_rate"]], on="load_id", how="left", validate="1:1")
    answers.to_csv(ROOT / "validation_predictions.csv", index=False)

    # The December file has no coordinates, so look the two cities up in the training data.
    places = train.drop_duplicates("pickup").set_index("pickup")
    inputs = december.assign(
        pickup_lat=december["pickup"].map(places["pickup_lat"]), pickup_lon=december["pickup"].map(places["pickup_lon"]),
        delivery_lat=december["delivery"].map(places["pickup_lat"]), delivery_lon=december["delivery"].map(places["pickup_lon"]),
        distance=december["distance"].astype(float), weight=december["weight"].astype(float),
    )
    december["predicted_rate"] = model.predict(add_features(clean(inputs, fill), market)).round(2)
    december.to_csv(ROOT / "december_predictions.csv", index=False)
    print(answers["predicted_rate"].describe().round(2).to_string())
    print(december[["date", "predicted_rate"]].to_string(index=False))


def load_template():
    import pandas as pd

    return pd.read_csv(ROOT / "data" / "validation_predictions_template.csv")


if __name__ == "__main__":
    main()
