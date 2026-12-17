"""Check the model the way it will be used: train on the past, test on the next two months."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import clean, daily_market_index, flag_bad_rates, load
from features import STATIC, add_features
from model import RateModel

REPORTS = Path(__file__).resolve().parents[1] / "reports"
CUTOFFS = ["2025-07-01", "2025-08-01", "2025-09-01"]  # each test window is the next two months
TIME_FEATURES = ["market_level", "market_swing", "quarter_end", "months"]


class PlainTrees:
    """Comparison model: one gradient-boosted model on everything."""

    def __init__(self, features: list[str]):
        self.features = features
        self.model = lgb.LGBMRegressor(
            n_estimators=900, learning_rate=0.04, num_leaves=63, min_child_samples=40, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, objective="regression_l1", random_state=0, verbose=-1,
        )

    def fit(self, df):
        self.model.fit(df[self.features], np.log(df["posted_rate"] / df["distance"]))
        return self

    def predict(self, df):
        return np.exp(self.model.predict(df[self.features])) * df["distance"].to_numpy()


class MedianRate:
    """Baseline: the usual rate per mile for this distance band and equipment."""

    bands = [0, 100, 200, 300, 400, 600, 800, 1000, 1400, 1800, 2400, 9999]

    def _key(self, df):
        return [pd.cut(df["distance"], self.bands), df["equipment"]]

    def fit(self, df):
        self.table = (df["posted_rate"] / df["distance"]).groupby(self._key(df), observed=False).median()
        return self

    def predict(self, df):
        return self.table.reindex(pd.MultiIndex.from_arrays(self._key(df))).to_numpy() * df["distance"].to_numpy()


MODELS = {
    "Median rate per mile (baseline)": MedianRate,
    "Trees, with quote_signal": lambda: PlainTrees(STATIC + TIME_FEATURES + ["quote_signal"]),
    "Trees, without quote_signal": lambda: PlainTrees(STATIC + TIME_FEATURES),
    "Structured model only": lambda: RateModel(use_trees=False),
    "Final: structured + trees": RateModel,
}


def scores(test: pd.DataFrame, predicted: np.ndarray) -> dict[str, float]:
    """Errors on loads with a believable label, plus MAE on every load for transparency."""
    error = predicted - test["posted_rate"]
    good = ~test["bad_rate"]
    relative = error[good] / test.loc[good, "posted_rate"]
    return {
        "MAPE %": relative.abs().mean() * 100,
        "bias %": relative.mean() * 100,
        "MAE $": error[good].abs().mean(),
        "RMSE $": float(np.sqrt((error[good] ** 2).mean())),
        "MAE $ (all loads)": error.abs().mean(),
    }


def prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    train, future = load("train_test.csv"), load("validation.csv")
    market = daily_market_index(train, future)
    fill = train["weight"].abs().median()
    train["bad_rate"] = flag_bad_rates(train)
    return add_features(clean(train, fill), market), add_features(clean(future, fill), market)


def backtest(train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cutoff in map(pd.Timestamp, CUTOFFS):
        past = train[(train["date"] < cutoff) & ~train["bad_rate"]]
        nxt = train[(train["date"] >= cutoff) & (train["date"] < cutoff + pd.DateOffset(months=2))]
        for name, make in MODELS.items():
            rows.append({"split": f"test {cutoff:%b}-{cutoff + pd.DateOffset(months=1):%b}", "model": name,
                         **scores(nxt, make().fit(past).predict(nxt))})
    # A random split, only to show how misleading it is here.
    pick = np.random.default_rng(0).random(len(train)) < 0.2
    for name, make in MODELS.items():
        rows.append({"split": "random 20%", "model": name,
                     **scores(train[pick], make().fit(train[~pick & ~train["bad_rate"]]).predict(train[pick]))})
    return pd.DataFrame(rows)


def unseen_cities(train: pd.DataFrame) -> dict[str, float]:
    """12% of the final loads use a city absent from training, so hold out cities and months."""
    cities = np.array(sorted(train["pickup"].unique()))
    np.random.default_rng(0).shuffle(cities)
    results = []
    for group in np.array_split(cities, 8):
        touches = train["pickup"].isin(group) | train["delivery"].isin(group)
        past = train[~touches & (train["date"] < "2025-09-01") & ~train["bad_rate"]]
        nxt = train[touches & (train["date"] >= "2025-09-01")]
        results.append(scores(nxt, RateModel().fit(past).predict(nxt)))
    return pd.DataFrame(results).mean().to_dict()


def signal_check(train: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
    """Correlation of quote_signal with the model's rate per mile, per month. Needs no labels."""
    model = RateModel().fit(train[~train["bad_rate"]])
    both = pd.concat([train, future], ignore_index=True)
    # Put every load on the same date so only its own characteristics differ.
    fixed = both.assign(**{c: 0.0 for c in ["market_level", "market_swing", "months", "year_sin", "year_cos", "quarter_end"]})
    both["static_rpm"] = model.predict(fixed) / both["distance"]
    return both.groupby(both["date"].dt.month).apply(
        lambda g: g["quote_signal"].corr(g["static_rpm"]), include_groups=False)


def figures(train, check, results):
    out = REPORTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=180)
    bars = ax.bar(months, check.values, color="#064A56")
    ax.bar_label(bars, labels=[f"{value:.2f}".replace("-0.00", "0.00") for value in check.values], padding=2, fontsize=8)
    ax.axvspan(9.5, 11.5, color="#D9822B", alpha=0.15, lw=0)
    ax.text(10.5, 1.12, "to predict", ha="center", color="#A85B12", fontsize=9)
    ax.axhline(0, color="#455A60", lw=0.8)
    ax.set(ylim=(-1.3, 1.3), ylabel="Correlation with rate per mile")
    ax.set_title("quote_signal flips direction, then means nothing in Nov-Dec", loc="left", fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "quote_signal.png"); plt.close(fig)

    weekly = train[~train["bad_rate"]].assign(rpm=lambda d: d["posted_rate"] / d["distance"])
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=180)
    for kind, color in {"Dry Van": "#064A56", "Reefer": "#4C9AA8", "Flatbed": "#D9822B"}.items():
        line = weekly[weekly["equipment"] == kind].set_index("date")["rpm"].resample("W").median()
        ax.plot(line.index, line, label=kind, color=color, lw=2)
    for day in ("2025-03-31", "2025-06-30", "2025-09-30"):
        ax.axvline(pd.Timestamp(day), color="#9DAFB3", ls="--", lw=1)
    ax.set_ylabel("Median rate per mile ($)")
    ax.set_title("Rates climb into each quarter end (dashed), most of all for flatbeds", loc="left", fontweight="bold")
    ax.legend(frameon=False, ncol=3); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / "seasonality.png"); plt.close(fig)


def main() -> None:
    train, future = prepare()
    results = backtest(train)
    cities = unseen_cities(train)
    check = signal_check(train, future)
    figures(train, check, results)
    table = results.pivot(index="model", columns="split", values="MAPE %").loc[list(MODELS)]
    table = table[["random 20%"] + [c for c in table.columns if c != "random 20%"]]
    print("MAPE % by split\n", table.round(2).to_string())
    print("\nFinal model in detail\n", results[results["model"].str.startswith("Final")].round(2).to_string(index=False))
    print("\nUnseen cities, Sep-Oct:", {k: round(v, 2) for k, v in cities.items()})
    print("\nquote_signal correlation by month:", check.round(2).to_dict())
    print("\nLabels treated as errors:", int(train["bad_rate"].sum()), "of", len(train))
    results.round(4).to_csv(REPORTS / "backtest.csv", index=False)
    (REPORTS / "summary.json").write_text(json.dumps(
        {"unseen_cities": cities, "quote_signal_correlation": {int(k): float(v) for k, v in check.items()}}, indent=2))


if __name__ == "__main__":
    main()
