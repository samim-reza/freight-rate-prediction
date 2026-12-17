"""Load the assessment files and fix the data-quality issues found in exploration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / name, parse_dates=["date"])


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Average market_index per day.

    98% of its variance is between days, so the daily mean is a cleaner signal than
    the noisy per-load value, and it fills the missing ones. It uses inputs only,
    never the target.
    """
    loads = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    return loads.groupby("date")["market_index"].mean()


def flag_bad_rates(df: pd.DataFrame, tolerance: float = 0.45) -> pd.Series:
    """True for loads whose rate per mile is impossible for their distance and equipment.

    About 1.4% of the labels are 2-6x too low or too high. Normal loads stay within 25% of
    the typical rate and no load falls in between, so the exact tolerance does not matter.
    """
    log_rpm = np.log(df["posted_rate"] / df["distance"])
    bucket = pd.cut(np.log(df["distance"]), 30)
    typical = log_rpm.groupby([bucket, df["equipment"]], observed=True).transform("median")
    return (log_rpm - typical).abs() > tolerance


def clean(df: pd.DataFrame, weight_fill: float) -> pd.DataFrame:
    """Repair inputs. Negative weights are sign errors: their size matches normal loads."""
    out = df.copy()
    out["weight"] = out["weight"].abs().fillna(weight_fill)
    return out
