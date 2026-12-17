"""Features that keep working in future months and in cities never seen in training.

quote_signal is left out on purpose. Inside a month it tracks the rate per mile almost
perfectly, but its direction flips from month to month, and in November and December it
carries no information (see validate.py, "signal check").
"""

from __future__ import annotations

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
QUARTER_END_WINDOW = 42  # days before quarter end when rates start to climb
STATIC = ["distance", "weight", "reefer", "flatbed", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def add_features(df: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["log_distance"] = np.log(out["distance"])
    out["reefer"] = (out["equipment"] == "Reefer").astype(float)
    out["flatbed"] = (out["equipment"] == "Flatbed").astype(float)

    # Market index, split into its weekly level and the day-of-week swing around it.
    level = market.rolling(7, center=True, min_periods=4).mean()
    out["market_level"] = out["date"].map(level) - 1
    out["market_swing"] = out["date"].map(market) - 1 - out["market_level"]

    # Calendar: steady growth, a yearly cycle and the quarter-end squeeze.
    out["months"] = (out["date"] - START).dt.days / 30.4
    angle = 2 * np.pi * out["date"].dt.dayofyear / 365
    out["year_sin"], out["year_cos"] = np.sin(angle), np.cos(angle)
    quarter_end = out["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    days_left = (quarter_end - out["date"]).dt.days
    out["quarter_end"] = np.clip(1 - days_left / QUARTER_END_WINDOW, 0, None) ** 2
    return out


def _surface(lat: pd.Series, lon: pd.Series) -> list[pd.Series]:
    """Smooth map of location, so a new city borrows from the cities around it."""
    a, b = (lat - 35) / 5, (lon + 92) / 13
    return [a, b, a**2, b**2, a * b, a**3, b**3, a**2 * b, a * b**2]


def structured_matrix(df: pd.DataFrame) -> np.ndarray:
    """Inputs of the linear stage. Distance itself is added as a spline in model.py."""
    long_haul = df["log_distance"] - 6.85
    weight = (df["weight"] - 31_000) / 10_000
    columns = [
        weight, weight**2, weight * long_haul,
        df["reefer"], df["flatbed"], df["reefer"] * long_haul, df["flatbed"] * long_haul,
        df["market_level"], df["market_swing"], df["market_level"] * long_haul,
        df["months"], df["year_sin"], df["year_cos"],
        df["quarter_end"], df["quarter_end"] * df["reefer"], df["quarter_end"] * df["flatbed"],
        *_surface(df["pickup_lat"], df["pickup_lon"]),
        *_surface(df["delivery_lat"], df["delivery_lon"]),
    ]
    return np.column_stack(columns)
