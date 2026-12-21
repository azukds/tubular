"""Synthetic dataset for profiling the tubular pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

BASE_NUMERIC_COLUMNS = ["AveOccup", "HouseAge", "Population"]
N_COPIES = 7


def create_dataset(n_rows: int = 20_640, seed: int = 0) -> pl.DataFrame:
    """Create a seeded synthetic dataset that every transformer in the profiling pipeline can use.

    Mimics the shape of the California housing data: numeric columns with
    nulls, several categorical columns (one with a rare level, one with
    two levels for OHE) and a numeric target ('AveRooms').

    Args:
    ----
        n_rows: number of rows to generate
        seed: random seed

    Returns:
    -------
        pl.DataFrame: dataset

    """
    rng = np.random.default_rng(seed)

    def with_nulls(values: np.ndarray, null_frac: float) -> np.ndarray:
        values = values.astype("float64")
        values[rng.random(n_rows) < null_frac] = np.nan
        return values

    base = {
        "AveRooms": rng.gamma(shape=9.0, scale=0.6, size=n_rows),
        "AveOccup": with_nulls(rng.gamma(shape=3.0, scale=1.0, size=n_rows), 0.01),
        "HouseAge": with_nulls(rng.integers(1, 53, size=n_rows), 0.05),
        "Population": with_nulls(rng.gamma(shape=2.0, scale=700.0, size=n_rows), 0.005),
    }

    levels = np.array(["a", "b", "c", "d", "e", "f", "g", "d", "h", "a"])
    cat = levels[rng.integers(0, len(levels), size=n_rows)].astype(object)
    # rare level
    cat[rng.random(n_rows) < 0.0005] = "z"

    data = dict(base)
    for i in range(1, 5):
        data[f"categorical_{i}"] = cat
    data["categorical_ohe"] = np.where(rng.random(n_rows) < 0.5, "a", "b").astype(
        object
    )

    for i in range(1, N_COPIES + 1):
        for col in BASE_NUMERIC_COLUMNS:
            data[f"{col}_{i}"] = base[col]

    # nan -> null for polars
    return pl.DataFrame(data, nan_to_null=True)


def to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    """Convert to pandas, keeping missing numerics as NaN."""
    return df.to_pandas()
