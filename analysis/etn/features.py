"""Price index, features and the temporal split.

Target is log(EUR/m2). Two variants:
- "brez indeksa": the model sees calendar time `t` and must extrapolate the trend.
- "z indeksom":   the model learns the price *relative* to the market level of the
  sale's quarter. At prediction time the current level is not known yet, so it is
  nowcast from the last known quarter times the average quarterly growth of the
  year before it - exactly what a production app would have.
"""

import numpy as np
import pandas as pd

from . import config as C

TRAIN_YEARS = (2018, 2023)
TEST_YEARS = (2024, 2025)
MOMENTUM_QUARTERS = 4  # growth window for the index nowcast
RARE_KO_MIN = 30  # train sales per KO below which a KO is "rare"

NUM_FEATURES = ["povrsina", "starost", "n_parking", "n_garaza", "n_shramb"]
BOOL_FEATURES = ["novogradnja", "ima_zemljisce"]
CAT_FEATURES = ["ko", "lega"]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    market = pd.read_parquet(C.PROCESSED_DIR / "stanovanja_mol.parquet")
    review = pd.read_parquet(C.PROCESSED_DIR / "stanovanja_mol_v_preverjanju.parquet")
    return market, review


def quarterly_index(everything: pd.DataFrame) -> pd.Series:
    """Median EUR/m2 of all sales (verified + under review) per quarter."""
    q = everything.groupby(everything["datum"].dt.to_period("Q"))["cena_m2"].median()
    full = pd.period_range(q.index.min(), q.index.max(), freq="Q")
    return q.reindex(full).ffill()


def nowcast(index: pd.Series, quarters: pd.Series) -> np.ndarray:
    """Index level for each quarter using only earlier quarters: I[q-1] * growth."""
    first = index.index.min()
    lag1 = index.reindex((quarters - 1).where(quarters > first, first)).to_numpy()
    lagk = index.reindex(quarters - 1 - MOMENTUM_QUARTERS).to_numpy()
    growth = (lag1 / lagk) ** (1 / MOMENTUM_QUARTERS)
    return np.where(np.isnan(growth), lag1, lag1 * growth)


def add_index(df: pd.DataFrame, index: pd.Series) -> pd.DataFrame:
    q = df["datum"].dt.to_period("Q")
    return df.assign(
        idx_same=index.reindex(q).to_numpy(),  # used for training targets
        idx_pred=nowcast(index, q),            # known at prediction time
        t=(df["datum"] - pd.Timestamp("2018-01-01")).dt.days / 365.25,
        y=np.log(df["cena_m2"]),
    )


def split(df: pd.DataFrame, years: tuple[int, int]) -> pd.DataFrame:
    return df[df["leto"].between(*years)]


def ko_centroids(train: pd.DataFrame) -> pd.DataFrame:
    return train.groupby("ko")[["e", "n"]].median().rename(columns={"e": "ko_e", "n": "ko_n"})
