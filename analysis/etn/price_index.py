"""Hedonic (composition-adjusted) quarterly price index.

A raw median EUR/m2 per quarter moves when the *mix* of sold apartments changes
(e.g. new builds are 12 % of 2024 sales but 2 % of 2026 sales), not only when
prices change. The hedonic index instead asks: by how much did the sales of a
quarter beat what a fixed model predicts for those same apartments?

    index_q = exp(median over sales in q of [log(EUR/m2) - f(x)])

f is a linear hedonic model (location, size, age, position, accessories) trained
only on the training years; it is re-fit against the improved index a couple of
times so that f and the index are consistent. Later quarters need no re-training:
in production the index is recomputed from the newest sales with f fixed.
"""

import numpy as np
import pandas as pd

from .features import add_index, quarterly_index
from .models import Linear

MIN_SALES_PER_QUARTER = 30
N_ITER = 3


def _residual_index(model: Linear, everything: pd.DataFrame) -> pd.Series:
    resid = everything["y"] - model._predict_rel(everything)
    q = everything["datum"].dt.to_period("Q")
    g = resid.groupby(q)
    idx = np.exp(g.median()[g.size() >= MIN_SALES_PER_QUARTER])
    full = pd.period_range(q.min(), q.max(), freq="Q")
    return idx.reindex(full).ffill()


def hedonic_index(train: pd.DataFrame, everything: pd.DataFrame) -> pd.Series:
    """train: sales the hedonic model may learn from; everything: all sales (any status)."""
    idx = quarterly_index(everything)
    for _ in range(N_ITER):
        model = Linear(use_index=True).fit(add_index(train, idx))
        idx = _residual_index(model, add_index(everything, idx))
    return idx
