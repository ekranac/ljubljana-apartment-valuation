"""Three models with one interface.

fit(train) learns `target` = log(EUR/m2), optionally minus log(index of the same
quarter). predict(df) returns predicted log(EUR/m2) on the absolute scale, adding
back log(nowcast index) when the index variant is used.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BOOL_FEATURES, CAT_FEATURES, NUM_FEATURES, RARE_KO_MIN, ko_centroids

AGE_BINS = [-1, 1, 10, 30, 50, 70, 100, 1000]
SEED = 42


class _Base:
    def __init__(self, use_index: bool):
        self.use_index = use_index

    def _target(self, df: pd.DataFrame) -> np.ndarray:
        return (df["y"] - np.log(df["idx_same"])).to_numpy() if self.use_index else df["y"].to_numpy()

    def _offset(self, df: pd.DataFrame) -> np.ndarray:
        return np.log(df["idx_pred"]).to_numpy() if self.use_index else 0.0

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self._predict_rel(df) + self._offset(df)


class Baseline(_Base):
    """Median EUR/m2 per cadastral municipality x area (rare KO -> city median)."""

    name = "Baseline (mediana KO)"

    def fit(self, train: pd.DataFrame) -> "Baseline":
        y = pd.Series(self._target(train), index=train.index)
        g = y.groupby(train["ko"])
        self.ko_median = g.median()[g.size() >= RARE_KO_MIN]
        self.global_median = float(y.median())
        return self

    def _predict_rel(self, df: pd.DataFrame) -> np.ndarray:
        return df["ko"].map(self.ko_median).fillna(self.global_median).to_numpy()


def _linear_frame(df: pd.DataFrame, use_index: bool) -> pd.DataFrame:
    x = pd.DataFrame({
        "log_povrsina": np.log(df["povrsina"]),
        "log_povrsina2": np.log(df["povrsina"]) ** 2,
        "starost_razred": pd.cut(df["starost"], AGE_BINS).astype(str),
        "ko": df["ko"], "lega": df["lega"],
        "parking": df["n_parking"].gt(0).astype(int),
        "garaza": df["n_garaza"].gt(0).astype(int),
        "shramba": df["n_shramb"].gt(0).astype(int),
        "novogradnja": df["novogradnja"].astype(int),
        "zemljisce": df["ima_zemljisce"].astype(int),
    }, index=df.index)
    if not use_index:
        x["t"] = df["t"]
    return x


class Linear(_Base):
    """Ridge regression on log(EUR/m2) == regression on log(price) with log(area) as a feature."""

    name = "Linearna regresija"

    def fit(self, train: pd.DataFrame) -> "Linear":
        x = _linear_frame(train, self.use_index)
        cats = ["starost_razred", "ko", "lega"]
        nums = [c for c in x.columns if c not in cats]
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=RARE_KO_MIN), cats),
            ("num", StandardScaler(), nums),
        ])
        self.pipe = make_pipeline(pre, Ridge(alpha=1.0)).fit(x, self._target(train))
        return self

    def _predict_rel(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(_linear_frame(df, self.use_index))


LGB_PARAMS = dict(
    learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=1.0, cat_smooth=20, min_data_per_group=30,
    random_state=SEED, verbose=-1,
)


class LGBM(_Base):
    name = "LightGBM"

    def __init__(self, use_index: bool, n_estimators: int = 400, objective: str = "regression",
                 alpha: float | None = None):
        super().__init__(use_index)
        self.n_estimators, self.objective, self.alpha = n_estimators, objective, alpha

    def features(self) -> list[str]:
        f = ["ko", "ko_e", "ko_n", "lega", *NUM_FEATURES, *BOOL_FEATURES]
        return f if self.use_index else [*f, "t"]

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        x = df.join(self.centroids, on="ko")
        x = x.assign(
            ko=pd.Categorical(x["ko"], categories=self.ko_categories),
            lega=pd.Categorical(x["lega"], categories=self.lega_categories),
            novogradnja=x["novogradnja"].astype(int), ima_zemljisce=x["ima_zemljisce"].astype(int),
        )
        return x[self.features()]

    def fit(self, train: pd.DataFrame) -> "LGBM":
        self.centroids = ko_centroids(train)
        self.ko_categories = sorted(train["ko"].unique())
        self.lega_categories = sorted(train["lega"].unique())
        params = dict(LGB_PARAMS, objective=self.objective, n_estimators=self.n_estimators)
        if self.alpha is not None:
            params["alpha"] = self.alpha
        self.model = lgb.LGBMRegressor(**params).fit(self._frame(train), self._target(train))
        return self

    def _predict_rel(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._frame(df))
