"""Temporal validation: train 2018-2023, test 2024-2025, plus a 2026 production check.

Everything tuned on the training years uses rolling-origin validation: for each year
Y in 2020-2023 a model trained on years < Y predicts Y. Pooling four years is robust
to one unusual year (2023 alone gave much wider residuals and a much smaller model).
This picks the number of LightGBM trees and calibrates the 80 % prediction intervals:
- split conformal: constant-width band from residual quantiles,
- CQR (conformalized quantile regression): LightGBM q10/q90 models widened by a
  calibrated margin, so the band adapts per apartment.
"""

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from .features import RARE_KO_MIN, TEST_YEARS, TRAIN_YEARS, add_index, load, split
from .models import LGBM, SEED, Baseline, Linear
from .price_index import hedonic_index

ALPHA = 0.2  # 80 % intervals
ROLLING_YEARS = [2020, 2021, 2022, 2023]
N_ESTIMATORS_GRID = [100, 200, 400, 800, 1500]


def metrics(cena: np.ndarray, pred: np.ndarray) -> dict:
    err = (pred - cena) / cena
    ape = np.abs(err)
    return {
        "n": len(cena),
        "MAPE": ape.mean(),
        "MdAPE": np.median(ape),
        "znotraj_10pct": (ape <= 0.10).mean(),
        "znotraj_20pct": (ape <= 0.20).mean(),
        "pristranskost": np.median(err),  # median signed error; < 0 = underestimates
        "RMSE_eur": np.sqrt(np.mean((pred - cena) ** 2)),
    }


def _price(df: pd.DataFrame, log_m2: np.ndarray) -> np.ndarray:
    return np.exp(log_m2) * df["povrsina"].to_numpy()


def tune_n_estimators(market: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    rows = []
    for year in ROLLING_YEARS:
        past, val = market[market["leto"] < year], market[market["leto"] == year]
        for n in N_ESTIMATORS_GRID:
            pred = _price(val, LGBM(True, n).fit(past).predict(val))
            rows.append({"leto": year, "n_estimators": n, **metrics(val["cena"].to_numpy(), pred)})
    cv = pd.DataFrame(rows)
    best = int(cv.groupby("n_estimators")["MdAPE"].mean().idxmin())
    return best, cv


@dataclass
class Intervals:
    split_lo: float
    split_hi: float
    cqr_margin: float
    n_estimators: int

    def to_dict(self) -> dict:
        return {k: float(v) for k, v in self.__dict__.items()}


def calibrate(market: pd.DataFrame, n_est: int) -> Intervals:
    """Pool out-of-time residuals: for each Y, models trained on years < Y predict year Y."""
    resid, scores = [], []
    for year in ROLLING_YEARS:
        past = market[market["leto"] < year]
        point = LGBM(True, n_est).fit(past)
        lo = LGBM(True, n_est, "quantile", ALPHA / 2).fit(past)
        hi = LGBM(True, n_est, "quantile", 1 - ALPHA / 2).fit(past)
        cal = market[market["leto"] == year]
        y = cal["y"].to_numpy()
        resid.append(y - point.predict(cal))
        scores.append(np.maximum(lo.predict(cal) - y, y - hi.predict(cal)))
    r, sc = np.concatenate(resid), np.concatenate(scores)
    n = len(sc)
    level = min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n)
    return Intervals(
        split_lo=float(np.quantile(r, ALPHA / 2)),
        split_hi=float(np.quantile(r, 1 - ALPHA / 2)),
        cqr_margin=float(np.quantile(sc, level, method="higher")),
        n_estimators=n_est,
    )


def predict_intervals(train: pd.DataFrame, df: pd.DataFrame, point: LGBM, iv: Intervals) -> pd.DataFrame:
    lo = LGBM(True, iv.n_estimators, "quantile", ALPHA / 2).fit(train)
    hi = LGBM(True, iv.n_estimators, "quantile", 1 - ALPHA / 2).fit(train)
    p = point.predict(df)
    out = pd.DataFrame({
        "pred": _price(df, p),
        "split_lo": _price(df, p + iv.split_lo), "split_hi": _price(df, p + iv.split_hi),
        "cqr_lo": _price(df, lo.predict(df) - iv.cqr_margin),
        "cqr_hi": _price(df, hi.predict(df) + iv.cqr_margin),
    }, index=df.index)
    # quantile models can cross the point prediction; keep the band around it
    out["cqr_lo"] = np.minimum(out["cqr_lo"], out["pred"])
    out["cqr_hi"] = np.maximum(out["cqr_hi"], out["pred"])
    return out


def coverage(df: pd.DataFrame, p: pd.DataFrame, kind: str) -> dict:
    c = df["cena"].to_numpy()
    lo, hi = p[f"{kind}_lo"].to_numpy(), p[f"{kind}_hi"].to_numpy()
    return {f"pokritost_{kind}": ((c >= lo) & (c <= hi)).mean(),
            f"sirina_{kind}": np.median((hi - lo) / p["pred"].to_numpy())}


def segments(test: pd.DataFrame, p: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    ko_n = train["ko"].value_counts()
    rare = test["ko"].map(ko_n).fillna(0) < RARE_KO_MIN
    top_pred = p["pred"] >= p["pred"].quantile(0.9)
    top_true = test["cena"] >= test["cena"].quantile(0.9)
    segs = {
        "Vse": test.index == test.index,
        "Rabljena stanovanja": ~test["novogradnja"],
        "Novogradnje": test["novogradnja"],
        "Garsonjere (< 35 m²)": test["povrsina"] < 35,
        "35–100 m²": test["povrsina"].between(35, 100),
        "Velika (> 100 m²)": test["povrsina"] > 100,
        "Pogoste KO (≥ 30 učnih prodaj)": ~rare,
        "Redke KO (< 30 učnih prodaj)": rare,
        "Zgornjih 10 % po napovedani ceni": top_pred,
        "Zgornjih 10 % po dejanski ceni": top_true,
        "Pritličje": test["lega"].eq("pritličje"),
        "Mansarda / klet / drugo": test["lega"].isin(["mansarda", "klet", "drugo"]),
        "Stavbe starejše od 100 let": test["starost"] > 100,
        "Leto 2024": test["leto"].eq(2024),
        "Leto 2025": test["leto"].eq(2025),
    }
    rows = []
    for name, m in segs.items():
        m = np.asarray(m)
        if m.sum() == 0:
            continue
        d, pp = test[m], p[m]
        rows.append({"segment": name, **metrics(d["cena"].to_numpy(), pp["pred"].to_numpy()),
                     **coverage(d, pp, "split"), **coverage(d, pp, "cqr")})
    return pd.DataFrame(rows).set_index("segment")


def random_split_demo(market: pd.DataFrame, n_est: int) -> dict:
    """Same LightGBM, but an 80/20 random split over 2018-2025 instead of time."""
    rng = np.random.default_rng(SEED)
    is_test = rng.random(len(market)) < 0.2
    tr, te = market[~is_test], market[is_test]
    m = LGBM(False, n_est).fit(tr)
    return metrics(te["cena"].to_numpy(), _price(te, m.predict(te)))


def rmse_concentration(test: pd.DataFrame, pred: np.ndarray) -> float:
    """Share of the squared error that comes from the 10 % most expensive apartments."""
    sq = (pred - test["cena"].to_numpy()) ** 2
    top = test["cena"].to_numpy() >= np.quantile(test["cena"], 0.9)
    return float(sq[top].sum() / sq.sum())


def run() -> dict:
    market_raw, review_raw = load()
    everything = pd.concat([market_raw, review_raw])
    # Index for evaluation: hedonic model may only learn from the training years.
    index = hedonic_index(split(market_raw, TRAIN_YEARS), everything)
    market, review = add_index(market_raw, index), add_index(review_raw, index)

    train, test = split(market, TRAIN_YEARS), split(market, TEST_YEARS)
    test_with_review = pd.concat([test, split(review, TEST_YEARS)])

    n_est, cv = tune_n_estimators(train)

    rows, preds = [], {}
    for use_index in (False, True):
        variant = "z indeksom" if use_index else "brez indeksa"
        lgbm = LGBM(use_index, n_est).fit(train)
        fitted = [Baseline(use_index).fit(train), Linear(use_index).fit(train), lgbm]
        for m in fitted:
            for test_name, d in (("Test 2024–2025", test), ("Test 2024–2025 + v preverjanju", test_with_review)):
                pred = _price(d, m.predict(d))
                rows.append({"model": m.name, "razlicica": variant, "testni_nabor": test_name,
                             **metrics(d["cena"].to_numpy(), pred)})
                preds[(m.name, variant, test_name)] = pred
        if use_index:
            best = lgbm
    table = pd.DataFrame(rows)

    iv = calibrate(train, n_est)
    p_test = predict_intervals(train, test, best, iv)
    seg = segments(test, p_test, train)

    # Production check: refit everything (index too) on all verified sales 2018-2025,
    # predict 2026 sales (all still under review).
    prod_index = hedonic_index(market_raw, everything)
    prod_train = add_index(market_raw, prod_index)
    review = add_index(review_raw, prod_index)
    prod = LGBM(True, n_est).fit(prod_train)
    prod_iv = iv
    t26 = review[review["leto"] == 2026]
    p26 = predict_intervals(prod_train, t26, prod, prod_iv)
    check_2026 = {**metrics(t26["cena"].to_numpy(), p26["pred"].to_numpy()),
                  **coverage(t26, p26, "split"), **coverage(t26, p26, "cqr")}

    rnd = random_split_demo(market, n_est)
    lgbm_test = preds[("LightGBM", "z indeksom", "Test 2024–2025")]
    summary = {
        "n_train": len(train), "n_test": len(test), "n_test_with_review": len(test_with_review),
        "n_estimators": n_est,
        "intervals": iv.to_dict(),
        "random_split_lgbm_brez_indeksa": rnd,
        "rmse_delez_top10": rmse_concentration(test, lgbm_test),
        "check_2026": check_2026,
        "indeks_zadnja_cetrtletja": {str(k): float(v) for k, v in prod_index.tail(8).items()},
    }

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(C.REPORTS_DIR / "validacija_modeli.csv", index=False)
    seg.to_csv(C.REPORTS_DIR / "validacija_segmenti.csv")
    cv.to_csv(C.REPORTS_DIR / "validacija_rolling_cv.csv", index=False)
    (C.REPORTS_DIR / "validacija_povzetek.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    return {"table": table, "segments": seg, "summary": summary, "index": prod_index,
            "prod_model": prod, "prod_intervals": prod_iv, "prod_train": prod_train}
