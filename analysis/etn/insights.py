"""Market insights beyond the three EDA charts, saved to reports/insights.json.

All on cleaned apartment sales in Ljubljana, verified and under review together
(2025-2026 are almost entirely under review). 2026 covers January-September only.
"""

import json

import numpy as np
import pandas as pd

from . import config as C
from .features import load

ERA_BINS = [0, 1918, 1945, 1960, 1980, 2000, 2015, 3000]
ERA_LABELS = ["<1919", "1919–45", "1946–60", "1961–80", "1981–2000", "2001–15", "2016+"]
ERA_REFERENCE = "1961–80"
SIZE_BINS, SIZE_LABELS = [15, 35, 55, 80, 400], ["<35", "35–55", "55–80", "80+"]
EARLY, LATE = (2018, 2019), (2024, 2026)
MIN_KO_SALES = 30
PRICE_THRESHOLD = 300_000


def _ols(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, float]:
    Xv, yv = X.to_numpy(float), y.to_numpy(float)
    beta, *_ = np.linalg.lstsq(Xv, yv, rcond=None)
    resid = yv - Xv @ beta
    sigma2 = resid @ resid / (len(yv) - Xv.shape[1])
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(Xv.T @ Xv)))
    r2 = 1 - resid.var() / yv.var()
    return pd.DataFrame({"b": beta, "se": se}, index=X.columns), float(r2)


def hedonic(sales: pd.DataFrame) -> dict:
    """log(EUR/m2) on quarter and cadastral-municipality effects plus apartment attributes.

    Effects are "all else equal" premiums (exp(b) - 1) with 95% intervals. They are
    associations, not causal effects; a parking space's premium also contains the
    price of the parking space itself, which is part of the deal price.
    """
    d = sales.assign(
        era=pd.cut(sales["leto_izgradnje"], ERA_BINS, labels=ERA_LABELS),
        la=np.log(sales["povrsina"]) - np.log(sales["povrsina"]).mean(),
    )
    quarter = pd.get_dummies(d["cetrtletje"], prefix="q", drop_first=True, dtype=float)
    ko = pd.get_dummies(d["ko"], prefix="ko", drop_first=True, dtype=float)
    attrs = pd.concat([
        pd.get_dummies(d["era"], prefix="era", dtype=float).drop(columns=f"era_{ERA_REFERENCE}"),
        pd.get_dummies(d["lega"], prefix="lega", dtype=float).drop(columns="lega_nadstropje"),
        pd.DataFrame({
            "la": d["la"], "la2": d["la"] ** 2,
            "parking": d["n_parking"].gt(0) * 1.0, "garage": d["n_garaza"].gt(0) * 1.0,
            "storage": d["n_shramb"].gt(0) * 1.0, "new_build": d["novogradnja"] * 1.0,
            "land": d["ima_zemljisce"] * 1.0,
        }, index=d.index),
    ], axis=1)
    const = pd.DataFrame({"const": 1.0}, index=d.index)
    y = np.log(d["cena_m2"])

    coef, r2_all = _ols(pd.concat([const, quarter, ko, attrs], axis=1), y)
    _, r2_time = _ols(pd.concat([const, quarter], axis=1), y)
    _, r2_time_ko = _ols(pd.concat([const, quarter, ko], axis=1), y)

    def effect(name: str, group: str, key: str) -> dict:
        b, se = coef.loc[name, "b"], coef.loc[name, "se"]
        return {"group": group, "key": key, "effect": float(np.exp(b) - 1),
                "lo": float(np.exp(b - 1.96 * se) - 1), "hi": float(np.exp(b + 1.96 * se) - 1)}

    effects = [effect(c, "extras", c) for c in ("parking", "garage", "storage", "new_build")]
    effects += [effect(f"lega_{k}", "position", k) for k in ("pritličje", "mansarda", "klet")]
    effects += [effect(f"era_{e}", "era", e) for e in ERA_LABELS if e != ERA_REFERENCE]

    resid_q = np.quantile(y - pd.concat([const, quarter, ko, attrs], axis=1).to_numpy(float) @ coef["b"].to_numpy(), [0.25, 0.75])
    return {
        "effects": effects,
        "eraReference": ERA_REFERENCE,
        "eraCounts": {str(k): int(v) for k, v in d["era"].value_counts().sort_index().items()},
        "n": int(len(d)),
        "variance": {"time": r2_time, "location": r2_time_ko - r2_time, "apartment": r2_all - r2_time_ko,
                     "unexplained": 1 - r2_all},
        "residualIqr": [float(np.exp(q) - 1) for q in resid_q],
    }


def run() -> dict:
    market, review = load()
    sales = pd.concat([market, review])
    # last month with a meaningful number of sales (a stray early-October 2026 sale does not make October count)
    latest = sales[sales["leto"] == sales["leto"].max()]["datum"].dt.month.value_counts()
    last_month = int(latest[latest >= 30].index.max())

    months = {y: (last_month if y == sales["leto"].max() else 12) for y in sorted(sales["leto"].unique())}
    per_year = sales.groupby("leto").agg(
        n=("cena", "size"),
        median_price=("cena", "median"),
        over_threshold=("cena", lambda s: (s > PRICE_THRESHOLD).mean()),
        new_build_share=("novogradnja", "mean"),
    )
    years = [{"year": int(y), "perMonth": float(r["n"] / months[y]), "n": int(r["n"]), "months": months[y],
              "medianPrice": float(r["median_price"]), "overThreshold": float(r["over_threshold"]),
              "newBuildShare": float(r["new_build_share"])} for y, r in per_year.iterrows()]

    resale = sales[~sales["novogradnja"]]

    def period_median(df: pd.DataFrame, by: str, years_range: tuple[int, int]) -> pd.DataFrame:
        s = df[df["leto"].between(*years_range)]
        return s.groupby(by, observed=True)["cena_m2"].agg(n="size", median="median")

    ko = period_median(resale, "ko", EARLY).merge(period_median(resale, "ko", LATE), left_index=True, right_index=True, suffixes=("_e", "_l"))
    ko = ko[(ko["n_e"] >= MIN_KO_SALES) & (ko["n_l"] >= MIN_KO_SALES)]
    ko["growth"] = ko["median_l"] / ko["median_e"] - 1
    ko["tier"] = pd.qcut(ko["median_e"], 3, labels=["cheapest", "middle", "priciest"])
    tiers = [{"key": str(t), "growth": float(g["growth"].median()), "n": int(len(g))}
             for t, g in ko.groupby("tier", observed=True)]

    sized = resale.assign(size=pd.cut(resale["povrsina"], SIZE_BINS, labels=SIZE_LABELS, right=False))
    size = period_median(sized, "size", EARLY).merge(period_median(sized, "size", LATE), left_index=True, right_index=True, suffixes=("_e", "_l"))
    size_growth = [{"bin": str(b), "growth": float(r["median_l"] / r["median_e"] - 1)} for b, r in size.iterrows()]

    out = {
        "years": years,
        "lastMonth": last_month,
        "priceThreshold": PRICE_THRESHOLD,
        "convergence": {
            "tiers": tiers,
            "correlation": float(ko["median_e"].corr(ko["growth"])),
            "spreadEarly": float(ko["median_e"].max() / ko["median_e"].min()),
            "spreadLate": float(ko["median_l"].max() / ko["median_l"].min()),
        },
        "sizeGrowth": size_growth,
        "hedonic": hedonic(sales),
    }
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "insights.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return out
