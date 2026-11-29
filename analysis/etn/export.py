"""Train the production model on all verified sales and build a self-contained index.html.

The page needs no server and no internet: model trees, KO list, price index and
figures are inlined. A parity test runs the page's JavaScript predictor in Node and
fails the build if it does not reproduce the Python/LightGBM predictions.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .eda import _ko_name
from .features import RARE_KO_MIN, add_index, load, nowcast
from .models import LGBM
from .price_index import MIN_SALES_PER_QUARTER, hedonic_index
from .validate import ALPHA

WEB_DIR = Path(__file__).parent / "web"
KO_ALIASES = {"UDMAT": "Vodmat"}  # cadastral name vs. the name people use
LEGA_CHOICES = ["nadstropje", "pritličje", "mansarda", "klet"]
MISSING = {"None": 0, "Zero": 1, "NaN": 2}


# --- model -> compact JSON ------------------------------------------------------

def _compact(node: dict):
    if "leaf_value" in node:
        return node["leaf_value"]
    if node["decision_type"] == "==":
        thr = [int(c) for c in str(node["threshold"]).split("||")]
    elif node["decision_type"] == "<=":
        thr = node["threshold"]
    else:
        raise ValueError(f"Unsupported split {node['decision_type']}")
    return [node["split_feature"], thr, bool(node["default_left"]), MISSING[node["missing_type"]],
            _compact(node["left_child"]), _compact(node["right_child"])]


def _trees(model: LGBM) -> list:
    dump = model.model.booster_.dump_model()
    assert dump["feature_names"] == model.features()
    return [_compact(t["tree_structure"]) for t in dump["tree_info"]]


def _vectors(model: LGBM, df: pd.DataFrame) -> list[list]:
    x = model._frame(df).copy()
    for c in ("ko", "lega"):
        x[c] = x[c].cat.codes.astype(float).where(x[c].notna(), np.nan)
    return [[None if pd.isna(v) else float(v) for v in row] for row in x.to_numpy()]


# --- build ---------------------------------------------------------------------------

def build_model() -> tuple[dict, dict]:
    market_raw, review_raw = load()
    everything = pd.concat([market_raw, review_raw])
    summary = json.loads((C.REPORTS_DIR / "validacija_povzetek.json").read_text())
    n_est = int(summary["n_estimators"])
    margin = float(summary["intervals"]["cqr_margin"])

    index = hedonic_index(market_raw, everything)
    train = add_index(market_raw, index)
    point = LGBM(True, n_est).fit(train)
    lo = LGBM(True, n_est, "quantile", ALPHA / 2).fit(train)
    hi = LGBM(True, n_est, "quantile", 1 - ALPHA / 2).fit(train)

    ref_q = everything["datum"].max().to_period("Q")
    index_now = float(nowcast(index, pd.Series([ref_q]))[0])
    # quarters whose index rests on enough sales, for the "value over time" view on the page
    sales_per_q = everything["datum"].dt.to_period("Q").value_counts()
    index_history = [{"q": f"{q.year} Q{q.quarter}", "idx": float(v)} for q, v in index.items()
                     if sales_per_q.get(q, 0) >= MIN_SALES_PER_QUARTER and q < ref_q]
    counts = train["ko"].value_counts()
    ko = {}
    for code, name in enumerate(point.ko_categories):
        c = point.centroids.loc[name]
        ko[name] = {
            "code": code,
            "label": _ko_name(name) + (f" ({KO_ALIASES[name]})" if name in KO_ALIASES else ""),
            "count": int(counts.get(name, 0)),  # verified sales the model learned from
            "e": float(c["ko_e"]), "n": float(c["ko_n"]),  # centroid, D96/TM
        }

    seg = pd.read_csv(C.REPORTS_DIR / "validacija_segmenti.csv", index_col=0)
    recent = everything[everything["leto"] >= ref_q.year - 2]
    model = {
        "features": point.features(),
        "ko": ko,
        "lega": point.lega_categories,
        "legaChoices": [l for l in LEGA_CHOICES if l in point.lega_categories],
        "refYear": int(ref_q.year),
        "refQuarter": f"{ref_q.year} Q{ref_q.quarter}",
        "indexNow": index_now,
        "indexHistory": index_history,
        "cqrMargin": margin,
        "rareKoMin": RARE_KO_MIN,
        "luxuryThreshold": float(recent["cena"].quantile(0.9)),
        "segments": {  # typical error (MdAPE) quoted in the warnings
            "rareKo": float(seg.loc["Redke KO (< 30 učnih prodaj)", "MdAPE"]),
            "large": float(seg.loc["Velika (> 100 m²)", "MdAPE"]),
            "luxury": float(seg.loc["Zgornjih 10 % po napovedani ceni", "MdAPE"]),
            "largeCov": float(seg.loc["Velika (> 100 m²)", "pokritost_cqr"]),
            "luxuryCov": float(seg.loc["Zgornjih 10 % po napovedani ceni", "pokritost_cqr"]),
            "old": float(seg.loc["Stavbe starejše od 100 let", "MdAPE"]),
        },
        "trees": {"point": _trees(point), "lo": _trees(lo), "hi": _trees(hi)},
    }
    fitted = {"point": point, "lo": lo, "hi": hi, "train": train, "review": add_index(review_raw, index),
              "summary": summary, "seg": seg, "n_market": len(market_raw), "n_review": len(review_raw)}
    return model, fitted


def parity_check(model: dict, fitted: dict) -> dict:
    point, lo, hi = fitted["point"], fitted["lo"], fitted["hi"]
    sample = pd.concat([fitted["train"].sample(300, random_state=1),
                       fitted["review"].sample(300, random_state=1)])
    sample = sample[sample["ko"].isin(point.ko_categories)]
    cases = {
        "vectors": _vectors(point, sample),
        "expected": {k: m._predict_rel(sample).tolist() for k, m in (("point", point), ("lo", lo), ("hi", hi))},
        "inputs": [],
    }
    ref_year, log_idx = model["refYear"], np.log(model["indexNow"])
    for _, r in sample.head(60).iterrows():
        leto = int(r["leto_izgradnje"])
        inp = {"ko": r["ko"], "povrsina": float(r["povrsina"]), "letoIzgradnje": leto,
               "lega": r["lega"] if r["lega"] in model["lega"] else "nadstropje",
               "parking": bool(r["n_parking"] > 0), "garaza": bool(r["n_garaza"] > 0),
               "novogradnja": bool(r["novogradnja"])}
        row = pd.DataFrame([{
            "ko": inp["ko"], "lega": inp["lega"], "povrsina": inp["povrsina"],
            "starost": max(0, ref_year - leto), "n_parking": int(inp["parking"]),
            "n_garaza": int(inp["garaza"]), "n_shramb": 0, "novogradnja": inp["novogradnja"],
            "ima_zemljisce": False,
        }])
        rel = point._predict_rel(row)[0]
        q_lo = min(lo._predict_rel(row)[0] - model["cqrMargin"], rel)
        q_hi = max(hi._predict_rel(row)[0] + model["cqrMargin"], rel)
        price = lambda v: float(np.exp(v + log_idx) * inp["povrsina"])  # noqa: E731
        cases["inputs"].append({"input": inp, "price": price(rel), "lo": price(q_lo), "hi": price(q_hi)})

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cases_path = C.PROCESSED_DIR / "parity_cases.json"
    cases_path.write_text(json.dumps(cases))
    out = subprocess.run(["node", str(WEB_DIR / "parity_test.js"), str(C.MODEL_DIR / "model.json"),
                          str(cases_path)], capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"JS/Python parity test failed: {out.stdout} {out.stderr}")
    return json.loads(out.stdout)


MODEL_KEYS = {"Baseline (mediana KO)": "baseline", "Linearna regresija": "linear", "LightGBM": "lgbm"}
SEGMENT_KEYS = [  # (row in validacija_segmenti.csv, key the page translates)
    ("Rabljena stanovanja", "resale"),
    ("35–100 m²", "mid"),
    ("Pogoste KO (≥ 30 učnih prodaj)", "common"),
    ("Garsonjere (< 35 m²)", "studio"),
    ("Novogradnje", "newBuild"),
    ("Velika (> 100 m²)", "large"),
    ("Zgornjih 10 % po napovedani ceni", "luxury"),
    ("Stavbe starejše od 100 let", "old"),
    ("Redke KO (< 30 učnih prodaj)", "rareKo"),
]


def build_report(model: dict, fitted: dict) -> dict:
    """Raw numbers for the page; the page formats them per language."""
    s, seg = fitted["summary"], fitted["seg"]
    table = pd.read_csv(C.REPORTS_DIR / "validacija_modeli.csv")
    table = table[table["testni_nabor"] == "Test 2024–2025"]
    log = pd.read_csv(C.REPORTS_DIR / "cleaning_log.csv")
    t = table.set_index(["model", "razlicica"])
    best, noidx = t.loc[("LightGBM", "z indeksom")], t.loc[("LightGBM", "brez indeksa")]
    c26, rnd = s["check_2026"], s["random_split_lgbm_brez_indeksa"]

    models = []
    for name, key in MODEL_KEYS.items():
        no, yes = t.loc[(name, "brez indeksa")], t.loc[(name, "z indeksom")]
        models.append({"key": key,
                       "no": {"mdape": no["MdAPE"], "bias": no["pristranskost"]},
                       "yes": {"mdape": yes["MdAPE"], "bias": yes["pristranskost"], "w20": yes["znotraj_20pct"]}})
    segments = []
    for row, key in SEGMENT_KEYS:
        r = seg.loc[row]
        weak = bool(r["MdAPE"] > 0.11 or r["pokritost_cqr"] < 0.78 or key == "newBuild")
        segments.append({"key": key, "n": int(r["n"]), "mdape": r["MdAPE"], "cov": r["pokritost_cqr"], "weak": weak})

    charts = _chart_data(log)
    q = pd.read_csv(C.REPORTS_DIR / "eda_cetrtletja.csv", index_col=0)
    area = pd.read_csv(C.REPORTS_DIR / "eda_povrsina.csv", index_col=0)
    report = {
        "nRaw": int(log.iloc[0]["poslov_pred"]), "nMarket": fitted["n_market"], "nReview": fitted["n_review"],
        "nTrain": s["n_train"], "nTest": s["n_test"], "n2026": c26["n"], "refQuarter": model["refQuarter"],
        "mdape": best["MdAPE"], "mape": best["MAPE"], "w20": best["znotraj_20pct"],
        "covTest": seg.loc["Vse", "pokritost_cqr"], "cov2026": c26["pokritost_cqr"],
        "halfWidth": (np.exp(s["intervals"]["split_hi"]) - np.exp(s["intervals"]["split_lo"])) / 2,
        "mdape2026": c26["MdAPE"], "bias2026": c26["pristranskost"],
        "rndMdape": rnd["MdAPE"], "rndBias": rnd["pristranskost"],
        "noidxMdape": noidx["MdAPE"], "noidxBias": noidx["pristranskost"],
        "rmseTop10": s["rmse_delez_top10"], "rmseEur": best["RMSE_eur"], "nTrees": s["n_estimators"],
        "models": models, "segments": segments, "charts": charts,
        "qFirst": q["mediana"].iloc[0], "qLast": q["mediana"].iloc[-2],  # last complete quarter
        "areaSmall": area["rel_mediana"].iloc[0] - 1, "areaLarge": area["rel_mediana"].iloc[-1] - 1,
    }
    return json.loads(json.dumps(report, default=float))


FUNNEL_STEPS = [  # (step name in cleaning_log.csv, key the page translates)
    ("Vsi kupoprodajni posli", "all"),
    ("Obdobje 2018–2026", "period"),
    ("MOL", "ljubljana"),
    ("Prosti trg", "openMarket"),
    ("Tržnost", "marketPrice"),
    ("Natanko eno stanovanje", "oneApartment"),
    ("Cena/m² – robustni osamelci", "quality"),
    ("Tržnost 5 → ločen nabor", "verified"),
]


def _chart_data(log: pd.DataFrame) -> dict:
    """Raw series for the CSS charts on the page."""
    q = pd.read_csv(C.REPORTS_DIR / "eda_cetrtletja.csv", index_col=0)
    ko = pd.read_csv(C.REPORTS_DIR / "eda_katastrske_obcine.csv", index_col=0)
    area = pd.read_csv(C.REPORTS_DIR / "eda_povrsina.csv", index_col=0)
    eda_summary = json.loads((C.REPORTS_DIR / "eda_povzetek.json").read_text())

    quarters = [{
        "q": f"{k[:4]} Q{k[-1]}", "med": float(r["mediana"]), "p25": float(r["p25"]), "p75": float(r["p75"]),
        "n": int(r["n"]), "verifiedShare": float(r["n_trzni"] / r["n"]) if pd.notna(r["n_trzni"]) else 0.0,
    } for k, r in q.iterrows()]
    quarters[-1]["incomplete"] = True  # reporting lag

    reliable = ko[ko["zanesljivo"]].sort_values("mediana_late", ascending=False)
    kos = [{"label": _ko_name(k) + (f" ({KO_ALIASES[k]})" if k in KO_ALIASES else ""),
            "med": float(r["mediana_late"]), "growth": float(r["rast"]), "fastest": k == eda_summary["fastest_ko"]}
           for k, r in reliable.iterrows()]

    by_step = log.set_index("korak_ime")["poslov_po"]
    funnel = [{"key": key, "n": int(by_step[name])} for name, key in FUNNEL_STEPS]

    return {
        "quarters": quarters,
        "ko": kos, "koTotal": int(len(ko)),
        "area": [{"bin": b, "rel": float(r["rel_mediana"] - 1), "n": int(r["n"])} for b, r in area.iterrows()],
        "elasticity": eda_summary["elasticity"],
        "udmatShare": eda_summary["udmat_new_build_share"],
        "funnel": funnel,
        "insights": json.loads((C.REPORTS_DIR / "insights.json").read_text()),
    }


def _inline_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")


def build_page(model: dict, fitted: dict) -> str:
    html = (WEB_DIR / "template.html").read_text()
    values = {
        "PREDICT_JS": (WEB_DIR / "predict.js").read_text(),
        "MODEL_JSON": _inline_json(model),
        "REPORT_JSON": _inline_json(build_report(model, fitted)),
    }
    for k, v in values.items():
        if "{{" + k + "}}" not in html:
            raise ValueError(f"Template is missing {{{{{k}}}}}")
        html = html.replace("{{" + k + "}}", v)
    return html


def run() -> dict:
    model, fitted = build_model()
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (C.MODEL_DIR / "model.json").write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
    parity = parity_check(model, fitted)
    html = build_page(model, fitted)
    out = C.ROOT / "index.html"
    out.write_text(html)
    return {"parity": parity, "path": out, "size_kb": len(html.encode()) // 1024,
            "index_now": model["indexNow"], "ref_quarter": model["refQuarter"]}
