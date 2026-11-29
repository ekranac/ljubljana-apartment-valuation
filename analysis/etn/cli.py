"""Command line entry point: `uv run etn <step>`."""

import argparse

from . import config as C
from . import eda, export, insights, validate
from .clean import clean
from .load import load_raw


def run_clean() -> None:
    tables = load_raw()
    market, review, log = clean(tables)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    market.to_parquet(C.PROCESSED_DIR / "stanovanja_mol.parquet")
    review.to_parquet(C.PROCESSED_DIR / "stanovanja_mol_v_preverjanju.parquet")
    log.to_csv(C.REPORTS_DIR / "cleaning_log.csv", index=False)
    (C.REPORTS_DIR / "cleaning_log.md").write_text(log.to_markdown(index=False) + "\n")

    print(log[["korak", "korak_ime", "poslov_pred", "poslov_po", "izloceno", "izloceno_pct",
               "izloceno_novogradenj"]].to_string(index=False))
    print(f"\nTržni posli: {len(market)} | v preverjanju: {len(review)}")


def run_eda() -> None:
    r = eda.run()
    q = r["q"]
    print(q[["n", "mediana", "n_trzni", "mediana_trzni"]].round(0).to_string())
    ko = r["ko"]
    print("\n" + ko[ko["zanesljivo"]].round(3).to_string())
    print(f"\nNeprimerljive KO (premalo prodaj): {(~ko['zanesljivo']).sum()}")
    print("\n" + r["area"].round(3).to_string())
    print(f"\nElasticnost cene na povrsino: {r['elasticity']:.3f}")
    print(f"Najdrazja: {r['najdrazja']} | najhitreje drazila: {r['najhitrejsa']}")


def run_model() -> None:
    import json
    import pandas as pd
    pd.set_option("display.width", 200)
    r = validate.run()
    t = r["table"].copy()
    for c in ["MAPE", "MdAPE", "znotraj_10pct", "znotraj_20pct", "pristranskost"]:
        t[c] = (t[c] * 100).round(1)
    t["RMSE_eur"] = t["RMSE_eur"].round(0)
    print(t.to_string(index=False))
    s = r["segments"].copy()
    for c in s.columns:
        if c not in ("n", "RMSE_eur"):
            s[c] = (s[c] * 100).round(1)
    print("\n" + s.drop(columns=["RMSE_eur"]).to_string())
    print("\n" + json.dumps(r["summary"], indent=2, ensure_ascii=False, default=float))


def run_export() -> None:
    r = export.run()
    print(f"Parity JS/Python: {r['parity']}")
    print(f"Indeks ({r['ref_quarter']}): {r['index_now']:.0f} | {r['path']} ({r['size_kb']} KB)")


def run_insights() -> None:
    import json
    print(json.dumps(insights.run(), indent=2, ensure_ascii=False))


STEPS = {"clean": run_clean, "eda": run_eda, "insights": run_insights, "model": run_model, "export": run_export}


def main() -> None:
    parser = argparse.ArgumentParser(prog="etn")
    parser.add_argument("step", choices=[*STEPS, "all"])
    args = parser.parse_args()
    for name, fn in STEPS.items():
        if args.step in (name, "all"):
            fn()


if __name__ == "__main__":
    main()
