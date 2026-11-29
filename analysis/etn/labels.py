"""English labels for the Slovenian column names and values used in the pipeline.

The pipeline and the files in reports/ keep the original Slovenian names (they follow
the ETN source data). Use `en()` to show any of those tables in English.
"""

import pandas as pd

COLUMNS = {
    # cleaning log
    "korak": "step",
    "korak_ime": "step_name",
    "utemeljitev": "reason",
    "poslov_pred": "deals_before",
    "poslov_po": "deals_after",
    "izloceno": "removed",
    "izloceno_pct": "removed_pct",
    "izloceno_novogradenj": "removed_new_builds",
    # cleaned sales
    "datum": "date",
    "leto": "year",
    "cetrtletje": "quarter",
    "ko_sifra": "ko_code",
    "ko": "cadastral_municipality",
    "povrsina": "area_m2",
    "uporabna_povrsina": "usable_area_m2",
    "cena": "price_eur",
    "cena_m2": "price_per_m2",
    "leto_izgradnje": "year_built",
    "starost": "age_years",
    "lega": "position",
    "nadstropje": "floor",
    "st_sob": "rooms",
    "novogradnja": "new_build",
    "ddv": "vat_included",
    "n_parking": "n_parking",
    "n_garaza": "n_garages",
    "n_shramb": "n_storage",
    "ima_zemljisce": "has_land",
    "trznost": "market_code",
    "id_posla": "deal_id",
    # EDA tables
    "mediana": "median_eur_m2",
    "n_trzni": "n_verified",
    "mediana_trzni": "median_verified",
    "p25_trzni": "p25_verified",
    "p75_trzni": "p75_verified",
    "n_late": "n_2024_26",
    "mediana_late": "median_2024_26",
    "n_early": "n_2018_19",
    "mediana_early": "median_2018_19",
    "rast": "growth",
    "zanesljivo": "enough_sales",
    "rel_mediana": "relative_median",
    "cena_mediana": "median_price_eur",
    "razred": "size_class",
    # validation tables
    "razlicica": "variant",
    "testni_nabor": "test_set",
    "znotraj_10pct": "within_10pct",
    "znotraj_20pct": "within_20pct",
    "pristranskost": "bias",
    "pokritost_split": "coverage_split",
    "sirina_split": "width_split",
    "pokritost_cqr": "coverage_cqr",
    "sirina_cqr": "width_cqr",
}

STEPS = {  # step_name -> (English name, English reason)
    "Vsi kupoprodajni posli": ("All sales", "All ETN sales exports (whole of Slovenia, every file)"),
    "Obdobje 2018–2026": ("Period 2018–2026", "Contract signed from 1 Jan 2018 up to the latest export (file year ≠ signing year)"),
    "MOL": ("Ljubljana", "Every building part and land parcel of the deal is in the Municipality of Ljubljana"),
    "Prosti trg": ("Open market", "Sold on the open market (no auctions, related parties or leasing)"),
    "Tržnost": ("Market price", "Keep market deals (codes 1, 2) and deals under review (5, separate set); drop 3 and 4"),
    "Natanko eno stanovanje": ("Exactly one apartment", "Deals with no apartment or several apartments (the price cannot be split)"),
    "Samo pritikline": ("Accessories only", "Besides the apartment only parking, garages and storage (no offices, houses …)"),
    "Samo pripadajoče zemljišče": ("Appurtenant land only", "Land only of type 5 (appurtenant) or 6 (share of an access road/parking); no building plots, farmland …"),
    "Cel delež": ("Whole share", "The whole apartment (1/1) is sold, not a co-ownership share"),
    "Cena prisotna": ("Price present", "Contract price is given and > 0"),
    "Površina": ("Floor area", "Registered floor area between 15 and 400 m²"),
    "Uporabna površina": ("Usable area", "Usable area ≥ 60% of registered area (otherwise terraces/atriums are counted and price/m² is not comparable); missing values kept"),
    "Leto izgradnje": ("Year built", "Between 1500 and signing year + 3 (pre-sales)"),
    "Cena/m² – trde meje": ("Price/m² bounds", "Price/m² between €500 and €15,000 (entry errors such as €1)"),
    "Cena/m² – robustni osamelci": ("Price/m² outliers", "|robust z| of log(price/m²) within the signing year ≤ 4"),
    "Tržnost 5 → ločen nabor": ("Under review → separate set", "Deals under GURS review (mostly 2025–2026) go to a separate set for sensitivity checks"),
}

VALUES = {
    "variant": {"brez indeksa": "without index", "z indeksom": "with index"},
    "model": {"Baseline (mediana KO)": "Baseline (KO median)", "Linearna regresija": "Linear regression", "LightGBM": "LightGBM"},
    "test_set": {"Test 2024–2025": "Test 2024–2025", "Test 2024–2025 + v preverjanju": "Test 2024–2025 + under review"},
    "position": {"nadstropje": "upper floor", "pritličje": "ground floor", "mansarda": "attic", "klet": "basement",
                 "drugo": "other", "neznano": "unknown"},
}

SEGMENTS = {
    "Vse": "All",
    "Rabljena stanovanja": "Resale apartments",
    "Novogradnje": "New builds",
    "Garsonjere (< 35 m²)": "Studios (< 35 m²)",
    "35–100 m²": "35–100 m²",
    "Velika (> 100 m²)": "Large (> 100 m²)",
    "Pogoste KO (≥ 30 učnih prodaj)": "Common KO (≥ 30 training sales)",
    "Redke KO (< 30 učnih prodaj)": "Rare KO (< 30 training sales)",
    "Zgornjih 10 % po napovedani ceni": "Top 10% by predicted price",
    "Zgornjih 10 % po dejanski ceni": "Top 10% by actual price",
    "Pritličje": "Ground floor",
    "Mansarda / klet / drugo": "Attic / basement / other",
    "Stavbe starejše od 100 let": "Buildings over 100 years old",
    "Leto 2024": "Year 2024",
    "Leto 2025": "Year 2025",
}


def en(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a pipeline table with English column names and values."""
    out = df.copy()
    if "korak_ime" in out:
        out["utemeljitev"] = out["korak_ime"].map(lambda s: STEPS.get(s, (s, None))[1]).fillna(out.get("utemeljitev"))
        out["korak_ime"] = out["korak_ime"].map(lambda s: STEPS.get(s, (s, None))[0])
    out = out.rename(columns=COLUMNS)
    for col, mapping in VALUES.items():
        if col in out:
            out[col] = out[col].map(lambda v, m=mapping: m.get(v, v))
    if out.index.name in COLUMNS:
        out.index.name = COLUMNS[out.index.name]
    if out.index.isin(list(SEGMENTS)).any():
        out.index = out.index.map(lambda v: SEGMENTS.get(v, v))
        out.index.name = "segment"
    return out
