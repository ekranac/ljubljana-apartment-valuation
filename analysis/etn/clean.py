"""Turn raw ETN tables into one row per apartment sale in MOL, logging every step.

Unit of the pipeline is a deal (ID_POSLA). One deal can contain several building
parts (apartment, garage, parking, storage) and land parcels, but it has only one
price: POGODBENA_CENA_DELA_STAVBE is filled for <1 % of apartments, so the price
cannot be split between parts. We therefore keep deals with exactly one apartment
plus only accessory parts, and expose the accessories as features.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class CleaningLog:
    rows: list[dict] = field(default_factory=list)

    def step(self, name: str, reason: str, before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
        removed = before.loc[~before.index.isin(after.index)]
        self.rows.append({
            "korak": len(self.rows),
            "korak_ime": name,
            "utemeljitev": reason,
            "poslov_pred": len(before),
            "poslov_po": len(after),
            "izloceno": len(removed),
            "izloceno_pct": round(100 * len(removed) / max(len(before), 1), 1),
            "izloceno_novogradenj": int(removed["novogradnja"].sum()) if "novogradnja" in removed else 0,
        })
        return after

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def _parts_summary(parts: pd.DataFrame, land: pd.DataFrame) -> pd.DataFrame:
    vrsta = parts["VRSTA_DELA_STAVBE"]
    p = parts.assign(
        is_apt=vrsta.eq(C.APARTMENT),
        is_parking=vrsta.eq(C.PARKING),
        is_garage=vrsta.eq(C.GARAGE),
        is_storage=vrsta.eq(C.STORAGE),
        is_other=~vrsta.isin(C.ACCESSORY_TYPES | {C.APARTMENT}),
        in_mol=parts["OBCINA"].eq(C.MUNICIPALITY),
        novo=parts["NOVOGRADNJA"].eq(1),
    )
    s = p.groupby("ID_POSLA").agg(
        n_parts=("VRSTA_DELA_STAVBE", "size"),
        n_apt=("is_apt", "sum"),
        n_parking=("is_parking", "sum"),
        n_garage=("is_garage", "sum"),
        n_storage=("is_storage", "sum"),
        n_other=("is_other", "sum"),
        parts_all_mol=("in_mol", "all"),
        parts_any_mol=("in_mol", "any"),
        part_novo=("novo", "any"),
    )
    l = land.assign(
        in_mol=land["OBCINA"].eq(C.MUNICIPALITY),
        non_appurtenant=~land["VRSTA_ZEMLJISCA"].isin(C.ALLOWED_LAND_TYPES),
    ).groupby("ID_POSLA").agg(
        n_land=("VRSTA_ZEMLJISCA", "size"),
        land_all_mol=("in_mol", "all"),
        n_land_other=("non_appurtenant", "sum"),
    )
    s = s.join(l, how="left")
    s["n_land"] = s["n_land"].fillna(0).astype(int)
    s["n_land_other"] = s["n_land_other"].fillna(0).astype(int)
    s["land_all_mol"] = s["land_all_mol"].fillna(True).astype(bool)
    return s


def _apartment_rows(parts: pd.DataFrame) -> pd.DataFrame:
    apt = parts[parts["VRSTA_DELA_STAVBE"].eq(C.APARTMENT)]
    apt = apt[~apt["ID_POSLA"].duplicated(keep=False)]  # only deals with a single apartment
    cols = {
        "SIFRA_KO": "ko_sifra", "IME_KO": "ko",
        "POVRSINA_DELA_STAVBE": "povrsina", "UPORABNA_POVRSINA": "uporabna_povrsina",
        "LETO_IZGRADNJE_DELA_STAVBE": "leto_izgradnje", "LEGA_DELA_STAVBE_V_STAVBI": "lega",
        "NADSTROPJE_DELA_STAVBE": "nadstropje", "STEVILO_SOB": "st_sob",
        "PRODANI_DELEZ_DELA_STAVBE": "delez", "STAVBA_JE_DOKONCANA": "dokoncana",
        "E_CENTROID": "e", "N_CENTROID": "n",
    }
    return apt.set_index("ID_POSLA")[list(cols)].rename(columns=cols)


def _robust_z(x: pd.Series) -> pd.Series:
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    return (x - med) / mad if mad > 0 else x * 0.0


def clean(tables: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (market_sales, under_review_sales, cleaning_log)."""
    posli, parts, land = tables["posli"], tables["delistavb"], tables["zemljisca"]
    log = CleaningLog()

    df = posli.set_index("ID_POSLA")
    if not df.index.is_unique:
        raise ValueError("ID_POSLA is not unique across yearly files")
    df = df.assign(
        datum=pd.to_datetime(df["DATUM_SKLENITVE_POGODBE"], format="%d.%m.%Y", errors="coerce"),
        cena=pd.to_numeric(df["POGODBENA_CENA_ODSKODNINA"], errors="coerce"),
        ddv=df["VKLJUCENOST_DDV"].eq(1),
        trznost=df["TRZNOST_POSLA"],
    )
    df = df.join(_parts_summary(parts, land), how="left").join(_apartment_rows(parts), how="left")
    # Novogradnja: the ETN flag is filled almost only when the seller charged VAT
    # (first sale of a new building by a company), so combine both signals.
    df["novogradnja"] = df["part_novo"].fillna(False).astype(bool) | df["ddv"]
    df = df[["datum", "cena", "ddv", "trznost", "VRSTA_KUPOPRODAJNEGA_POSLA", "novogradnja",
             "n_parts", "n_apt", "n_parking", "n_garage", "n_storage", "n_other",
             "parts_all_mol", "parts_any_mol", "n_land", "n_land_other", "land_all_mol",
             *_apartment_rows(parts.head(0)).columns]]

    log.step("Vsi kupoprodajni posli", "Vsi izvozi ETN KPP (cela Slovenija, vse datoteke)", df, df)

    df = log.step("Obdobje 2018–2026",
                  "Datum sklenitve pogodbe od 1. 1. 2018 do zadnjega izvoza (leto datoteke ≠ leto sklenitve)",
                  df, df[df["datum"].between(C.PERIOD_START, C.PERIOD_END)])

    df = log.step("MOL",
                  "Vsi deli stavb in zemljišča posla ležijo v občini Ljubljana",
                  df, df[df["parts_all_mol"].fillna(False).astype(bool) & df["land_all_mol"]])

    df = log.step("Prosti trg",
                  "Vrsta posla = prodaja na prostem trgu (brez dražb, povezanih oseb, lizinga)",
                  df, df[df["VRSTA_KUPOPRODAJNEGA_POSLA"].eq(C.SALE_TYPE_OPEN_MARKET)])

    df = log.step("Tržnost",
                  "Obdrži tržne posle (1, 2) in posle v preverjanju (5, ločen nabor); izloči 3 in 4",
                  df, df[df["trznost"].isin(C.MARKET_CODES | {C.UNDER_REVIEW_CODE})])

    df = log.step("Natanko eno stanovanje",
                  "Posli brez stanovanja ali z več stanovanji (cene ni mogoče razdeliti)",
                  df, df[df["n_apt"].eq(1)])

    df = log.step("Samo pritikline",
                  "Poleg stanovanja le parkirna mesta, garaže, shrambe (ne poslovni prostori, hiše …)",
                  df, df[df["n_other"].eq(0)])

    df = log.step("Samo pripadajoče zemljišče",
                  "Zemljišča le vrste 5 (pripadajoče) ali 6 (delež dovoza/parkirišča); ne stavbna, kmetijska …",
                  df, df[df["n_land_other"].eq(0)])

    df = log.step("Cel delež",
                  "Prodan celoten delež stanovanja (1/1), ne solastniški delež",
                  df, df[df["delez"].astype(str).str.strip().isin(C.WHOLE_SHARE)])

    df = log.step("Cena prisotna",
                  "Pogodbena cena je podana in > 0",
                  df, df[df["cena"].gt(0)])

    df = log.step("Površina",
                  f"Površina dela stavbe med {C.AREA_MIN:.0f} in {C.AREA_MAX:.0f} m²",
                  df, df[df["povrsina"].between(C.AREA_MIN, C.AREA_MAX)])

    ratio = df["uporabna_povrsina"] / df["povrsina"]
    usable_ok = ~(df["uporabna_povrsina"].gt(0) & ratio.lt(C.USABLE_AREA_MIN_RATIO))
    df = log.step("Uporabna površina",
                  f"Uporabna površina ≥ {C.USABLE_AREA_MIN_RATIO:.0%} površine dela stavbe "
                  "(sicer so vštete terase/atriji in cena/m² ni primerljiva); manjkajoča ostane",
                  df, df[usable_ok])

    year_ok = df["leto_izgradnje"].between(C.BUILD_YEAR_MIN, df["datum"].dt.year + C.BUILD_YEAR_MAX_AHEAD)
    df = log.step("Leto izgradnje",
                  f"Med {C.BUILD_YEAR_MIN} in letom sklenitve + {C.BUILD_YEAR_MAX_AHEAD} (predprodaja)",
                  df, df[year_ok])

    df = df.assign(cena_m2=df["cena"] / df["povrsina"])
    df = log.step("Cena/m² – trde meje",
                  f"Cena/m² med {C.PRICE_M2_MIN:.0f} in {C.PRICE_M2_MAX:.0f} € (napake vnosa, npr. 1 €)",
                  df, df[df["cena_m2"].between(C.PRICE_M2_MIN, C.PRICE_M2_MAX)])

    z = df.groupby(df["datum"].dt.year)["cena_m2"].transform(lambda s: _robust_z(np.log(s)))
    df = log.step("Cena/m² – robustni osamelci",
                  f"|robustni z| log(cena/m²) znotraj leta sklenitve ≤ {C.ROBUST_Z_MAX:.0f}",
                  df, df[z.abs().le(C.ROBUST_Z_MAX)])

    df = _finalize(df)
    market = df[df["trznost"].isin(C.MARKET_CODES)]
    review = df[df["trznost"].eq(C.UNDER_REVIEW_CODE)]
    log.step("Tržnost 5 → ločen nabor",
             "Posli v preverjanju (večinoma 2025) gredo v ločen nabor za občutljivostno analizo",
             df, market)
    return market, review, log.frame()


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    lega = df["lega"].astype("string").str.strip().str.lower()
    out = pd.DataFrame({
        "datum": df["datum"],
        "leto": df["datum"].dt.year,
        "cetrtletje": df["datum"].dt.to_period("Q").astype(str),
        "ko_sifra": df["ko_sifra"].astype(int),
        "ko": df["ko"].astype(str).str.strip(),
        "povrsina": df["povrsina"],
        "uporabna_povrsina": df["uporabna_povrsina"],
        "cena": df["cena"],
        "cena_m2": df["cena_m2"],
        "leto_izgradnje": df["leto_izgradnje"].astype(int),
        "starost": (df["datum"].dt.year - df["leto_izgradnje"]).clip(lower=0).astype(int),
        "lega": lega.fillna("neznano"),
        "nadstropje": pd.to_numeric(df["nadstropje"], errors="coerce"),
        "st_sob": pd.to_numeric(df["st_sob"], errors="coerce"),
        "novogradnja": df["novogradnja"],
        "ddv": df["ddv"],
        "n_parking": df["n_parking"].astype(int),
        "n_garaza": df["n_garage"].astype(int),
        "n_shramb": df["n_storage"].astype(int),
        "ima_zemljisce": df["n_land"].gt(0),
        "e": df["e"],
        "n": df["n"],
        "trznost": df["trznost"].astype(int),
    }, index=df.index)
    out.index.name = "id_posla"
    return out.sort_values("datum")
