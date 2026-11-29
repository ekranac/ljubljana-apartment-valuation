"""Exploratory analysis: three charts for a product manager plus supporting tables.

Verified market sales (codes 1, 2) end in 2025 with only 152 sales, so trends past
2024 also use sales still under GURS review (code 5). Their prices match verified
ones (2025 median 4,378 vs 4,369 EUR/m2), and every chart labels which set it uses.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config as C  # noqa: E402

# Reference palette (light mode)
BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE_BAND = "#cce3fd"

MIN_N_QUARTER = 30
MIN_N_KO = 30
EARLY, LATE = (2018, 2019), (2024, 2026)
AREA_BINS = [15, 25, 35, 45, 55, 65, 80, 100, 130, 400]
INCOMPLETE_QUARTER = "2026Q3"  # reporting lag: September 2026 not fully registered yet


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "Helvetica Neue", "font.size": 11,
        "text.color": TEXT, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 28, "axes.axisbelow": True,
    })


LANGS = ("sl", "en")
TEXT_BY_LANG = {
    "sl": {
        "q_band": "Srednja polovica prodaj (25.–75. percentil)",
        "q_all": "Vse prodaje (vključno s posli v preverjanju)",
        "q_market": "Samo preverjene tržne prodaje",
        "q_since": "od 2018 Q1",
        "q_incomplete": "nepopolno\n(zamik vpisa)",
        "q_title": "Cena na m² se je v Ljubljani v osmih letih podvojila",
        "q_sub": "Mediana cene/m² stanovanj v MOL po četrtletjih sklenitve pogodbe",
        "q_foot": "Vir: GURS, Evidenca trga nepremičnin (izvoz 21. 11. 2026). Prikazana so četrtletja z ≥ 30 prodajami. "
                  "Preverjenih prodaj za 2025–2026 skoraj ni,\nzato modra črta vključuje tudi posle, ki jih GURS še preverja.",
        "ko_title": "Najdražje je ožje središče, najhitreje se je dražil {fastest}",
        "ko_sub": "Rabljena stanovanja: mediana cene/m² 2024–2026 po katastrski občini; odstotek = rast od 2018–2019",
        "ko_foot": "Vključene katastrske občine z ≥ {min_n} prodajami v obeh obdobjih ({shown} od {total}). "
                   "Novogradnje so izključene, ker se njihov delež med obdobji močno spreminja\n"
                   "(npr. Udmat: {ex_early} proti {ex_late}) in bi rast prikazal napačno. Vključuje posle v preverjanju.",
        "a_title": "Manjše kot je stanovanje, dražji je kvadratni meter",
        "a_sub": "Cena/m² glede na mediano istega četrtletja, po velikosti stanovanja (0 % = tipično stanovanje)",
        "a_foot": "Cena ne raste sorazmerno s površino: 10 % večje stanovanje je v povprečju le {pct} dražje "
                  "(elastičnost {el}). Model mora zato znati opisati nelinearen odnos.\nVključuje posle v preverjanju; "
                  "primerjava znotraj četrtletja izloči vpliv rasti cen.",
    },
    "en": {
        "q_band": "Middle half of sales (25th–75th percentile)",
        "q_all": "All sales (including sales still under review)",
        "q_market": "Verified market sales only",
        "q_since": "since 2018 Q1",
        "q_incomplete": "incomplete\n(reporting lag)",
        "q_title": "Price per m² in Ljubljana doubled in eight years",
        "q_sub": "Median price/m² of apartments in Ljubljana by quarter of contract signing",
        "q_foot": "Source: GURS, Real Estate Market Register (export 21 Nov 2026). Quarters with ≥ 30 sales shown. "
                  "Hardly any 2025–2026 sales are verified yet,\nso the blue line also includes sales GURS is still reviewing.",
        "ko_title": "The inner centre is the most expensive, {fastest} rose fastest",
        "ko_sub": "Resale apartments: median price/m² 2024–2026 by cadastral municipality; % = growth since 2018–2019",
        "ko_foot": "Cadastral municipalities with ≥ {min_n} sales in both periods ({shown} of {total}). "
                   "New builds are excluded because their share changes a lot between periods\n"
                   "(e.g. Udmat: {ex_early} vs {ex_late}) and would distort growth. Includes sales under review.",
        "a_title": "The smaller the apartment, the pricier the square metre",
        "a_sub": "Price/m² relative to the median of the same quarter, by apartment size (0% = typical apartment)",
        "a_foot": "Price does not grow in proportion to size: a 10% larger apartment costs only {pct} more on average "
                  "(elasticity {el}), so the model must capture a non-linear relationship.\nIncludes sales under review; "
                  "comparing within a quarter removes the effect of rising prices.",
    },
}
FIG_NAMES = {"quarterly": "1_cena_m2_cetrtletja", "ko": "2_katastrske_obcine", "area": "3_povrsina"}


def fig_path(key: str, lang: str):
    suffix = "" if lang == "sl" else f"_{lang}"
    return C.FIGURES_DIR / f"{FIG_NAMES[key]}{suffix}.png"


def _eur(x: float, _=None, lang: str = "sl") -> str:
    if lang == "en":
        return f"€{x:,.0f}"
    return f"{x:,.0f} €".replace(",", ".")


def _pct(x: float, decimals: int = 0, sign: bool = True, lang: str = "sl") -> str:
    """Slovenian: decimal comma, space before %. English: decimal point, no space."""
    s = f"{x * 100:{'+' if sign else ''}.{decimals}f}"
    if lang == "en":
        return f"{s}%"
    return f"{s.replace('.', ',')} %"


def _num(x: float, decimals: int, lang: str) -> str:
    s = f"{x:.{decimals}f}"
    return s if lang == "en" else s.replace(".", ",")


def _ko_name(ko: str) -> str:
    words = []
    for w in ko.title().split():
        if w.upper() in {"I", "II", "III"}:
            w = w.upper()
        elif w.lower() in {"nad", "pod", "pri", "ob"}:
            w = w.lower()
        words.append(w)
    return " ".join(words)


def _subtitle(ax, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=TEXT_2, fontsize=11, va="bottom")


def _footnote(fig, text: str) -> None:
    fig.text(0.01, 0.01, text, color=TEXT_2, fontsize=9, va="bottom")


def load_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    market = pd.read_parquet(C.PROCESSED_DIR / "stanovanja_mol.parquet")
    review = pd.read_parquet(C.PROCESSED_DIR / "stanovanja_mol_v_preverjanju.parquet")
    return market, pd.concat([market, review]).sort_values("datum")


# --- 1. price per m2 by quarter ------------------------------------------------

def quarterly(df: pd.DataFrame) -> pd.DataFrame:
    q = df.groupby("cetrtletje")["cena_m2"].agg(
        n="size", mediana="median",
        p25=lambda s: s.quantile(0.25), p75=lambda s: s.quantile(0.75),
    )
    return q[q["n"] >= MIN_N_QUARTER]


def fig_quarterly(market: pd.DataFrame, everything: pd.DataFrame, lang: str = "sl") -> pd.DataFrame:
    T = TEXT_BY_LANG[lang]
    eur = lambda x, _=None: _eur(x, lang=lang)  # noqa: E731
    qm, qa = quarterly(market), quarterly(everything)
    qa = qa[qa.index <= INCOMPLETE_QUARTER]
    table = qa.join(qm.add_suffix("_trzni"), how="left")

    x_all = {q: i for i, q in enumerate(qa.index)}
    fig, ax = plt.subplots(figsize=(11, 5.6))
    xa = [x_all[q] for q in qa.index]
    xm = [x_all[q] for q in qm.index if q in x_all]
    ax.fill_between(xa, qa["p25"], qa["p75"], color=BLUE_BAND, alpha=0.6, linewidth=0,
                    label=T["q_band"])
    ax.plot(xa, qa["mediana"], color=BLUE, linewidth=2.2, label=T["q_all"])
    ax.plot(xm, qm.loc[[q for q in qm.index if q in x_all], "mediana"], color=ORANGE, linewidth=2,
            linestyle=(0, (4, 2)), label=T["q_market"])

    first, last = qa.iloc[0], qa.iloc[-2]  # last complete quarter
    growth = last["mediana"] / first["mediana"] - 1
    ax.annotate(eur(first["mediana"]), (0, first["mediana"]), xytext=(0, -22),
                textcoords="offset points", ha="left", color=TEXT, fontsize=11)
    ax.annotate(f"{eur(last['mediana'])}\n{_pct(growth, lang=lang)} {T['q_since']}", (len(xa) - 2, last["mediana"]),
                xytext=(-40, 34), textcoords="offset points", ha="right",
                arrowprops=dict(arrowstyle="-", color=TEXT_2, linewidth=0.8), color=TEXT, fontsize=11,
                fontweight="bold")
    ax.annotate(T["q_incomplete"], (len(xa) - 1, qa["mediana"].iloc[-1]), xytext=(0, -38),
                textcoords="offset points", ha="center", color=TEXT_2, fontsize=9)

    years = sorted({q[:4] for q in qa.index})
    ax.set_xticks([x_all[f"{y}Q1"] for y in years if f"{y}Q1" in x_all], years)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(eur))
    ax.set_ylim(0, None)
    ax.set_title(T["q_title"])
    _subtitle(ax, T["q_sub"])
    ax.legend(loc="upper left", frameon=False, fontsize=10)
    _footnote(fig, T["q_foot"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(fig_path("quarterly", lang), dpi=160)
    plt.close(fig)
    return table


# --- 2. cadastral municipalities --------------------------------------------------

def by_ko(everything: pd.DataFrame) -> pd.DataFrame:
    """Resale apartments only: new-build share per KO swings a lot between periods
    (e.g. Udmat 2 % -> 51 %), which would make raw median growth a composition effect."""
    resale = everything[~everything["novogradnja"]]

    def period(lo_hi):
        s = resale[resale["leto"].between(*lo_hi)]
        return s.groupby("ko")["cena_m2"].agg(n="size", mediana="median")

    early, late = period(EARLY), period(LATE)
    t = late.join(early, lsuffix="_late", rsuffix="_early", how="outer")
    t["rast"] = t["mediana_late"] / t["mediana_early"] - 1
    t["zanesljivo"] = (t["n_late"] >= MIN_N_KO) & (t["n_early"] >= MIN_N_KO)
    return t.sort_values("mediana_late", ascending=False)


def fig_ko(ko: pd.DataFrame, example: tuple[float, float], lang: str = "sl") -> None:
    T = TEXT_BY_LANG[lang]
    eur = lambda x, _=None: _eur(x, lang=lang)  # noqa: E731
    t = ko[ko["zanesljivo"]].sort_values("mediana_late")
    fastest = t["rast"].idxmax()
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(t) + 2.2))
    y = np.arange(len(t))
    ax.barh(y, t["mediana_late"], color=BLUE, height=0.72)
    ax.set_yticks(y, [_ko_name(k) for k in t.index], fontsize=10)
    xmax = t["mediana_late"].max()
    for i, (k, r) in enumerate(t.iterrows()):
        bold = k == fastest
        ax.text(r["mediana_late"] + xmax * 0.01, i, f"{eur(r['mediana_late'])}   {_pct(r['rast'], lang=lang)}",
                va="center", fontsize=9.5, color=TEXT, fontweight="bold" if bold else "normal")
    ax.set_xlim(0, xmax * 1.22)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(eur))
    ax.grid(axis="y", visible=False)
    ax.set_title(T["ko_title"].format(fastest=_ko_name(fastest)))
    _subtitle(ax, T["ko_sub"])
    _footnote(fig, T["ko_foot"].format(min_n=MIN_N_KO, shown=len(t), total=len(ko),
                                       ex_early=_pct(example[0], sign=False, lang=lang),
                                       ex_late=_pct(example[1], sign=False, lang=lang)))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(fig_path("ko", lang), dpi=160)
    plt.close(fig)


# --- 3. area vs price ----------------------------------------------------------------

def by_area(everything: pd.DataFrame) -> pd.DataFrame:
    df = everything.assign(
        rel=everything["cena_m2"] / everything.groupby("cetrtletje")["cena_m2"].transform("median"),
        razred=pd.cut(everything["povrsina"], AREA_BINS, right=False),
    )
    t = df.groupby("razred", observed=True).agg(
        n=("rel", "size"), rel_mediana=("rel", "median"), cena_mediana=("cena", "median"),
    )
    t.index = [f"{int(i.left)}–{int(i.right)}" if i.right < 400 else f"{int(i.left)}+" for i in t.index]
    return t


def area_elasticity(everything: pd.DataFrame) -> float:
    """Slope of log(price) on log(area) with quarter fixed effects (1.0 = linear)."""
    df = everything[["cena", "povrsina", "cetrtletje"]].copy()
    y = np.log(df["cena"]) - np.log(df["cena"]).groupby(df["cetrtletje"]).transform("mean")
    x = np.log(df["povrsina"]) - np.log(df["povrsina"]).groupby(df["cetrtletje"]).transform("mean")
    return float((x * y).sum() / (x * x).sum())


def fig_area(area: pd.DataFrame, elasticity: float, lang: str = "sl") -> None:
    T = TEXT_BY_LANG[lang]
    zero = "0%" if lang == "en" else "0 %"
    fig, ax = plt.subplots(figsize=(11, 5.4))
    x = np.arange(len(area))
    vals = (area["rel_mediana"] - 1) * 100
    ax.bar(x, vals, color=BLUE, width=0.66)
    ax.axhline(0, color=TEXT_2, linewidth=1)
    for i, v in enumerate(vals):
        ax.text(i, v + (1.2 if v >= 0 else -1.2), _pct(v / 100, lang=lang) if round(v) else zero, ha="center",
                va="bottom" if v >= 0 else "top", fontsize=10, color=TEXT)
    ax.set_xticks(x, [f"{lbl} m²" for lbl in area.index])
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: _pct(v / 100, lang=lang) if round(v) else zero))
    lo, hi = vals.min(), vals.max()
    ax.set_ylim(lo - 6, hi + 6)
    ax.grid(axis="x", visible=False)
    ax.set_title(T["a_title"])
    _subtitle(ax, T["a_sub"])
    _footnote(fig, T["a_foot"].format(pct=_pct(1.1 ** elasticity - 1, 1, sign=False, lang=lang),
                                      el=_num(elasticity, 2, lang)))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(fig_path("area", lang), dpi=160)
    plt.close(fig)


def run() -> dict:
    _style()
    C.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    market, everything = load_sets()

    ko = by_ko(everything)
    udmat = everything[everything["ko"] == "UDMAT"]
    example = (udmat[udmat["leto"].between(*EARLY)]["novogradnja"].mean(),
               udmat[udmat["leto"].between(*LATE)]["novogradnja"].mean())
    area = by_area(everything)
    el = area_elasticity(everything)
    for lang in LANGS:
        q = fig_quarterly(market, everything, lang)
        fig_ko(ko, example, lang)
        fig_area(area, el, lang)

    q.to_csv(C.REPORTS_DIR / "eda_cetrtletja.csv")
    rel = ko[ko["zanesljivo"]]
    (C.REPORTS_DIR / "eda_povzetek.json").write_text(json.dumps({
        "elasticity": el,
        "fastest_ko": rel["rast"].idxmax(),
        "udmat_new_build_share": {"early": example[0], "late": example[1]},
    }, indent=2, ensure_ascii=False))
    ko.to_csv(C.REPORTS_DIR / "eda_katastrske_obcine.csv")
    area.to_csv(C.REPORTS_DIR / "eda_povrsina.csv")

    rel = ko[ko["zanesljivo"]]
    return {
        "q": q, "ko": ko, "area": area, "elasticity": el,
        "najdrazja": rel["mediana_late"].idxmax(), "najhitrejsa": rel["rast"].idxmax(),
    }
