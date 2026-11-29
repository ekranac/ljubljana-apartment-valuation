"""Paths and cleaning thresholds. Every threshold used in cleaning lives here."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODEL_DIR = ROOT / "model"

# Analysis period, by contract signing date (not by the year of the ETN file).
PERIOD_START = "2018-01-01"
PERIOD_END = "2026-12-31"  # 2026 is partial: export dated 2026-11-21

MUNICIPALITY = "LJUBLJANA"  # MOL; "DOL PRI LJUBLJANI" is a different municipality

# Sifrant 24 - Vrsta kupoprodajnega posla
SALE_TYPE_OPEN_MARKET = 1

# Sifrant 88 - Trznost posla
MARKET_CODES = {1, 2}  # 1 = trzen, 2 = trzen - neustrezni podatki (o nepremicnini)
UNDER_REVIEW_CODE = 5  # v preverjanju -> separate sensitivity dataset
# 3 = drug posel, 4 = neopredeljen -> dropped

# Sifrant 6 - Vrsta dela stavbe
APARTMENT = 2
PARKING, GARAGE, STORAGE = 3, 4, 14  # allowed accessory parts
ACCESSORY_TYPES = {PARKING, GARAGE, STORAGE}

# Sifrant 3 - Vrsta zemljisca: 5 = pod stavbo / pripadajoce, 6 = cesta ali parkirisce
# (typically a small co-ownership share of the access road or parking lot)
ALLOWED_LAND_TYPES = {5, 6}

WHOLE_SHARE = {"1/1", "1", "100/100"}

AREA_MIN, AREA_MAX = 15.0, 400.0  # m2, POVRSINA_DELA_STAVBE
# Usable area below 60 % of the registered area means terraces/atriums are counted in
# POVRSINA_DELA_STAVBE (typical ratio 0.88), which makes EUR/m2 incomparable.
# Missing or zero usable area is kept: that is a gap in the data, not a terrace.
USABLE_AREA_MIN_RATIO = 0.6
BUILD_YEAR_MIN = 1500  # Ljubljana Mesto has genuine 16th-century buildings
BUILD_YEAR_MAX_AHEAD = 3  # pre-sales of buildings still under construction
PRICE_M2_MIN, PRICE_M2_MAX = 500.0, 15000.0  # EUR/m2, hard sanity bounds
ROBUST_Z_MAX = 4.0  # per signing-year robust z-score on log(EUR/m2)
