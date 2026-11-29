"""Read yearly ETN KPP exports (ZIP files) into three combined tables."""

import zipfile
from pathlib import Path

import pandas as pd

from . import config

TABLES = {"posli": "_POSLI_", "delistavb": "_DELISTAVB_", "zemljisca": "_ZEMLJISCA_"}


def _read_zip(path: Path) -> dict[str, pd.DataFrame]:
    out = {}
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            for table, marker in TABLES.items():
                if marker in name:
                    out[table] = pd.read_csv(zf.open(name), low_memory=False)
    missing = set(TABLES) - set(out)
    if missing:
        raise ValueError(f"{path.name}: missing tables {sorted(missing)}")
    return out


def load_raw(raw_dir: Path = config.RAW_DIR, use_cache: bool = True) -> dict[str, pd.DataFrame]:
    """Return {'posli', 'delistavb', 'zemljisca'} concatenated over all yearly ZIPs.

    The next year's file is needed too: ~20 % of deals signed in year Y are
    registered in ETN only in year Y+1.
    """
    cache = {t: config.PROCESSED_DIR / f"raw_{t}.parquet" for t in TABLES}
    zips = sorted(raw_dir.glob("ETN_SLO_*_KPP_*.zip"))
    if not zips:
        raise FileNotFoundError(f"No ETN_SLO_*_KPP_*.zip files in {raw_dir}")

    newest_zip = max(z.stat().st_mtime for z in zips)
    if use_cache and all(p.exists() and p.stat().st_mtime > newest_zip for p in cache.values()):
        return {t: pd.read_parquet(p) for t, p in cache.items()}

    parts = [_read_zip(z) for z in zips]
    tables = {t: pd.concat([p[t] for p in parts], ignore_index=True) for t in TABLES}

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for t, df in tables.items():
        df.to_parquet(cache[t], index=False)
    return tables
