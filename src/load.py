"""Load the Findex individual microdata, harmonise variable names, recode, merge country data."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg


def find_micro_file() -> Path:
    env = os.environ.get("FINDEX_MICRO")
    if env:
        return Path(env)
    for pat in cfg.MICRO_FILE_GLOB:
        hits = sorted(cfg.RAW_DIR.glob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f"No microdata file in {cfg.RAW_DIR}. Download the Global Findex 2025 individual data "
        "from https://microdata.worldbank.org/catalog/7860 (free registration) and place it there, "
        "or set FINDEX_MICRO=<path>."
    )


def read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".dta":
        df = pd.read_stata(path, convert_categoricals=False)
    else:
        df = pd.read_csv(path, low_memory=False)
    df.columns = [c.lower() for c in df.columns]
    check_is_individual(df, path)
    return df


def check_is_individual(df: pd.DataFrame, path: Path):
    """Refuse the country-level Findex database (same family of file names, ~8.6k rows of shares)."""
    acc = next((c for c in ["account", "account_t_d", "acc24any"] if c in df.columns), None)
    shares = acc is not None and pd.to_numeric(df[acc], errors="coerce").dropna().between(0, 1).all() and         (pd.to_numeric(df[acc], errors="coerce").dropna() % 1 != 0).mean() > 0.5
    if shares or ("countrynewwb" in df.columns and "wgt" not in df.columns):
        raise ValueError(
            f"{path.name} looks like the COUNTRY-LEVEL Findex database ({len(df):,} rows, share values), "
            "not the individual microdata (~145,000 respondents with wgt, female, age, educ, inc_q). "
            "Download the individual file from https://microdata.worldbank.org/catalog/7860 (Get Microdata).")


def resolve(df: pd.DataFrame, candidates: dict) -> dict:
    cols = set(df.columns)
    return {k: next((c.lower() for c in v if c.lower() in cols), None) for k, v in candidates.items()}


def _yesno(s: pd.Series) -> pd.Series:
    """Map Findex coding to 0/1: 1=yes, 2 or 0=no, anything else -> NaN."""
    s = pd.to_numeric(s, errors="coerce")
    return s.map({1: 1.0, 2: 0.0, 0: 0.0})


def harmonise(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    vmap = resolve(df, cfg.VAR_CANDIDATES)
    bmap = resolve(df, cfg.BARRIER_CANDIDATES)
    missing = [k for k in cfg.REQUIRED if vmap[k] is None]
    if missing:
        raise KeyError(f"Required variables not found: {missing}. Run `python -m src.schema_check` and edit config.VAR_CANDIDATES.")

    out = pd.DataFrame(index=df.index)
    for k, raw in vmap.items():
        if raw is not None:
            out[k] = df[raw]

    out["iso3"] = out["iso3"].astype(str).str.upper().str.strip()
    out["weight"] = pd.to_numeric(out["weight"], errors="coerce")
    out["female"] = (pd.to_numeric(out["female"], errors="coerce") == cfg.FEMALE_CODE).astype(float)
    out["age"] = pd.to_numeric(out["age"], errors="coerce").where(lambda a: a.between(15, 100))
    out["age2"] = out["age"] ** 2 / 100
    out["educ"] = pd.to_numeric(out["educ"], errors="coerce").where(lambda e: e.between(1, 3))
    out["inc_q"] = pd.to_numeric(out["inc_q"], errors="coerce").where(lambda q: q.between(1, 5))
    if "emp_in" in out:
        out["emp_in"] = _yesno(out["emp_in"])
    if "urban" in out:
        # Findex urbanicity: 1 = rural, 2 = urban (face-to-face economies only)
        out["urban"] = pd.to_numeric(out["urban"], errors="coerce").map({1: 0.0, 2: 1.0})

    for k in ["account", "account_fin", "account_mob", "digital_payment"]:
        if k in out:
            v = pd.to_numeric(out[k], errors="coerce")
            out[k] = v.where(v.isin([0, 1]), _yesno(v))
    for k in ["owns_phone", "internet", "saved_formal", "inactive"]:
        if k in out:
            out[k] = _yesno(out[k])

    # active use: account holder whose account is not inactive; fall back to digital payment
    if "inactive" in out and out["inactive"].notna().any():
        out["active_use"] = np.where(out["account"] == 1, 1 - out["inactive"].fillna(0), 0.0)
    elif "digital_payment" in out:
        out["active_use"] = (out["account"] == 1) & (out["digital_payment"] == 1)
        out["active_use"] = out["active_use"].astype(float)
        out.loc[out["digital_payment"].isna(), "active_use"] = np.nan   # item not asked in that economy
    out.loc[out["account"].isna(), "active_use"] = np.nan

    for k, raw in bmap.items():
        if raw is not None:
            out[f"bar_{k}"] = _yesno(df[raw])

    out = out.dropna(subset=["account", "owns_phone", "female", "age", "educ", "inc_q", "weight"])
    return out, vmap, bmap


def merge_country(ind: pd.DataFrame) -> pd.DataFrame:
    ind = ind.copy()
    assign = cfg.RESULTS_DIR / "regime_assignment.csv"   # reference typology extended to all economies
    if assign.exists():
        cl = pd.read_csv(assign)[["iso3", "regime"]]
        ind = ind.merge(cl, on="iso3", how="left")
    elif cfg.CLUSTERS_CSV.exists():
        cl = pd.read_csv(cfg.CLUSTERS_CSV)[["iso3", "cluster_label"]].rename(columns={"cluster_label": "regime"})
        ind = ind.merge(cl, on="iso3", how="left")
    else:
        ind["regime"] = np.nan
    ind["regime"] = ind["regime"].fillna("Unclassified")
    for path, col in [(cfg.GDP_CSV, "gdp_pcap_ppp"), (cfg.WBL_CSV, "wbl_legal_index")]:
        if path.exists():
            c = pd.read_csv(path)
            c.columns = [x.lower() for x in c.columns]
            key = "iso3" if "iso3" in c.columns else c.columns[0]
            val = col if col in c.columns else c.columns[-1]
            ind = ind.merge(c[[key, val]].rename(columns={key: "iso3", val: col}), on="iso3", how="left")
    if "gdp_pcap_ppp" in ind:
        ind["log_gdp_pcap"] = np.log(ind["gdp_pcap_ppp"])
    return ind


def run(save: bool = True) -> pd.DataFrame:
    path = find_micro_file()
    raw = read_raw(path)
    ind, vmap, bmap = harmonise(raw)
    ind = merge_country(ind)
    print(f"Loaded {path.name}: {len(raw):,} raw rows -> {len(ind):,} analytic rows, "
          f"{ind['iso3'].nunique()} economies")
    if save:
        ind.to_parquet(cfg.PROCESSED_DIR / "individual.parquet") if _has_parquet() else \
            ind.to_csv(cfg.PROCESSED_DIR / "individual.csv", index=False)
        with open(cfg.RESULTS_DIR / "variable_mapping.txt", "w") as f:
            f.write(f"source file: {path}\n")
            for k, v in {**vmap, **{f'bar_{a}': b for a, b in bmap.items()}}.items():
                f.write(f"{k:22s} <- {v}\n")
    return ind


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False
