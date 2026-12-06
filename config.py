"""
Paths, variable mapping and constants for the individual-level Findex 2025 study.

The 2025 microdata variable names are not hard-coded: VAR_CANDIDATES lists
plausible names (from the 2017/2021 public files and the 2025 country file)
and the loader picks the first one present. Run `python -m src.schema_check`
after downloading the data and edit this file if anything is unresolved.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
import os
_OUT = ROOT / "tests" / "smoke_output" if os.environ.get("FINDEX_SMOKE") else ROOT
RESULTS_DIR = _OUT / "results"
FIGURES_DIR = _OUT / "figures"
if os.environ.get("FINDEX_SMOKE"):
    PROCESSED_DIR = _OUT / "processed"
for d in (RAW_DIR, PROCESSED_DIR, RESULTS_DIR, FIGURES_DIR):  # noqa
    d.mkdir(parents=True, exist_ok=True)

# Put the downloaded file here (.dta or .csv). Override with env FINDEX_MICRO.
MICRO_FILE_GLOB = ["micro_2025/findex_microdata_*.dta", "*findex*micro*.dta", "*findex*micro*.csv", "*Findex*.dta", "*micro*.dta", "*micro*.csv"]

# Country-level inputs bundled in data/external/
EXTERNAL = ROOT / "data" / "external"
CLUSTERS_CSV = EXTERNAL / "country_clusters_2024.csv"
GDP_CSV = EXTERNAL / "gdp_percapita_ppp_2024.csv"
WBL_CSV = EXTERNAL / "wbl_legal_index_2025.csv"

# canonical name -> candidate raw names (first match wins, case-insensitive)
VAR_CANDIDATES = {
    "economy": ["economy", "countrynewwb", "country"],
    "iso3": ["economycode", "codewb", "iso3", "wb_code"],
    "region": ["regionwb", "regionwb24_hi", "region"],
    "weight": ["wgt", "weight", "wpweight"],
    "female": ["female", "gender", "wp1219"],
    "age": ["age", "wp1220"],
    "educ": ["educ", "education", "wp3117"],
    "inc_q": ["inc_q", "income_quintile", "incq"],
    "emp_in": ["emp_in", "employed", "labor_force"],
    "urban": ["urbanicity", "urbanicity_f2f", "urban"],
    # outcomes
    "account": ["account", "account_t"],
    "account_fin": ["account_fin", "fiaccount"],
    "account_mob": ["account_mob", "mobileaccount"],
    "inactive": ["fin_inactive", "inactive", "dormant"],
    "digital_payment": ["anydigpayment", "dig_pay", "g20_any", "digitalpayment"],
    "saved_formal": ["fin17a", "saved_fin", "save_fin"],
    # treatments
    "owns_phone": ["con1", "mobileowner", "own_phone", "phone_own"],
    "internet": ["internet_use", "internetaccess", "internet"],
}
# barrier items among the unbanked ("reasons for no account")
# NOTE: the 2025 codebook reorders the items relative to 2017/2021.
BARRIER_CANDIDATES = {
    "too_far": ["fin11a"], "too_expensive": ["fin11b"], "no_documents": ["fin11c"],
    "no_money": ["fin11d"], "family_has_account": ["fin11e"], "no_trust": ["fin11f"],
}

REQUIRED = ["iso3", "weight", "female", "age", "educ", "inc_q", "account", "owns_phone"]

# Findex coding conventions: binary survey items 1=yes, 2=no, 3/4 = don't know/refused
YES, NO = 1, 2
FEMALE_CODE = 1          # Findex: female = 1 (female), 2 (male)

CONTROLS_NUM = ["age", "age2", "educ", "inc_q"]
CONTROLS_BIN = ["female", "emp_in", "urban"]
OUTCOMES = ["account", "active_use", "digital_payment", "saved_formal"]

RANDOM_STATE = 42
N_FOLDS = 5
N_BOOT = 200
MIN_COUNTRY_N = 300       # economies with fewer valid obs are skipped in per-country analyses
