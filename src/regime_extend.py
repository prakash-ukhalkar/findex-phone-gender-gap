"""
Extend the reference regime typology to every economy in the microdata.

* Non-high-income economies missing from the reference clustering are assigned to the nearest regime centroid on the
  same seven standardized indicators (Findex 2025 country estimates), using the reference scaling.
* High-income economies were outside the reference clustering by design and form their own group, "High income".
Writes results/regime_assignment.csv; load.py reads it in place of the reference file.
"""
import numpy as np
import pandas as pd

import config as cfg

FEAT = {"account_t_d": "account", "mobileaccount_t_d": "mobile_account", "save_any_t_d": "saved_any",
        "borrow_any_t_d": "borrowed_any", "fin32": "made_online_payment", "con1": "owns_mobile_phone",
        "internet": "used_internet"}
OUT = cfg.RESULTS_DIR / "regime_assignment.csv"


def run(micro_iso3):
    s1 = pd.read_csv(cfg.CLUSTERS_CSV)
    f = list(FEAT.values())
    mu, sd = s1[f].mean(), s1[f].std()
    cent = ((s1[f] - mu) / sd).groupby(s1.cluster_label).mean()
    d = pd.read_stata(cfg.RAW_DIR / "GlobalFindexDatabase2025.dta")
    d = d[(d.year == 2024) & (d.group2 == "all")][["codewb", "incomegroupwb24"] + list(FEAT)]
    d = d.rename(columns=FEAT | {"codewb": "iso3"})
    d[f] = d[f] * 100
    rows = []
    for iso in micro_iso3:
        if iso in set(s1.iso3):
            rows.append((iso, s1.set_index("iso3").cluster_label[iso], "reference cluster", np.nan)); continue
        r = d[d.iso3 == iso]
        if len(r) and r.incomegroupwb24.iloc[0] == "High income":
            rows.append((iso, "High income", "income group", np.nan)); continue
        x = ((r[f].iloc[0] - mu) / sd) if len(r) else None
        if x is None or x.isna().sum() > 2:
            rows.append((iso, "High income" if len(r) and r.incomegroupwb24.iloc[0] == "High income" else "Unassigned",
                         "insufficient data", np.nan)); continue
        dist = ((cent - x).pow(2)).sum(axis=1, skipna=True).pow(.5)  # skip missing items
        rows.append((iso, dist.idxmin(), "nearest centroid", float(dist.min())))
    out = pd.DataFrame(rows, columns=["iso3", "regime", "source", "distance"])
    out.to_csv(OUT, index=False)
    print(out.groupby(["regime", "source"]).size())
    return out


if __name__ == "__main__":
    ind = pd.read_parquet(cfg.PROCESSED_DIR / "individual.parquet")
    run(sorted(ind.iso3.unique()))
