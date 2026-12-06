"""
Robustness: meta-regressions of gender-gap components on WBL and log GDP with
additional economy-level controls, for both decomposition reference groups.

    python -m src.meta_controls
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src import load


def economy_controls(ind: pd.DataFrame) -> pd.DataFrame:
    def wmean(g, c):
        return np.average(g[c], weights=g["weight"])
    e = ind.groupby("iso3").apply(lambda g: pd.Series({
        "region": g["region"].iloc[0],
        "educ_ratio": wmean(g[g.female == 1].assign(s=lambda x: (x.educ >= 2).astype(float)), "s")
                      / max(wmean(g[g.female == 0].assign(s=lambda x: (x.educ >= 2).astype(float)), "s"), 1e-6)}))
    for f in ["female_lfp", "women_parliament"]:
        e = e.join(pd.read_csv(cfg.RAW_DIR / f"{f}.csv").set_index("iso3"))
    return e.reset_index()


SPECS = {
    "(1) Baseline": [],
    "(2) + Region FE": ["REGION"],
    "(3) + Female LFP": ["female_lfp"],
    "(4) + Women in parliament": ["women_parliament"],
    "(5) + Education ratio": ["educ_ratio"],
    "(6) All controls": ["REGION", "female_lfp", "women_parliament", "educ_ratio"],
}


def fit(d, comp, extra):
    X = d[["wbl_legal_index", "log_gdp_pcap"] + [c for c in extra if c != "REGION"]].astype(float)
    if "REGION" in extra:
        X = X.join(pd.get_dummies(d["region"], prefix="r", drop_first=True, dtype=float))
    X = sm.add_constant(X)
    return sm.WLS(d[comp], X, weights=1 / d[f"{comp}_se"].clip(lower=0.005) ** 2).fit(cov_type="HC1")


def main():
    ind = load.run(save=False)
    ec = economy_controls(ind)
    ec.to_csv(cfg.RESULTS_DIR / "economy_controls.csv", index=False)
    rows = []
    for ref, fn in [("men", "gender_decomposition_account.csv"), ("women", "gender_decomposition_account_womenref.csv")]:
        dec = pd.read_csv(cfg.RESULTS_DIR / fn).merge(ec, on="iso3", how="left")
        d = dec.dropna(subset=["wbl_legal_index", "log_gdp_pcap", "female_lfp", "women_parliament", "educ_ratio"])
        for spec, extra in SPECS.items():
            for comp in ["unexplained", "explained"]:
                r = fit(d, comp, extra)
                for term in ["wbl_legal_index", "log_gdp_pcap"]:
                    rows.append({"reference": ref, "spec": spec, "component": comp, "term": term, "n": int(r.nobs),
                                 "coef": r.params[term], "se": r.bse[term], "p": r.pvalues[term]})
    out = pd.DataFrame(rows)
    out.to_csv(cfg.RESULTS_DIR / "gender_meta_regression_controls.csv", index=False)
    show = out.assign(cell=lambda x: (x.coef * 100).round(3).astype(str) + " (p=" + x.p.round(3).astype(str) + ")")
    print(show.pivot_table(index=["reference", "spec"], columns=["component", "term"], values="cell", aggfunc="first")
          .to_string())
    print("n economies:", out.n.unique())


if __name__ == "__main__":
    main()
