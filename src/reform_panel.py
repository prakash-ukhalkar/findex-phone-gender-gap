"""
Reform test (RQ4 extension): do changes in an economy's legal gender equality predict changes in its
gender gap in account ownership?

Economy x Findex wave panel (2011, 2014, 2017, 2021/22, 2024). Economy fixed effects absorb every time-invariant
economy and regional characteristic (norms, religion, colonial legal origin), so the WBL coefficient is identified
only from legal reforms within an economy. Wave fixed effects absorb global trends.

    gap_ct = a_c + t_t + b * WBL_c,t + g * log GDP_ct + controls + e_ct

WBL is the Women, Business and the Law 1.0 index (SG.LAW.INDX), data year = survey year - 1, i.e. the laws in force
when the survey began. A placebo uses the WBL value at the NEXT wave (lead): future reforms should not predict the
current gap, conditional on current law.
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import config as cfg

FINDEX = cfg.RAW_DIR / "GlobalFindexDatabase2025.dta"
WBL = cfg.RAW_DIR / "wdi_panel" / "wbl_panel_owid.csv"
WDI = cfg.RAW_DIR / "wdi_panel" / "wdi_panel.csv"
WAVE = {2011: 1, 2014: 2, 2017: 3, 2021: 4, 2022: 4, 2024: 5}


def build():
    d = pd.read_stata(FINDEX)
    d = d[d.group2.isin(["men", "women"])][["codewb", "year", "regionwb24_hi", "group2", "account_t_d"]]
    p = d.pivot_table(index=["codewb", "year", "regionwb24_hi"], columns="group2", values="account_t_d",
                      observed=True).reset_index()
    p["year"] = p.year.astype(int)
    p["gap"] = 100 * (p.men - p.women)
    p["acc_mean"] = 100 * (p.men + p.women) / 2
    p["wave"] = p.year.map(WAVE)
    p = p.rename(columns={"codewb": "code", "regionwb24_hi": "region"})
    w = pd.read_csv(WBL)[["code", "year", "sg_law_indx"]].rename(columns={"sg_law_indx": "wbl"})
    w["year"] = w.year + 1                                   # data year t-1 = laws in force at survey year t
    x = pd.read_csv(WDI)
    p = p.merge(w, on=["code", "year"], how="left").merge(x, on=["code", "year"], how="left")
    p["log_gdp"] = np.log(p.gdp_pcap_ppp)
    p["lfp_gap"] = p.lfp_m - p.lfp_f
    p = p.sort_values(["code", "wave"])
    p["wbl_lead"] = p.groupby("code").wbl.shift(-1)
    p["reformer"] = p.groupby("code").wbl.transform(lambda s: s.max() - s.min() > 0)
    return p


def fe(df, rhs, y="gap"):
    df = df.dropna(subset=[y] + [v for v in rhs if not v.startswith("C(")])
    df = df[df.groupby("code").code.transform("size") >= 2]
    m = smf.ols(f"{y} ~ {' + '.join(rhs)} + C(code) + C(wave)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(df.code)[0]})
    return m, df


def run():
    p = build()
    p.to_csv(cfg.PROCESSED_DIR / "reform_panel.csv", index=False)
    specs = {
        "(1) WBL only": ["wbl"],
        "(2) + log GDP": ["wbl", "log_gdp"],
        "(3) + LFP gap": ["wbl", "log_gdp", "lfp_gap"],
        "(4) + parliament, mobile subs.": ["wbl", "log_gdp", "lfp_gap", "parl", "mobile_subs"],
        "(5) + account level": ["wbl", "log_gdp", "lfp_gap", "parl", "mobile_subs", "acc_mean"],
        "(6) Placebo: WBL lead": ["wbl", "wbl_lead", "log_gdp", "lfp_gap"],
    }
    rows = []
    for name, rhs in specs.items():
        m, df = fe(p, rhs)
        for t in ["wbl", "wbl_lead", "log_gdp", "lfp_gap"]:
            if t in m.params:
                rows.append(dict(spec=name, term=t, coef=m.params[t], se=m.bse[t], p=m.pvalues[t],
                                 n_obs=int(m.nobs), n_econ=df.code.nunique(),
                                 n_reformers=int(df.groupby("code").wbl.agg(lambda s: s.max() > s.min()).sum())))
    # long difference: first available wave to 2024
    ld = p.dropna(subset=["gap", "wbl", "log_gdp"]).groupby("code").agg(
        d_gap=("gap", lambda s: s.iloc[-1] - s.iloc[0]), d_wbl=("wbl", lambda s: s.iloc[-1] - s.iloc[0]),
        d_gdp=("log_gdp", lambda s: s.iloc[-1] - s.iloc[0]), gap0=("gap", "first"),
        span=("year", lambda s: s.iloc[-1] - s.iloc[0]), region=("region", "first"))
    ld = ld[ld.span >= 7]
    m = smf.ols("d_gap ~ d_wbl + d_gdp + gap0 + C(region)", data=ld).fit(cov_type="HC1")
    rows.append(dict(spec="(7) Long difference (first wave to last), region FE", term="wbl", coef=m.params["d_wbl"],
                     se=m.bse["d_wbl"], p=m.pvalues["d_wbl"], n_obs=int(m.nobs), n_econ=int(m.nobs),
                     n_reformers=int((ld.d_wbl > 0).sum())))
    res = pd.DataFrame(rows)
    res.to_csv(cfg.RESULTS_DIR / "reform_panel_results.csv", index=False)
    # descriptives
    w = p.dropna(subset=["gap", "wbl"])
    desc = dict(n_econ=w.code.nunique(), n_obs=len(w), mean_gap=w.gap.mean(), sd_within_wbl=(w.wbl - w.groupby("code").wbl.transform("mean")).std(),
                n_reformers=int(w.groupby("code").wbl.agg(lambda s: s.max() > s.min()).sum()),
                mean_wbl_change=float(w.groupby("code").wbl.agg(lambda s: s.iloc[-1] - s.iloc[0]).mean()))
    pd.Series(desc).to_csv(cfg.RESULTS_DIR / "reform_panel_descriptives.csv")
    print(res.round(4).to_string()); print(desc)
    return res


if __name__ == "__main__":
    run()
