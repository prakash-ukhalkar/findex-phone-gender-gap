"""
RQ3/RQ4: Within-economy nonlinear Oaxaca-Blinder decomposition of the gender
gap in account ownership, then a meta-regression of the unexplained part on
legal gender equality (WBL) and income.

gap = Pm(Xm) - Pf(Xf)
    = [Pm(Xm) - Pm(Xf)]   explained   (composition: phone, education, income, work, age)
    + [Pm(Xf) - Pf(Xf)]   unexplained (different "returns" to the same characteristics)
Pm is a weighted logit fitted on men; Pm(Xf) is the counterfactual for women.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

warnings.filterwarnings("ignore", category=UserWarning)


def _X(df):
    X = pd.DataFrame({"age": df["age"], "age2": df["age2"], "owns_phone": df["owns_phone"]})
    for c in ["emp_in", "urban", "internet"]:
        if c in df and df[c].notna().mean() > 0.9:
            X[c] = df[c].fillna(df[c].mean())
    X = X.join(pd.get_dummies(df["educ"].astype(int), prefix="educ", drop_first=True, dtype=float))
    X = X.join(pd.get_dummies(df["inc_q"].astype(int), prefix="incq", drop_first=True, dtype=float))
    return X


def _decompose(df, y="account", reference="men"):
    """Return (gap, explained, unexplained). reference='men' (default) or 'women' (reverse decomposition)."""
    X = _X(df)
    m, f = (df["female"] == 0).to_numpy(), (df["female"] == 1).to_numpy()
    w = df["weight"].to_numpy()
    Y = df[y].to_numpy()
    mean_m = np.average(Y[m], weights=w[m])
    mean_f = np.average(Y[f], weights=w[f])
    ref, oth = (m, f) if reference == "men" else (f, m)
    if Y[ref].min() == Y[ref].max():      # reference group identical: no model needed
        p_cf = np.full(oth.sum(), Y[ref][0], dtype=float)
    else:
        lm = LogisticRegression(C=1.0, max_iter=1000).fit(X[ref], Y[ref], sample_weight=w[ref])
        p_cf = lm.predict_proba(X[oth])[:, 1]
    cf = np.average(p_cf, weights=w[oth])
    if reference == "men":                # cf = Pm(Xf)
        return mean_m - mean_f, mean_m - cf, cf - mean_f
    return mean_m - mean_f, cf - mean_f, mean_m - cf   # cf = Pf(Xm)


def run(ind: pd.DataFrame, y: str = "account", n_boot: int = cfg.N_BOOT, reference: str = "men") -> pd.DataFrame:
    tag = y if reference == "men" else f"{y}_womenref"
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    rows = []
    for iso, sub in ind.dropna(subset=[y]).groupby("iso3"):
        if len(sub) < cfg.MIN_COUNTRY_N or sub["female"].nunique() < 2:
            continue
        sub = sub.reset_index(drop=True)
        gap, expl, unex = _decompose(sub, y, reference)
        boots = []
        for _ in range(n_boot):
            b = sub.iloc[rng.integers(0, len(sub), len(sub))]
            if b["female"].nunique() == 2:
                boots.append(_decompose(b.reset_index(drop=True), y, reference))
        boots = np.array(boots)
        rows.append({"iso3": iso, "regime": sub["regime"].iloc[0], "n": len(sub),
                     "gap": gap, "explained": expl, "unexplained": unex,
                     "gap_se": boots[:, 0].std(), "explained_se": boots[:, 1].std(), "unexplained_se": boots[:, 2].std(),
                     "share_explained": expl / gap if abs(gap) > 0.02 else np.nan,
                     "wbl_legal_index": sub.get("wbl_legal_index", pd.Series([np.nan])).iloc[0],
                     "log_gdp_pcap": sub.get("log_gdp_pcap", pd.Series([np.nan])).iloc[0]})
    dec = pd.DataFrame(rows)
    dec.to_csv(cfg.RESULTS_DIR / f"gender_decomposition_{tag}.csv", index=False)

    # pooled summary (economies with a meaningful gap of > 2 pp)
    big = dec[dec["gap"] > 0.02]
    summary = [f"Economies decomposed: {len(dec)}; with gap > 2 pp: {len(big)}",
               f"Mean gap {dec['gap'].mean():.4f}; mean explained {dec['explained'].mean():.4f}; "
               f"mean unexplained {dec['unexplained'].mean():.4f}",
               f"Median share explained (gap > 2 pp): {big['share_explained'].median():.3f}",
               f"Share of economies where explained > 50% of gap: {(big['share_explained'] > 0.5).mean():.3f}"]

    summary.append(f"Aggregate share explained (sum explained / sum gap, gap > 2 pp): "
                   f"{big['explained'].sum() / big['gap'].sum():.3f}")

    # RQ4 meta-regressions on WBL + log GDP; inverse-variance weights (SE floored at 0.005), HC1 SEs
    mr = dec.dropna(subset=["wbl_legal_index", "log_gdp_pcap"])
    meta = []
    if len(mr) >= 15:
        Xm = sm.add_constant(mr[["wbl_legal_index", "log_gdp_pcap"]])
        for comp in ["unexplained", "explained", "gap"]:
            res = sm.WLS(mr[comp], Xm, weights=1 / mr[f"{comp}_se"].clip(lower=0.005) ** 2).fit(cov_type="HC1")
            summary += ["", f"Meta-regression: {comp} (n = {len(mr)} economies)", res.summary().tables[1].as_text()]
            for v in ["wbl_legal_index", "log_gdp_pcap"]:
                meta.append({"component": comp, "term": v, "coef": res.params[v], "se": res.bse[v],
                             "ci_lo": res.conf_int().loc[v, 0], "ci_hi": res.conf_int().loc[v, 1], "p": res.pvalues[v]})
    pd.DataFrame(meta).to_csv(cfg.RESULTS_DIR / f"gender_meta_regression_{tag}.csv", index=False)
    by = dec.groupby("regime")[["gap", "explained", "unexplained"]].mean().round(4)
    by["n"] = dec.groupby("regime").size()
    summary += ["", "Mean components by regime:", by.to_string()]
    with open(cfg.RESULTS_DIR / f"gender_decomposition_{tag}_summary.txt", "w") as f:
        f.write("\n".join(summary))
    print("\n".join(summary[:4]))
    return dec
