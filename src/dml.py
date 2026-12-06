"""
RQ1/RQ2: Double/debiased ML (partially linear model) for the effect of phone
ownership on financial-inclusion outcomes, with economy fixed effects,
economy-clustered standard errors, Cinelli-Hazlett sensitivity analysis and
heterogeneity by inclusion regime and WBL tercile.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy import stats
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

LGB = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=50,
           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
           random_state=cfg.RANDOM_STATE)


def controls(df: pd.DataFrame, treatment: str) -> list[str]:
    cols = [c for c in cfg.CONTROLS_NUM + cfg.CONTROLS_BIN if c in df and df[c].notna().any()]
    if treatment != "internet" and "internet" in cols:
        cols.remove("internet")   # internet is a mediator of phone ownership, not a confounder
    return cols


def _design(df, xcols):
    X = df[xcols].copy()
    X["country"] = df["iso3"].astype("category").cat.codes   # economy fixed effects
    return X


def dml_plr(df: pd.DataFrame, y: str, d: str = "owns_phone", n_folds: int = cfg.N_FOLDS) -> dict:
    df = df.dropna(subset=[y, d]).reset_index(drop=True)
    xcols = controls(df, d)
    X, Y, D, w = _design(df, xcols), df[y].to_numpy(float), df[d].to_numpy(float), df["weight"].to_numpy(float)
    ry, rd = np.zeros(len(df)), np.zeros(len(df))
    kf = KFold(n_folds, shuffle=True, random_state=cfg.RANDOM_STATE)
    for tr, te in kf.split(X):
        my = LGBMRegressor(**LGB).fit(X.iloc[tr], Y[tr], sample_weight=w[tr], categorical_feature=["country"])
        md = LGBMClassifier(**LGB).fit(X.iloc[tr], D[tr], sample_weight=w[tr], categorical_feature=["country"])
        ry[te] = Y[te] - my.predict(X.iloc[te])
        rd[te] = D[te] - np.clip(md.predict_proba(X.iloc[te])[:, 1], 0.01, 0.99)
    theta = np.sum(w * rd * ry) / np.sum(w * rd ** 2)
    psi = w * (ry - theta * rd) * rd
    g = df["iso3"].to_numpy()
    psi_g = pd.Series(psi).groupby(g).sum().to_numpy()
    n_g = len(psi_g)
    se = np.sqrt(np.sum(psi_g ** 2) * n_g / (n_g - 1)) / np.sum(w * rd ** 2)
    t = theta / se
    df_res = n_g - 1
    return {"outcome": y, "treatment": d, "n": len(df), "n_economies": n_g, "theta": theta, "se": se,
            "t": t, "p": 2 * stats.t.sf(abs(t), df_res), "ci_lo": theta - 1.96 * se, "ci_hi": theta + 1.96 * se,
            **robustness_value(t, df_res), "benchmark_income": benchmark_partial_r2(df, y, d, xcols, "inc_q")}


def robustness_value(t: float, dof: int, alpha: float = 0.05) -> dict:
    """Cinelli & Hazlett (2020) robustness values (q = 1)."""
    f = abs(t) / np.sqrt(dof)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    fa = f - stats.t.ppf(1 - alpha / 2, dof - 1) / np.sqrt(dof - 1)
    rva = 0.5 * (np.sqrt(fa ** 4 + 4 * fa ** 2) - fa ** 2) if fa > 0 else 0.0
    return {"RV": rv, "RV_alpha05": rva}


def benchmark_partial_r2(df, y, d, xcols, bench) -> dict:
    """Partial R2 of a benchmark covariate with D and with Y (within-economy OLS), for comparison with RV."""
    import statsmodels.api as sm
    cols = [y, d] + xcols
    df = df.dropna(subset=cols)          # OLS benchmark needs complete cases (LightGBM did not)
    dm = df[cols].astype(float) - df.groupby("iso3")[cols].transform("mean").astype(float)
    out = {}
    for target, others in [(d, [c for c in xcols]), (y, [d] + xcols)]:
        res = sm.WLS(dm[target], dm[others], weights=df["weight"]).fit()
        tb = res.tvalues[bench]
        out[f"partial_r2_{'D' if target == d else 'Y'}"] = tb ** 2 / (tb ** 2 + res.df_resid)
    return out


def heterogeneity(df: pd.DataFrame, y: str, by: str, ref: str) -> pd.DataFrame:
    rows = []
    for lvl, sub in df.groupby(by):
        if sub["iso3"].nunique() < 3 or len(sub) < 2000:
            continue
        r = dml_plr(sub, y)
        rows.append({"group_var": by, "group": lvl, **{k: r[k] for k in ["n", "n_economies", "theta", "se", "ci_lo", "ci_hi", "p"]}})
    het = pd.DataFrame(rows)
    if ref in set(het["group"]):
        b = het.set_index("group").loc[ref]
        het["diff_vs_ref"] = het["theta"] - b["theta"]
        het["z_diff"] = het["diff_vs_ref"] / np.sqrt(het["se"] ** 2 + b["se"] ** 2)
        het["p_diff"] = 2 * stats.norm.sf(het["z_diff"].abs())
        het["reference"] = ref
    return het


def run(ind: pd.DataFrame) -> dict:
    main = []
    for y in [o for o in cfg.OUTCOMES if o in ind and ind[o].notna().sum() > 1000]:
        r = dml_plr(ind, y)
        main.append({k: v for k, v in r.items() if k != "benchmark_income"} | r["benchmark_income"])
        print(f"DML {y:16s} theta={r['theta']:.4f} (se {r['se']:.4f}), RV={r['RV']:.3f}")
    if "internet" in ind and ind["internet"].notna().sum() > 1000:
        r = dml_plr(ind, "account", d="internet")
        main.append({k: v for k, v in r.items() if k != "benchmark_income"} | r["benchmark_income"])
    main = pd.DataFrame(main)
    main.to_csv(cfg.RESULTS_DIR / "dml_main.csv", index=False)

    het = []
    regimes = ind[~ind["regime"].isin(["Unclassified", "Unassigned"])]
    for y in ["account", "digital_payment"]:
        if y in ind:
            het.append(heterogeneity(regimes, y, "regime", "Digitally mature / bank-led").assign(outcome=y))
            if "wbl_legal_index" in ind and ind["wbl_legal_index"].notna().any():
                t = ind.dropna(subset=["wbl_legal_index"]).copy()
                cuts = t.groupby("iso3")["wbl_legal_index"].first().quantile([1 / 3, 2 / 3]).to_numpy()
                t["wbl_tercile"] = pd.cut(t["wbl_legal_index"], [-np.inf, *cuts, np.inf], labels=["Low WBL", "Mid WBL", "High WBL"]).astype(str)
                het.append(heterogeneity(t, y, "wbl_tercile", "High WBL").assign(outcome=y))
    het = pd.concat(het, ignore_index=True) if het else pd.DataFrame()
    het.to_csv(cfg.RESULTS_DIR / "dml_heterogeneity.csv", index=False)

    # leave-one-region-out stability for the account outcome
    loro = []
    if "region" in ind:
        for reg in ind["region"].dropna().unique():
            r = dml_plr(ind[ind["region"] != reg], "account")
            loro.append({"dropped_region": reg, "theta": r["theta"], "se": r["se"]})
    pd.DataFrame(loro).to_csv(cfg.RESULTS_DIR / "dml_leave_one_region_out.csv", index=False)
    return {"main": main, "het": het}
