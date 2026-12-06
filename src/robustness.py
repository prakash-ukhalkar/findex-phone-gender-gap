"""Parametric benchmarks for the DML estimate: LPM and logit with economy FE, economy-clustered SEs."""
import sys
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src.dml import controls


def run(ind: pd.DataFrame, y: str = "account", d: str = "owns_phone"):
    df = ind.dropna(subset=[y, d]).reset_index(drop=True)
    xc = controls(df, d)
    df = df.dropna(subset=xc).reset_index(drop=True)
    fe = pd.get_dummies(df["iso3"], prefix="c", drop_first=True, dtype=float)
    X = sm.add_constant(pd.concat([df[[d] + xc].astype(float), fe], axis=1))
    grp = df["iso3"].astype("category").cat.codes
    lines = []
    lpm = sm.WLS(df[y], X, weights=df["weight"]).fit(cov_type="cluster", cov_kwds={"groups": grp})
    lines.append(f"LPM + economy FE: {d} = {lpm.params[d]:.4f} (se {lpm.bse[d]:.4f}), n = {len(df):,}")
    unw = sm.OLS(df[y], X).fit(cov_type="cluster", cov_kwds={"groups": grp})
    lines.append(f"Unweighted LPM + economy FE: {d} = {unw.params[d]:.4f} (se {unw.bse[d]:.4f})")
    try:
        lg = sm.GLM(df[y], X, family=sm.families.Binomial(), freq_weights=df["weight"] / df["weight"].mean()) \
            .fit(cov_type="cluster", cov_kwds={"groups": grp})
        p = lg.predict(X)
        ame = (lg.params[d] * p * (1 - p)).mean()
        lines.append(f"Logit + economy FE: coef {lg.params[d]:.4f} (se {lg.bse[d]:.4f}); approx AME = {ame:.4f}")
    except Exception as e:  # perfect separation in tiny samples
        lines.append(f"Logit failed: {e}")
    txt = "\n".join(lines)
    with open(cfg.RESULTS_DIR / "robustness_parametric.txt", "w") as f:
        f.write(txt + "\n")
    print(txt)
    return txt
