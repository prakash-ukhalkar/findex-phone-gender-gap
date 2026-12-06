"""
SYNTHETIC test data in Findex microdata coding, for smoke-testing the pipeline
ONLY. Contains no real survey responses; never use its outputs as findings.

Built-in truth (to check the estimators recover it):
  - phone ownership raises account probability by +0.10 (+0.18 in Mobile-money led economies)
  - phone ownership is confounded by income quintile
  - women have lower phone ownership and income (compositional gap) plus a
    returns gap that shrinks with the WBL index
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg


def make(n_per=500, out=None, seed=1):
    rng = np.random.default_rng(seed)
    cl = pd.read_csv(cfg.CLUSTERS_CSV)[["iso3", "cluster_label"]].head(40)
    extra = pd.DataFrame({"iso3": ["XAA", "XAB", "XAC", "XAD"], "cluster_label": np.nan})
    cl = pd.concat([cl, extra])
    wbl = pd.read_csv(cfg.WBL_CSV).set_index("iso3")["wbl_legal_index"]
    rows = []
    for _, r in cl.iterrows():
        iso, reg = r["iso3"], r["cluster_label"]
        base = {"Low inclusion": -1.2, "Mobile-money led": -0.3, "Emerging / transitional": -0.6,
                "Digitally mature / bank-led": 0.4}.get(reg, -0.4) + rng.normal(0, 0.3)
        legal = wbl.get(iso, 60.0)
        n = n_per
        female = rng.integers(1, 3, n)                     # 1 female, 2 male
        f = (female == 1)
        age = rng.integers(15, 80, n)
        educ = rng.choice([1, 2, 3], n, p=[.35, .45, .2])
        inc = np.clip(rng.integers(1, 6, n) - (f & (rng.random(n) < .3)), 1, 5)
        emp = np.where(rng.random(n) < np.where(f, .5, .75), 1, 2)
        p_phone = 1 / (1 + np.exp(-(-0.5 + 0.45 * inc + 0.3 * educ - 0.6 * f)))
        phone = rng.random(n) < p_phone
        effect = 0.18 if reg == "Mobile-money led" else 0.10
        lin = base + 0.25 * inc + 0.35 * educ + 0.3 * (emp == 1) - (0.8 - legal / 100) * f
        p_acc = np.clip(1 / (1 + np.exp(-lin)) + effect * phone, 0, 1)
        acc = (rng.random(n) < p_acc).astype(int)
        inactive = np.where(acc == 1, np.where(rng.random(n) < .2, 1, 2), np.nan)
        digpay = np.where(acc == 1, (rng.random(n) < .7 + .1 * phone).astype(int), 0)
        saved = np.where(acc == 1, np.where(rng.random(n) < .4, 1, 2), 2)
        internet = np.where(phone & (rng.random(n) < .7), 1, 2)
        d = {"economy": iso, "economycode": iso, "regionwb": reg if isinstance(reg, str) else "Other",
             "wgt": rng.uniform(.5, 1.5, n), "female": female, "age": age, "educ": educ, "inc_q": inc,
             "emp_in": emp, "account": acc, "fin_inactive": inactive, "anydigpayment": digpay,
             "fin17a": saved, "mobileowner": np.where(phone, 1, 2), "internetaccess": internet}
        for j, b in enumerate("abcdefgh"):
            pr = [.2, .25, .15, .1, .03, .55, .2, .1][j] * (1.5 if (reg == "Low inclusion" and b in "ac") else 1)
            d[f"fin11{b}"] = np.where(acc == 0, np.where(rng.random(n) < pr, 1, 2), np.nan)
        rows.append(pd.DataFrame(d))
    df = pd.concat(rows, ignore_index=True)
    out = out or (cfg.ROOT / "tests" / "synthetic_findex_micro.csv")
    df.to_csv(out, index=False)
    print(f"Synthetic file: {out} ({len(df):,} rows, {df['economycode'].nunique()} economies)")
    return out


if __name__ == "__main__":
    make()
