"""
Individual-level Global Findex 2025 pipeline.

    python -m src.schema_check     # 1. after downloading: verify variable mapping
    python main.py                 # 2. run everything
    python main.py --quick         #    fewer bootstrap draws, for a fast first look
"""
import sys
import time

import pandas as pd

import config as cfg
from src import barriers, decomposition, dml, load, predictive, robustness


def main():
    quick = "--quick" in sys.argv
    t0 = time.time()
    ind = load.run(save=True)

    print("\n== Descriptives ==")
    import numpy as np
    cols = [c for c in cfg.OUTCOMES + ["owns_phone", "internet"] if c in ind]
    desc = ind.groupby(["regime", "female"]).apply(lambda g: pd.Series(
        {c: np.average(g[c].dropna(), weights=g.loc[g[c].notna(), "weight"]) if g[c].notna().any() else np.nan
         for c in cols})).round(3)
    desc.to_csv(cfg.RESULTS_DIR / "descriptives_by_regime_gender.csv")
    print(desc)

    print("\n== RQ1/RQ2: DML ==")
    dml.run(ind)
    print("\n== Robustness: parametric FE models ==")
    robustness.run(ind)
    print("\n== RQ3/RQ4: gender-gap decomposition ==")
    decomposition.run(ind, "account", n_boot=30 if quick else cfg.N_BOOT)
    print("\n== RQ5: barrier profiles ==")
    barriers.run(ind)
    print("\n== Predictive layer ==")
    predictive.run(ind)
    print(f"\nDone in {time.time() - t0:.0f}s. Results in {cfg.RESULTS_DIR}")


if __name__ == "__main__":
    main()
