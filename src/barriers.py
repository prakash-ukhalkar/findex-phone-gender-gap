"""RQ5: Barrier profiles of the unbanked (reasons for not having an account)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg


def run(ind: pd.DataFrame, k_range=range(2, 9)):
    bars = [c for c in ind.columns if c.startswith("bar_")]
    if not bars:
        print("No barrier items found; skipping RQ5.")
        return None
    ub = ind[(ind["account"] == 0)].dropna(subset=bars, how="all").copy()
    ub[bars] = ub[bars].fillna(0)
    X = ub[bars].to_numpy(float)
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    samp = rng.choice(len(X), size=min(len(X), 10000), replace=False)
    diag = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=cfg.RANDOM_STATE).fit(X)
        diag.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X[samp], km.labels_[samp])})
    diag = pd.DataFrame(diag)
    k = int(diag.loc[diag["silhouette"].idxmax(), "k"])
    ub["barrier_profile"] = KMeans(n_clusters=k, n_init=10, random_state=cfg.RANDOM_STATE).fit_predict(X)

    def wmean(g):
        return pd.Series(np.average(g[bars + ["female", "owns_phone"]], axis=0, weights=g["weight"]),
                         index=bars + ["female", "owns_phone"])
    prof = ub.groupby("barrier_profile").apply(wmean)
    prof["share_of_unbanked"] = ub.groupby("barrier_profile")["weight"].sum() / ub["weight"].sum()
    by_regime = pd.crosstab(ub["regime"], ub["barrier_profile"], values=ub["weight"], aggfunc="sum", normalize="index")

    diag.to_csv(cfg.RESULTS_DIR / "barrier_k_diagnostics.csv", index=False)
    prof.round(3).to_csv(cfg.RESULTS_DIR / "barrier_profiles.csv")
    by_regime.round(3).to_csv(cfg.RESULTS_DIR / "barrier_profiles_by_regime.csv")
    print(f"Unbanked n={len(ub):,}; k={k} barrier profiles (silhouette {diag['silhouette'].max():.3f})")
    return {"profiles": prof, "by_regime": by_regime}
