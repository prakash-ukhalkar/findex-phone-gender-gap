"""
RQ5 (main specification): latent class analysis of the barriers reported by the unbanked.

Weighted Bernoulli mixture estimated by EM (equivalent to poLCA for binary items), 20 random starts per K,
K chosen by BIC (sample-size from the unweighted n, weights normalised to mean 1). Classes are ordered by size.
K-means profiles (src/barriers.py) are kept as a robustness check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg

EPS = 1e-6


def em(X, w, K, rng, iters=500, tol=1e-7):
    n, J = X.shape
    pi = np.full(K, 1 / K)
    th = rng.uniform(0.15, 0.85, (K, J))
    ll_old = -np.inf
    for _ in range(iters):
        lp = np.log(pi) + X @ np.log(th).T + (1 - X) @ np.log(1 - th).T
        m = lp.max(1, keepdims=True)
        lik = np.exp(lp - m)
        s = lik.sum(1, keepdims=True)
        ll = np.sum(w * (np.log(s[:, 0]) + m[:, 0]))
        r = lik / s
        rw = r * w[:, None]
        nk = rw.sum(0)
        pi = nk / nk.sum()
        th = np.clip((rw.T @ X) / nk[:, None], EPS, 1 - EPS)
        if abs(ll - ll_old) < tol * abs(ll):
            break
        ll_old = ll
    return ll, pi, th, r


def fit(X, w, K, starts=20, seed=cfg.RANDOM_STATE):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        res = em(X, w, K, rng)
        if best is None or res[0] > best[0]:
            best = res
    return best


def run(ind: pd.DataFrame, k_range=range(1, 9)):
    bars = [c for c in ind.columns if c.startswith("bar_")]
    ub = ind[ind["account"] == 0].dropna(subset=bars, how="all").copy()
    ub[bars] = ub[bars].fillna(0)
    X = ub[bars].to_numpy(float)
    w = (ub["weight"] / ub["weight"].mean()).to_numpy(float)
    n, J = X.shape
    diag, fits = [], {}
    for K in k_range:
        ll, pi, th, r = fit(X, w, K)
        p = K * J + K - 1
        ent = 1 - (-np.sum(r * np.log(r + 1e-12)) / (n * np.log(K))) if K > 1 else 1.0
        diag.append({"K": K, "loglik": ll, "n_params": p, "BIC": -2 * ll + p * np.log(n),
                     "AIC": -2 * ll + 2 * p, "entropy": ent, "min_class_share": pi.min()})
        fits[K] = (pi, th, r)
        print(f"LCA K={K}: BIC={diag[-1]['BIC']:.0f} entropy={ent:.3f}")
    diag = pd.DataFrame(diag)
    # BIC choice, requiring every class to hold at least 5% of the unbanked (interpretability floor)
    ok = diag[diag.min_class_share >= 0.05]
    K = int(ok.loc[ok.BIC.idxmin(), "K"])
    pi, th, r = fits[K]
    order = np.argsort(-pi)
    cls = np.argsort(order)[r.argmax(1)]
    ub["lca_class"] = cls
    prof = pd.DataFrame(th[order], columns=bars)
    prof["share_of_unbanked"] = pi[order]
    prof["female"] = [np.average(ub.female[cls == k], weights=ub.weight[cls == k]) for k in range(K)]
    prof["owns_phone"] = [np.average(ub.owns_phone[cls == k], weights=ub.weight[cls == k]) for k in range(K)]
    prof.index.name = "class"
    by_regime = pd.crosstab(ub["regime"], ub["lca_class"], values=ub["weight"], aggfunc="sum", normalize="index")
    by_gender = pd.crosstab(ub["female"], ub["lca_class"], values=ub["weight"], aggfunc="sum", normalize="index")
    diag.to_csv(cfg.RESULTS_DIR / "lca_diagnostics.csv", index=False)
    prof.round(3).to_csv(cfg.RESULTS_DIR / "lca_profiles.csv")
    by_regime.round(3).to_csv(cfg.RESULTS_DIR / "lca_by_regime.csv")
    by_gender.round(3).to_csv(cfg.RESULTS_DIR / "lca_by_gender.csv")
    print(f"Chosen K={K}"); print(prof.round(2).to_string())
    return {"K": K, "profiles": prof}
