"""
Predictive/explanatory layer: LightGBM account-ownership classifier with
economy-grouped CV (generalisation to unseen countries) and SHAP values
(LightGBM pred_contrib) summarised by inclusion regime.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as cfg
from src.dml import LGB


def run(ind: pd.DataFrame):
    feats = [c for c in ["owns_phone", "internet", "female", "age", "educ", "inc_q", "emp_in", "urban",
                         "wbl_legal_index", "log_gdp_pcap"] if c in ind and ind[c].notna().any()]
    df = ind.dropna(subset=["account"]).reset_index(drop=True)
    X, y, w, g = df[feats], df["account"].astype(int), df["weight"], df["iso3"]
    aucs = []
    for tr, te in GroupKFold(cfg.N_FOLDS).split(X, y, g):
        m = LGBMClassifier(**LGB).fit(X.iloc[tr], y.iloc[tr], sample_weight=w.iloc[tr])
        aucs.append(roc_auc_score(y.iloc[te], m.predict_proba(X.iloc[te])[:, 1], sample_weight=w.iloc[te]))
    m = LGBMClassifier(**LGB).fit(X, y, sample_weight=w)
    shap = pd.DataFrame(m.predict_proba(X, pred_contrib=True)[:, :-1], columns=feats)
    by_regime = shap.abs().groupby(df["regime"]).mean()
    by_regime["n"] = df.groupby("regime").size()
    shap.abs().mean().sort_values(ascending=False).to_csv(cfg.RESULTS_DIR / "shap_global.csv", header=["mean_abs_shap"])
    by_regime.round(4).to_csv(cfg.RESULTS_DIR / "shap_by_regime.csv")
    with open(cfg.RESULTS_DIR / "predictive_metrics.txt", "w") as f:
        f.write(f"LightGBM account model, economy-grouped {cfg.N_FOLDS}-fold CV AUC = "
                f"{np.mean(aucs):.4f} +/- {np.std(aucs):.4f} (features: {feats})\n")
    print(f"Predictive AUC (grouped by economy) = {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")
    return {"auc": aucs, "shap_by_regime": by_regime}
