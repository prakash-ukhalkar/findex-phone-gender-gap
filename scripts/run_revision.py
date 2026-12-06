"""Revision stages: extended regimes, regime heterogeneity, LCA barriers, predictive layer, reform panel."""
import shutil
import pandas as pd
import config as cfg
from src import barriers, dml, lca, predictive, reform_panel, regime_extend

R = cfg.RESULTS_DIR
for f in ["dml_heterogeneity.csv", "barrier_profiles_by_regime.csv", "shap_by_regime.csv"]:
    if (R / f).exists() and not (R / f.replace(".csv", "_reference_only.csv")).exists():
        shutil.copy(R / f, R / f.replace(".csv", "_reference_only.csv"))
ind = pd.read_parquet(cfg.PROCESSED_DIR / "individual.parquet").drop(columns="regime")
ra = regime_extend.run(sorted(ind.iso3.unique()))
ind = ind.merge(ra[["iso3", "regime"]], on="iso3", how="left")
ind["regime"] = ind["regime"].fillna("Unassigned")
ind.to_parquet(cfg.PROCESSED_DIR / "individual.parquet")
for tag in ["account", "account_womenref"]:
    f = R / f"gender_decomposition_{tag}.csv"
    d = pd.read_csv(f).drop(columns="regime").merge(ra[["iso3", "regime"]], on="iso3", how="left")
    d.to_csv(f, index=False)
print("== heterogeneity ==")
het = []
reg = ind[~ind.regime.isin(["Unassigned"])]
for y in ["account", "digital_payment"]:
    het.append(dml.heterogeneity(reg, y, "regime", "Digitally mature / bank-led").assign(outcome=y))
old = pd.read_csv(R / "dml_heterogeneity_reference_only.csv")
het.append(old[old.group_var == "wbl_tercile"])
pd.concat(het, ignore_index=True).to_csv(R / "dml_heterogeneity.csv", index=False)
print(pd.concat(het).round(3).to_string())
print("== LCA ==");  lca.run(ind)
print("== k-means robustness =="); barriers.run(ind)
print("== predictive =="); predictive.run(ind)
print("== reform panel =="); reform_panel.run()
