# Mobile Phones, Legal Equality and the Gender Gap in Financial Inclusion

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Method](https://img.shields.io/badge/Method-Double%2FDebiased%20ML%20%7C%20Oaxaca--Blinder%20%7C%20Panel%20FE-0b7285)
![License](https://img.shields.io/badge/License-MIT-green)
![Data](https://img.shields.io/badge/Data-Global%20Findex%202025-257de0)

**Individual-level analysis of the 2025 Global Findex (142,414 adults, 139 economies): how strongly phone ownership is associated with account ownership, how the gender gap splits into endowment and unexplained parts, and whether legal gender equality is linked to each part.**

> **Reproduction:** place the Findex microdata in `data/raw/` (see [`data/README.md`](data/README.md)), then
> `python main.py` followed by the steps under [Reproducing the results](#reproducing-the-results).

## Overview

The pipeline addresses five questions:

1. **Connectivity.** What is the association between owning a mobile phone and owning an account, using double/debiased machine learning (DML) with economy fixed effects, and how robust is it to unobserved confounding?
2. **Regimes.** Does the association differ between mobile-money-led, bank-led, emerging, low-inclusion and high-income economies?
3. **Gender gap.** How much of the within-economy gender gap in account ownership is explained by differences in characteristics, using a nonlinear Oaxaca-Blinder decomposition run separately in every economy?
4. **Law and income.** Across economies, is legal gender equality (Women, Business and the Law index) related to the unexplained component and national income to the explained component? Does the legal association hold within economies over time (2011-2024 reform panel)?
5. **Barriers.** Which latent classes of stated barriers characterise the unbanked, and how do they differ by regime and gender?

## Repository structure

```
config.py              settings, variable mapping, paths
main.py                entry point: load, DML, benchmarks, decomposition, barriers, predictive layer
src/
  load.py              harmonise and recode the microdata
  schema_check.py      verify variable names before a run
  dml.py               partially linear DML, robustness values, heterogeneity
  decomposition.py     per-economy decomposition and meta-regression
  meta_controls.py     meta-regressions with extra economy-level controls
  regime_extend.py     assign every economy to an inclusion regime
  reform_panel.py      2011-2024 economy panel (legal reforms and the gap)
  lca.py               latent class model of barriers (weighted EM)
  barriers.py          k-means barrier profiles (robustness)
  predictive.py        gradient boosting with economy-grouped CV and SHAP
  robustness.py        parametric benchmarks with fixed effects
  fetch_panel.py       download World Development Indicators panel controls
  figures.py           publication figures
scripts/               stage runners for the robustness and panel steps
tests/                 synthetic-data smoke test
results/               output tables (CSV/TXT)
figures/               figures (PNG and PDF)
data/                  inputs; see data/README.md
```

## Reproducing the results

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows;  source .venv/bin/activate on Linux/macOS
pip install -r requirements.txt

python -m src.schema_check                 # confirm variable mapping
python main.py                             # 200 bootstrap draws; add --quick for a fast look (30)
python -m src.meta_controls                # meta-regressions with extra controls
python -m src.fetch_panel                  # download panel controls
python -m scripts.run_reverse_decomp       # decomposition with women's coefficients as reference
python -m scripts.run_revision             # regimes for all economies, latent classes, reform panel
python -m src.figures
```

All random seeds are fixed (`RANDOM_STATE = 42`). Cross-fitting uses 5 folds. Small numerical differences can occur across library versions and platforms.

**Smoke test** (synthetic data with a known effect, not findings):

```bash
python tests/make_synthetic.py
FINDEX_SMOKE=1 FINDEX_MICRO=tests/synthetic_findex_micro.csv python main.py --quick
```

On Windows PowerShell set the variables first: `$env:FINDEX_SMOKE=1; $env:FINDEX_MICRO="tests/synthetic_findex_micro.csv"`. Output goes to `tests/smoke_output/` only.

## Analyses and outputs

| Analysis | Method | Main outputs (`results/`) |
|---|---|---|
| Phone ownership and inclusion | DML, LightGBM nuisance models, 5-fold cross-fitting, economy-clustered SEs, Cinelli-Hazlett robustness values | `dml_main.csv` |
| Heterogeneity | DML within regime and WBL tercile; leave-one-region-out | `dml_heterogeneity.csv`, `dml_leave_one_region_out.csv` |
| Parametric benchmarks | Linear probability and logit with economy fixed effects | `robustness_parametric.txt` |
| Gender-gap decomposition | Nonlinear Oaxaca-Blinder per economy, 200 bootstrap draws; men or women as reference | `gender_decomposition_account*.csv` |
| Law and income across economies | Inverse-variance weighted meta-regression, with and without region, labour-force, representation and education controls | `gender_meta_regression_*.csv` |
| Reform panel | Economy and wave fixed effects, placebo lead, long difference | `reform_panel_results.csv` |
| Barrier classes | Weighted latent class model chosen by BIC; k-means as robustness | `lca_*.csv`, `barrier_profiles*.csv` |
| Predictive layer | Gradient boosting, economy-grouped CV, SHAP | `predictive_metrics.txt`, `shap_*.csv` |

## Key results

| Quantity | Estimate |
|---|---|
| Phone ownership and account ownership (DML) | +19.8 percentage points (95% CI 17.2 to 22.4); robustness value 0.70 |
| Phone ownership and digital payment | +20.8 pp (97 economies) |
| Phone ownership and formal saving | +5.7 pp (97 economies) |
| Association by regime (account) | Mobile-money-led 30.5 pp vs bank-led 14.9 pp (difference p < .001) |
| Mean gender gap in account ownership | 6.1 pp; 49% explained (men as reference), 61% (women as reference) |
| Legal equality and the unexplained gap (133 economies) | -0.10 pp per index point (p < .001); -0.05 (p = .07) with region fixed effects |
| Legal reforms within economies, 2011-2024 | -0.10 pp per index point (95% CI -0.26 to 0.05; p = .20) |
| Barriers among the unbanked | 6 latent classes; "no money" is the largest (26%) |

Estimates are associations, not causal effects. Full tables are in `results/`.

## Data

The Global Findex microdata cannot be redistributed and are not included. Download instructions and the other inputs are in [`data/README.md`](data/README.md). Three small reference files (regime typology, GDP per capita, WBL 2025 index) are bundled in `data/external/`.

## How to cite

Ukhalkar, P. (2026). *Mobile phones, legal equality and the gender gap in financial inclusion: analysis code* [Computer software]. https://github.com/prakash-ukhalkar/findex-phone-gender-gap

GitHub also offers a citation from [`CITATION.cff`](CITATION.cff).

## Licence

Code is released under the [MIT License](LICENSE). Input data keep the licences and terms of their original providers (World Bank).

---

<p align="center">Maintained by <a href="https://github.com/prakash-ukhalkar">Prakash Ukhalkar</a> · <a href="https://github.com/prakash-ukhalkar/findex-phone-gender-gap/issues">Issues</a></p>
