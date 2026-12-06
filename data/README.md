# Data

Files in `raw/` and `processed/` are not tracked. To reproduce the analysis, download the inputs below into `data/raw/`.

| File | Source |
|---|---|
| Global Findex 2025 individual-level microdata (`.dta`, extract to `data/raw/micro_2025/`) | World Bank Microdata Library, study WLD_2024_FINDEX_v02_M, https://microdata.worldbank.org/catalog/7860 (free registration; redistribution is not permitted) |
| `GlobalFindexDatabase2025.dta` (country-level, 2011-2024) | World Bank, Global Findex Database 2025 |
| `wdi_panel/wbl_panel_owid.csv` (Women, Business and the Law index 1.0, 1970-2023) | World Bank, via Our World in Data |
| `wdi_panel/wdi_panel.csv` | World Development Indicators; `python -m src.fetch_panel` downloads it |
| `female_lfp.csv`, `women_parliament.csv` | World Development Indicators (SL.TLF.CACT.FE.ZS, SG.GEN.PARL.ZS), World Bank API |

## Bundled reference files (`external/`, tracked)

| File | Content |
|---|---|
| `country_clusters_2024.csv` | Reference inclusion-regime typology: k-means (k = 4) on seven standardized country-level indicators for 2024 |
| `gdp_percapita_ppp_2024.csv` | GDP per capita, PPP, 2024 (World Bank) |
| `wbl_legal_index_2025.csv` | Women, Business and the Law Legal Framework Index, 2025 (World Bank) |

Variable names and codings for the microdata are mapped in `config.py`; run `python -m src.schema_check` to verify them against your file.
