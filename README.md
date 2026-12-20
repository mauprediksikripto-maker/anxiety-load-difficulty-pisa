# Mathematics anxiety, processing load and problem difficulty in PISA

Code, simulation models and item-level results for the manuscript
*"How mathematics anxiety relates to processing load and problem difficulty: Evidence from 72 education systems and a cross-cycle replication"* (under review; this repository is anonymised for double-blind review).

The PISA microdata are public but are not redistributed here; `data/README.md` says where to get them.

## What is in this repository

```
code/
  anx_urgency.py      process model of multi-step problem solving (Study 1; conceptual interference, efficiency, urgency)
  anx_v2.py           extended model with a difficulty-dependent decision bound (Section 3.6)
  make_figures.py     draws Figures 1-6 from results/tables (plain matplotlib)
notebooks/
  analysis_log.ipynb  every analysis step in the order it was run (data preparation, item-level models,
                      Rubin pooling, meta-analysis, robustness checks, PISA 2012 replication, model fitting)
results/
  tables/             item-, system- and model-level results (CSV)
  figures/            Figures 1-6 (vector PDF for submission, PNG for viewing)
data/README.md        how to obtain PISA 2022 and PISA 2012
```

## Reproducing the results

```bash
pip install -r requirements.txt
# 1. put the PISA files in data/ (see data/README.md)
# 2. run notebooks/analysis_log.ipynb from top to bottom (one kernel; cells build on earlier ones)
# 3. redraw the figures
python code/make_figures.py
```

`make_figures.py` needs only the CSV files in `results/tables/`, so the figures can be redrawn without the PISA data.
The per-system analysis with ten plausible values is the slowest step; it was run on a machine with 8 GB of memory by loading only the needed columns.

## Result files and where they appear in the manuscript

| File (results/tables/) | Manuscript |
|---|---|
| `model_anxiety_predictions*.csv`, `model_urgency_predictions.csv`, `model_variant4_predictions.csv`, `model_H2_difficulty_proxy.csv`, `model_DIF_flag_rates*.csv` | Table 2, Fig. 2 (Study 1 simulations; DIF flag rates in Section 3.5) |
| `pisa2022_item_demand_proxies.csv`, `pisa2022_item_anxiety_slopes_PV1.csv` | Table 3, Fig. 4 (items and item-level slopes) |
| `pisa2022_by_country_rubin10PV_multi.csv`, `pisa2022_by_country_meta_rubin10PV_multi.csv` | Table 4, Fig. 3, Online Resource 1 Table S4 (per-system estimates, random effects) |
| `pisa2022_tests_rubin10PV.csv`, `pisa2022_H2H3_multiproxy_rubin10PV.csv` | Table 4 and Online Resource 1 Table S1 (pooled estimates, four demand indices) |
| `pisa2022_omission_check_*.csv`, `pisa2022_rapidguess_by_country_PV1.csv` | Section 3.4 (omissions and rapid guessing) |
| `pisa2022_item_slopes_covariates_gender_PV1.csv`, `pisa2022_strengthening_meta_PV1.csv`, `pisa2022_rt_by_correctness_meta_PV1.csv` | Online Resource 1 Table S2 (covariates, gender, demand index, correctness) |
| `pisa2022_DIF_mediansplit_by_country.csv` | Section 3.5 (DIF screens) |
| `grid_conceptual.csv`, `model_conceptual_*.csv`, `grid_v2.csv`, `recovery_v2_data.csv`, `model_v2_*.csv` | Online Resource 1 Table S3, Fig. 5 (fitted models, parameter recovery) |
| `pisa2012_replication_*.csv` | Table 5, Fig. 6, Online Resource 1 Table S4 (PISA 2012 replication) |

Item-level slopes are on the logit scale (accuracy) or log-seconds (response time) per within-system SD of the PISA mathematics anxiety index (ANXMAT), with ability (plausible values) held constant.

## Notes

- The notebook is the analysis as run, including exploratory checks. Paths were made relative; nothing else was changed.
- Predictions for the hypotheses and for the PISA 2012 replication were written in project notes before each analysis but were not registered publicly.
- A permanent public repository with a DOI will replace this one on acceptance.

## Licence

Code: MIT. Result tables and figures: CC BY 4.0. PISA data: © OECD, not redistributed. See `LICENSE`.
