# Detecting Trade-Based Financial Irregularities Through Anomaly Detection in Bilateral Trade Data

Bachelor dissertation (B.Sc. Computer Science, GISMA University of Applied Sciences, 2026) by Abd Alrazak Altushani.

When a country exports goods, both the exporter and the importer report the value of the same trade flow to the UN. Large, unexplained differences between these "mirror" reports can indicate trade misinvoicing, a core technique of trade-based money laundering. This project formulates mirror-trade screening as a **supervised machine-learning problem**: models learn to predict what the importing country should report, and flows whose reported value is far from the prediction are flagged as suspicious. Detection is evaluated by planting synthetic misinvoicing of known size into an unseen test year.

## Data
- **Source:** [UN Comtrade](https://comtradeplus.un.org) (United Nations Statistics Division), retrieved via the official `comtradeapicall` package
- **Scope:** gold (HS 7108) and electronics (HS 85), 27 major economies, annual data 2019–2023
- **Result:** 5,095 cleaned mirror pairs (`data/mirror_pairs.csv`)

## Method
1. Download and clean Comtrade data; keep headline totals, remove aggregates, zeros and duplicates
2. Build mirror pairs (exporter report + importer report of the same flow), adjust imports for CIF/FOB (÷ 1.06), flag transit hubs
3. Train Ridge regression, random forest and gradient boosting on **2019–2022**, test on **2023** (temporal split, no random split)
4. Plant misinvoicing (±25%, ±50%, 2×, 3×) in 10% of 2023 flows, rank flows by prediction error, repeat 30×
5. Evaluate with R², MAE, RMSE, AUC, PR-AUC, precision, recall and F1; run robustness checks

## Key results (2023 test set)
| Model | R² | Detection AUC (3× manipulation) |
|---|---|---|
| Gradient boosting | 0.937 | 0.876 |
| Random forest | 0.928 | 0.863 |
| Ridge regression | 0.868 | 0.738 |
| Mirror-gap rule (baseline) | 0.717 | 0.741 |

Manipulations of around ±25% are close to undetectable for all methods, because they are smaller than the natural noise in aggregated trade statistics.

## Repository structure
```
notebooks/
  Notebook_1_Download_and_Clean.ipynb     # data acquisition, cleaning, mirror pairs
  Notebook_2_Models_and_Detection.ipynb   # models, detection experiment, robustness, figures
src/
  analysis.py                             # main analysis as a script
  robustness.py                           # robustness checks as a script
data/
  mirror_pairs.csv                        # cleaned dataset (5,095 mirror pairs)
results/                                  # all result tables (CSV) and figures (PNG)
requirements.txt
```

## How to reproduce
**Option A: Google Colab (no installation)**
1. Open `notebooks/Notebook_2_Models_and_Detection.ipynb` in [Google Colab](https://colab.research.google.com) (File → Upload notebook)
2. Runtime → Run all, and upload `data/mirror_pairs.csv` when asked
3. All tables and figures are produced in `out/` and downloaded as a zip

To rebuild the dataset from scratch, run `Notebook_1_Download_and_Clean.ipynb`. It requires a free UN Comtrade API subscription key (comtradeplus.un.org).

**Option B: local Python**
```bash
pip install -r requirements.txt
python src/analysis.py data/mirror_pairs.csv results
python src/robustness.py data/mirror_pairs.csv results
```
All random processes use fixed seeds, so the results are reproducible.

## Data attribution
Trade data © United Nations, UN Comtrade Database, United Nations Statistics Division. The dataset in this repository is a processed extract used for academic research.
