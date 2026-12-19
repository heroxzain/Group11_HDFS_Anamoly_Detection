# Machine Learning-Based IT System Log Anomaly Detection and Early Warning System

Supervised machine learning pipeline for detecting anomalous block sessions in the LogHub `HDFS_v1` dataset.

**Course:** Data Science
**Group:** Group 11  
**Members:**
- Muhammad Hammad Malik (`F24608004`)
- Ali Asghar Hussain (`F24608064`)
- Muhammad Zain Alvi (`F24608040`)
- Syed Mohsin Ali Shah (`F24608050`)
- Chaudhry Muhammad Ibrahim (`F24608031`)

---

## Description

Distributed storage clusters like HDFS emit millions of unstructured log lines grouped by `BlockId`. Manually inspecting failed block lifecycles does not scale, and severe class imbalance (97.07% Normal vs. 2.93% Anomaly across 575,061 sessions) makes raw accuracy misleading.

This repository covers our end-to-end workflow across course milestones:
- **Assignment 3 (Completed):** Problem formulation, stakeholder analysis, 10-point data quality audit, and exploratory data analysis.
- **Assignment 4 (Current):** Repeatable leakage-free preprocessing (`E1`–`E29` plus 5 session-level statistical features), stratified 70/15/15 splitting (`random_state=42`), validation-set tuning for Logistic Regression and Random Forest against a Majority Class baseline, untouched test evaluation, feature importance, error analysis, and a raw-vs-engineered feature ablation.

## Repository Structure

```text
Group11_HDFS_Anamoly_Detection/
├── data/                                    # Place LogHub HDFS_v1 CSV files here (gitignored)
├── results/                                 # Generated CSVs, plots, and saved models
│   ├── figures/                             # Results of Assignment 3
├── src/
│   ├── eda_pipeline.py                      # Assignment 3 EDA script
│   └── hdfs_pipeline.py                     # Assignment 4 clean CLI pipeline
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

Download from [LogHub HDFS_v1](https://github.com/logpai/loghub/tree/master/HDFS) (optional sequence archive from [Loglizer](https://github.com/logpai/loglizer/tree/master/data/HDFS)). Raw datasets are excluded from Git because of their size.

Required files for Assignment 4 modeling:
- `Event_occurrence_matrix.csv` — 575,061 block sessions with counts `E1`–`E29` (`Label` and `Type` are checked for concordance and excluded from model inputs to prevent leakage).
- `anomaly_label.csv` — ground-truth `Normal` / `Anomaly` labels keyed by `BlockId`.

Optional files used in Assignment 3 EDA:
- `HDFS.log_templates.csv` — 29 Drain-parsed log templates (`E1`–`E29`).
- `Event_traces.csv` / `HDFS.npz` — ordered event sequences and inter-event timing intervals.

## Installation

**Local environment (Python 3.10+):**
```bash
git clone https://github.com/heroxzain/Group11_HDFS_Anamoly_Detection.git
cd Group11_HDFS_Anamoly_Detection
python3 -m venv venv
# Linux: 
    source venv/bin/activate   
# Windows: 
    source venv\Scripts\activate
pip install -r requirements.txt
```

## Google Colab: (Live Links)
* [Assignment 3](https://colab.research.google.com/drive/1rHCvuoIwrzdnAgCGfSkjXFHujWQ2sr6Q)
* [Assignment 4](https://colab.research.google.com/drive/1E7W0hicJ5CIvsIBc6VEii7C15Mt05YJf)

## Usage

**Option A — Command line (local):**
Place `Event_occurrence_matrix.csv` and `anomaly_label.csv` inside `data/`, then run:
```bash
python src/hdfs_pipeline.py --data-dir data --out-dir results
```
Optional flags: `--skip-ablation` (faster run) and `--no-save-models` (skip `.pkl` dumps).

**Option B — Google Colab:**
Open `Assignment 4` on Colab and select **Runtime → Run all**. Upload only `Event_occurrence_matrix.csv` and `anomaly_label.csv` when prompted. All CSVs, PNG plots, and model files are saved under `results/` and downloaded as `results.zip`.

**Generated outputs (`results/`):**
- `model_comparison.csv` — test metrics, TN/FP/FN/TP, runtime, selected configs, and thresholds
- `feature_importance.csv` — Random Forest feature rankings
- `error_summary.csv` & `error_samples.csv` — false-positive/false-negative counts and sample rows
- `ablation_raw_vs_engineered.csv` — validation-set check comparing 29 raw vs. 34 raw+engineered features
- `confusion_matrices.png`, `precision_recall_curve.png`, `feature_importance.png`
- `models/*.pkl` — saved `joblib` models and thresholds (gitignored)

## Current Results (Assignment 4 Test Set)

Evaluated on the untouched stratified test split (86,260 sessions: 83,734 Normal, 2,526 Anomaly; `random_state=42`). Figures below are taken from Section 4.3 of the Assignment 4 report; exact selected hyperparameters, thresholds, and inference times are recorded in `results/model_comparison.csv` upon running the notebook.

| Model | Accuracy | Precision | Recall | F1-Score | PR-AUC | FPR | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Majority Class Baseline | 0.9707 | 0.0000 | 0.0000 | 0.0000 | 0.0293 | 0.0000 | 0.0582 |
| Logistic Regression | 0.9998 | 0.9945 | 0.9992 | 0.9968 | 0.9984 | 0.0002 | 13.2236 |
| Random Forest | 0.9999 | 0.9988 | 0.9984 | 0.9986 | 0.9995 | 0.0000 | 44.8729 |

## Roadmap

- Run the updated notebook end-to-end to refresh `results/` (including exact confusion counts, PR curve, feature importances, and the 29-vs-34 feature ablation table).
- Test `log1p` scaling for Logistic Regression and evaluate ordered-sequence prefix early warning using `Event_traces.csv`.
- Build a lightweight monitoring dashboard view for reviewing flagged block sessions.

## Authors and Acknowledgment

**NUTECH — BS Software Engineering (Batch 2024), CS-462 Data Science, Fall 2026**
Instructor: Lec. Syeda Hafsa Ali

| Member | Registration No. |
| :--- | :--- |
| Muhammad Hammad Malik | F24608004 |
| Ali Asghar Hussain | F24608064 |
| Muhammad Zain Alvi | F24608040 |
| Syed Mohsin Ali Shah | F24608050 |
| Choudhary Muhammad Ibrahim | F24608031 |

Dataset credit: LogHub `HDFS_v1` (Xu et al., SOSP 2009; Zhu et al., ISSRE 2023) and Loglizer (`logpai`).

## References and Research Papers
1. Xu, W., Huang, L., Fox, A., Patterson, D., & Jordan, M. I. (2009). *Detecting large-scale system problems by mining console logs*. SOSP 2009.
2. Zhu, J., He, S., He, P., Liu, J., & Lyu, M. R. (2023). *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics*. ISSRE 2023.
3. He, S., Zhu, J., He, P., & Lyu, M. R. (2016). *Experience Report: System Log Analysis for Anomaly Detection*. ISSRE 2016 (Loglizer).
