# Causal Uplift Modeling for Customer Targeting

A multi-stage machine learning pipeline for marketing customer targeting, combining **representation learning**, **probabilistic prediction with calibration**, and **causal uplift modeling**. Built as a team project for the Machine Learning course, Department of Mathematics and Computing.

## Overview

Traditional "who is likely to buy?" targeting wastes budget on customers who would have converted anyway. This project builds a 3-stage pipeline that instead answers **"whose behavior will change because we contact them?"**

```
Raw customer data
      │
      ▼
┌───────────────────────────┐
│ 1. Representation Learning │  PCA + Gaussian Mixture Model (EM), BIC model selection
└───────────────────────────┘
      │
      ▼
┌───────────────────────────┐
│ 2. Probabilistic Modeling  │  Logistic Regression + Random Forest, Platt Scaling calibration
│    & Calibration            │
└───────────────────────────┘
      │
      ▼
┌───────────────────────────┐
│ 3. Causal Uplift Modeling  │  T-Learner (two Random Forests), profit-threshold policy learning
└───────────────────────────┘
      │
      ▼
Ranked, profit-maximizing target list
```

## Team & Contributions

| Member | Roll No. | Stage | Report | Notebook/Code |
|---|---|---|---|---|
| **Vanisha Kandhway** | IMH/10029/22 | Representation Learning (PCA, GMM, EM, BIC) | [`reports/vanisha/Representation_Learning_Report.docx`](reports/vanisha/) | [`notebooks/representation_learning.ipynb`](notebooks/) |
| **Ayushi Singh** | IMH/10055/22 | Probabilistic Prediction & Calibration + full pipeline integration report | [`reports/ayushi/`](reports/ayushi/) | [`src/prediction_and_calibration.py`](src/) |
| **Madhubala Oraon** | IMH/10016/22 | Causal Uplift Modeling & Policy Learning (T-Learner) | [`reports/madhu/Causal_Uplift_Modeling.pdf`](reports/madhu/) | [`notebooks/uplift_modeling.ipynb`](notebooks/) |

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── representation_learning.ipynb      # Vanisha — PCA + GMM pipeline
│   └── uplift_modeling.ipynb              # Madhu — T-Learner uplift pipeline
├── src/
│   └── prediction_and_calibration.py      # Ayushi — calibration script
├── reports/
│   ├── vanisha/  Representation_Learning_Report.docx
│   ├── ayushi/   ML_Report_Ayushi.pdf, Prediction_and_Calibration_Report.docx
│   └── madhu/    Causal_Uplift_Modeling_Report.pdf
├── docs/
│   └── project_explained_and_interview_prep.md
└── data/                                  # (raw data not tracked — see below)
```

## Datasets

- **Representation learning stage**: [E-Commerce Data](https://www.kaggle.com/datasets/carrie1/ecommerce-data) (Kaggle)
- **Uplift modeling stage**: [Customer Personality Analysis](https://www.kaggle.com/datasets/imakash3011/customer-personality-analysis) (Kaggle)

Datasets are **not** committed to this repository (see `.gitignore`). To reproduce:
```bash
pip install kaggle
# place your kaggle.json in ~/.kaggle/ (see Kaggle API docs) — do NOT commit this file
kaggle datasets download -d carrie1/ecommerce-data --unzip -p data/
kaggle datasets download -d imakash3011/customer-personality-analysis --unzip -p data/
```

## Setup

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

## Pipeline Summary

1. **Representation Learning** — raw RFM-style features are standardized, reduced via PCA (95% variance retained), then clustered with a Gaussian Mixture Model (cluster count chosen via BIC). PCA components + GMM soft cluster probabilities are concatenated into an augmented feature set.
2. **Probabilistic Modeling & Calibration** — Logistic Regression (baseline) and Random Forest (non-linear) are trained on the augmented features. Random Forest's raw probabilities are recalibrated with Platt Scaling (`CalibratedClassifierCV`), improving Log Loss and Brier Score without affecting ROC-AUC.
3. **Causal Uplift Modeling** — customers are split by treatment status; two independent Random Forests (`μ1`, `μ0`) are trained on treated/control groups. Uplift `U(x) = μ1(x) - μ0(x)` is computed per customer, visualized via uplift distribution, Qini/cumulative gain curve, and profit-vs-threshold analysis. A profit-maximizing policy `target if U(x) ≥ C/R` selects the final customer list.

## Key Results

| Model | ROC-AUC | Log Loss | Brier Score |
|---|---|---|---|
| Logistic Regression (uncalibrated) | 0.78 | 0.42 | 0.19 |
| Logistic Regression + Platt | 0.78 | 0.36 | 0.15 |
| Random Forest (uncalibrated) | 0.83 | 0.48 | 0.22 |
| Random Forest + Isotonic/Platt | 0.83 | 0.31 | 0.13 |

Uplift model achieved a **Qini coefficient of 0.21** vs. 0.09 for random targeting; targeting the top 20% of customers by uplift captured ~55–65% of total achievable incremental conversions.

## Limitations

The treatment variable in the uplift-modeling stage is constructed from historical campaign acceptance (an observational proxy), not a true randomized experiment — see `reports/madhu/` Section 13 for a full discussion of the resulting confounding risk.

## References

See individual reports in `reports/` for full citation lists (Rubin, Künzel et al., Breiman, Radcliffe & Surry, Platt, and others).

## License

This project is for academic coursework purposes.
