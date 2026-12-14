# ScorePredict — Student Performance Score Predictor & Academic Risk Assessment System

[![GitHub Repository](https://img.shields.io/badge/GitHub-anshuman--rai--cse%2Fstudent--score--predictor-181717?style=flat&logo=github)](https://github.com/anshuman-rai-cse/student-score-predictor)
[![Author](https://img.shields.io/badge/Author-Anshuman%20Rai-5B3FD6?style=flat)](https://github.com/anshuman-rai-cse)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/React-18.3-61DAFB?style=flat&logo=react&logoColor=black)](https://react.dev/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?style=flat&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

> **Repository:** [https://github.com/anshuman-rai-cse/student-score-predictor](https://github.com/anshuman-rai-cse/student-score-predictor)  
> **Built by:** [Anshuman Rai](https://github.com/anshuman-rai-cse) (`B.Tech CSE`)

**ScorePredict** is an explainable, end-to-end academic machine learning engineering application built with **Python**, **Scikit-learn**, **FastAPI**, and **React**. Instead of relying on opaque "black-box" estimates or merging incompatible educational datasets, it pairs a transparent **Multiple Linear Regression** score estimator with an independent **Class-Weighted Logistic Regression** early-warning risk screener—and validates synthetic low-score data augmentation inside an isolated **4-Feature** experimental pipeline.

---

## Table of Contents

- [Why Dual-Module Architecture?](#why-dual-module-architecture)
- [Core Modules & Features](#core-modules--features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Datasets & Preprocessing](#datasets--preprocessing)
- [Mathematical Formulations & Verified Metrics](#mathematical-formulations--verified-metrics)
- [Additional 4-Feature Synthetic Augmentation Study](#additional-4-feature-synthetic-augmentation-study)
- [Quick Start & Local Setup](#quick-start--local-setup)
- [API Reference](#api-reference)
- [Repository Structure & Documentation](#repository-structure--documentation)
- [Limitations, Ethics & Future Scope](#limitations-ethics--future-scope)
- [Dataset Citations & Author](#dataset-citations--author)

---

## Why Dual-Module Architecture?

During exploratory data analysis of the primary Kaggle dataset (`StudentPerformanceFactors.csv`, `6,606` cleaned rows), empirical auditing revealed a critical constraint:

- **Zero records score below `55` marks** (`min = 55.0`, `mean = 67.23`, `std = 3.87`), and only `42` rows (`0.64%`) exceed `80`.
- Training a single regression model on this cohort and labeling low predictions as "At Risk" would be statistically invalid because the model has never observed a failing student.
- Meanwhile, naively merging external failing-heavy datasets introduces feature fabrication, scale mismatch (`0–100` vs `0–20`), and population distortion.

**ScorePredict solves this cleanly through strict architectural separation:**

1. **Module 1 (Primary) — Examination Score Prediction (`/predict`):** Upgraded from a 5-feature baseline (`R² = 0.6584`, `MAE = 1.3242` marks) to an 8-feature **Multiple Linear Regression** pipeline (`R² = 0.7515`, `MAE = 0.9097` marks) with exact mathematical factor decomposition (`Baseline + Σ Contributions = Predicted Score`) and live counterfactual **What-If** simulations.
2. **Module 2 (Experimental Companion) — Academic Risk Screening (`/risk-assessment`):** An independent **Class-Weighted Logistic Regression** classifier trained on `395` **UCI Student Performance (Mathematics)** records (`32.91%` failure prevalence, `G3 < 10`), strictly excluding interim grades `G1` and `G2` to act as a genuine pre-examination early-warning aid (`73.08%` Recall, `72.39%` Balanced Accuracy, `0.7565` ROC-AUC at threshold `0.45`).
3. **Additional 4-Feature Harmonized Study (`backend/experimental/`):** An isolated controlled experiment evaluating whether `400` deterministic synthetic **Statistics Quest** profiles (`27 < 55`) improve low-score accuracy without altering the production 8-feature pipeline.

---

## Core Modules & Features

### 1. Interactive Score Predictor Dashboard (`/predict`)
- **Pipeline Switcher:** Toggle cleanly between the **`Standard 8-Feature Model`** (default) and the **`Additional 4-Feature Model`** (`4-FEATURE` badge).
- **Training-Derived Controls:** 5 numerical sliders (`SliderInput`) with dynamic purple progress fills initialized to `X_train` medians, plus 3 categorical segmented controls initialized to `X_train` modes, debounced at `250ms` with stale-response protection.
- **Semi-Circular Score Gauge (`ScoreGauge`):** Displays rounded and 2-decimal predicted scores with descriptive cohort ranges:
  - `Higher Score Range`: `75 – 100`
  - `Typical Score Range`: `60 – 74`
  - `Needs Improvement`: `45 – 59`
- **Where the Score Comes From (`FactorChart`):** Diverging horizontal bar chart grouping multi-level one-hot dummies (`Access_to_Resources`, `Parental_Involvement`) back into 8 human-readable factors that mathematically reconcile `64.63 + Contributions = Total`.
- **What-If Insights (`WhatIfInsights`):** 8 counterfactual scenario cards running real `pipeline.predict()` inference within valid dataset boundaries (showing `"Maximum boundary reached"` when already at ceiling).
- **Reset & Non-Leaking `Generate Random`:** Restores training defaults or samples a genuine cleaned CSV row via `POST /random-profile` while strictly stripping `Exam_Score`.

### 2. Early Academic Risk Screening (`/risk-assessment` — `Experimental`)
- **Pre-Exam Indicators Only:** Collects 10 UCI Mathematics behavioral and support features (`G1` and `G2` strictly excluded).
- **Calibrated Risk Meter:** Visualizes probability against the **`45%` (`0.45`) decision threshold** optimized for high sensitivity (`Recall = 73.08%`).
- **Constructive Guidance:** Uses non-judgmental headlines (`Academic Support Recommended` vs `Lower Predicted Academic Risk`), displays an explicit educational disclaimer, samples real UCI profiles via `POST /risk/random-profile` (excluding `G3`), and generates tailored **Recommended Support Actions**.

### 3. Model Insights & Documentation (`/insights` & `/about`)
- **8-Feature Regression Showcase:** Displays live KPIs (`Test R²`, `MAE`, `RMSE`, `5-Fold CV R²`), the fitted standardized OLS equation, `5F vs 8F Primary vs Additional 4F` comparison table, high-score ceiling analysis (`79.27` observed max / `84.73` theoretical ceiling), score histogram, Pearson correlations, and **all 4** Recharts bivariate line plots (`Hours_Studied`, `Attendance`, `Previous_Scores`, `Tutoring_Sessions`).
- **UCI Risk Analytics:** Clearly badged **`EXPERIMENTAL FEATURE`** section presenting Confusion Matrices (Logistic vs `DummyClassifier`) and standardized **Odds Ratios** (`OR = e^β`).

---

## System Architecture

```text
[DS1: Kaggle CSV (6,606)]  ---> backend/ml/preprocess.py         ---> Pipeline(Scaler + OHE + LinearRegression)   ---> linear_model.pkl
[DS2: UCI Math CSV (395)]  ---> backend/risk_model/preprocess.py ---> Pipeline(Scaler + OHE + LogisticRegression) ---> academic_risk_model.pkl
[DS1 + DS3 Merged (5,604)] ---> backend/experimental/            ---> Pipeline(Scaler + LinearRegression)         ---> experimental_linear_model.pkl
                                                                              |
                                               FastAPI + 21 Pydantic Schemas (backend/app/)
                                                                              |
                                                    REST JSON + CORS (http://127.0.0.1:8000)
                                                                              |
                                                   React 18 + Vite + Recharts (http://localhost:5173)
```

---

## Technology Stack

| Layer | Technology | Version / Constraint | Purpose in ScorePredict |
| :--- | :--- | :--- | :--- |
| **Language** | Python | `3.10+` | Data cleaning, Scikit-learn pipelines, tests, and FastAPI backend |
| **Data Processing** | Pandas / NumPy | `>=2.2.0` / `>=1.26.0` | CSV ingestion (`,` and `;`), validation, EDA aggregations, odds ratios |
| **Machine Learning** | Scikit-learn | `>=1.4.0` | `ColumnTransformer`, `StandardScaler`, `OneHotEncoder`, `Pipeline`, OLS, Logistic Regression, `DummyClassifier`, CV |
| **Serialization** | Joblib | `>=1.3.0` | Exporting and loading fitted `.pkl` pipelines cleanly |
| **Web API & Validation** | FastAPI + Uvicorn + Pydantic | `>=0.110` / `>=0.28` / `>=2.6` | 12 REST endpoints (mounted at `/` and `/api`), lifespan loading, OpenAPI `/docs`, 21 schemas |
| **Frontend UI** | React + Vite | `^18.3.1` / `^6.0.1` | Component dashboard, `250ms` debouncing, `ErrorBoundary`, HMR & production bundling |
| **Routing & Visuals** | React Router + Recharts + Lucide | `^6.28` / `^2.13.3` / `^1.16` | Client routing (`/`, `/predict`, `/risk-assessment`, `/insights`, `/about`), interactive charts, icons |
| **Testing & Launch** | Pytest + `run.bat` | — | Automated ML/split/API verification (`5` tests) and one-click Windows setup/startup |

---

## Datasets & Preprocessing

| Property | Dataset 1: Student Performance Factors | Dataset 2: UCI Student Performance (Math) | Dataset 3: Statistics Quest (`Experimental 4F`) |
| :--- | :--- | :--- | :--- |
| **Local File** | `data/StudentPerformanceFactors.csv` | `data/student-mat.csv` (`sep=';'`) | `data/raw/statistics_quest_student_scores.csv` |
| **Origin** | Kaggle (Lai Nguyen) | UCI ML Repository (Paulo Cortez, 2008) | Formula Quest / Statistics Quest (`CC0-1.0`, seed `20241022`) |
| **Raw -> Cleaned** | `6,607` -> **`6,606`** (`1` removed: row 1525 had `Exam_Score = 101`) | `395` -> **`395`** (`0` removed) | `400` -> **`400`** (`0` removed) |
| **Nulls / Duplicates** | `0` nulls in selected features & target; `0` duplicates | `0` nulls in selected features & `G3` | `0` nulls; `0` duplicates |
| **Train / Test (80:20)** | `5,284` train / `1,322` test (`random_state=42`) | `316` train / `79` test (`stratify=y`, `random_state=42`) | `320` train (`22 < 55`) / `80` test (`5 < 55`) |
| **Target Summary** | `Exam_Score` `55–100` (mean `67.23`, std `3.87`, `0` rows `<55`) | `at_risk = (G3 < 10)`: `130` At Risk (`32.91%`), `265` Pass (`67.09%`) | `exam_score` `39–100` (mean `70.86`, `27` rows `<55`) |

> **Zero Data Leakage Safeguard:** All `StandardScaler` means/stds, `OneHotEncoder(drop='first')` encoders, UI slider min/max bounds, and initial medians/modes are computed strictly on `X_train`—never on full datasets or `X_test`.

---

## Mathematical Formulations & Verified Metrics

### Module 1: Eight-Feature Multiple Linear Regression (`backend/ml/`)
- **Numerical Features (5, standardized):** `Hours_Studied` (`1–44`, med `20`), `Attendance` (`60–100%`, med `80`), `Previous_Scores` (`50–100`, med `75`), `Sleep_Hours` (`4–10`, med `7`), `Tutoring_Sessions` (`0–8`, med `1`).
- **Categorical Features (3, `OneHotEncoder(drop='first')`):** `Extracurricular_Activities` (`No`/`Yes`, mode `Yes`), `Access_to_Resources` (`Low`/`Medium`/`High`, mode `Medium`), `Parental_Involvement` (`Low`/`Medium`/`High`, mode `Medium`).
- **Fitted Standardized Equation (`model_metadata.json`):**

$$\hat{y} = 64.6322 + 1.7417 z_{\text{hours}} + 2.2908 z_{\text{att}} + 0.6889 z_{\text{prev}} - 0.0131 z_{\text{sleep}} + 0.6002 z_{\text{tutor}} + 0.5816 x_{\text{ec\_yes}} + 1.1323 x_{\text{res\_med}} + 2.1027 x_{\text{res\_high}} + 0.9679 x_{\text{par\_med}} + 2.0410 x_{\text{par\_high}}$$

| Evaluation Metric (`1,322` Held-Out Test Rows) | 5-Feature Baseline | 8-Feature Production | Delta / Improvement |
| :--- | :---: | :---: | :--- |
| **R² Score (Variance Explained, not accuracy)** | `0.6584` | **`0.7515`** | `+14.1%` relative variance gain |
| **Mean Absolute Error (MAE)** | `1.3242 marks` | **`0.9097 marks`** | `-31.3%` error reduction |
| **Mean Squared Error (MSE)** | `4.5179` | **`3.2857`** | `-27.3%` residual variance |
| **Root Mean Squared Error (RMSE)** | `2.1255 marks` | **`1.8127 marks`** | `-14.7%` error reduction |
| **5-Fold Cross-Validation R² (`n = 5,284`)** | `0.5673` (`± 0.0526`) | **`0.6563`** (`± 0.0646`) | `+0.0890` CV improvement |
| **Observed Max / Theoretical Ceiling** | `77.03` / `79.61` marks | **`79.27` / `84.73` marks** | Crosses `80+` boundary |

### Module 2: Academic Risk Screening (`backend/risk_model/`)
- **Classifier:** `LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)` at calibrated threshold `t = 0.45`.
- **10 Pre-Exam Features (`G1` & `G2` excluded):** `age` (`15–22`), `studytime` (`1–4`), `failures` (`0–3`), `absences` (`0–75`), `schoolsup`, `famsup`, `paid`, `activities`, `higher`, `internet`.
- **Key Standardized Odds Ratios (`OR = e^β`):** `failures` (`+0.6279`, `OR = 1.8737`), `age` (`+0.3504`, `OR = 1.4196`), `absences` (`+0.1070`, `OR = 1.1130`), `higher_yes` (`-0.5302`, `OR = 0.5885`), `internet_yes` (`-0.1803`, `OR = 0.8350`), `schoolsup_yes` (`+0.8424`, `OR = 2.3219` — reflects remedial selection bias in observational data).

| Evaluation Metric (`79` Stratified Test Students) | Dummy Baseline (`most_frequent`, `t=0.50`) | Logistic Regression (`balanced`, `t=0.45`) |
| :--- | :---: | :---: |
| **Balanced Accuracy** | `0.5000` (`50.00%`) | **`0.7239` (`72.39%`)** |
| **Recall (At-Risk Sensitivity)** | `0.0000` (`0 / 26`) | **`0.7308` (`19 / 26`)** |
| **Precision (At-Risk PPV)** | `0.0000` | **`0.5588` (`19 / 34`)** |
| **F1-Score (At-Risk)** | `0.0000` | **`0.6333`** |
| **ROC-AUC / PR-AUC** | `0.5000` / `0.3291` | **`0.7565` / `0.6141`** |
| **Brier Calibration Score** | `0.3291` | **`0.2006`** *(lower is better)* |
| **Confusion Matrix (`TN, FP, FN, TP`)** | `53, 0, 26, 0` | **`38, 15, 7, 19`** |
| **5-Fold Stratified CV (`n=316`, `t=0.45`)** | — | `Bal Acc 0.6378 \| F1 0.5316 \| ROC-AUC 0.6725 \| Recall 0.6058` |

---

## Additional 4-Feature Synthetic Augmentation Study

Accessible inside `/predict` via the **`Additional 4-Feature Model`** (`4-FEATURE` badge) toggle (`ExperimentalPredictorPanel.jsx`, `MULTI-DATASET` badge), this isolated pipeline harmonizes only genuinely shared columns across `6,606` Kaggle and `400` Statistics Quest rows (`7,006` merged audit rows at `data/processed/student_scores_experimental_merged.csv`):
- **4 Harmonized Features:** `Previous_Scores` (`prior_score`), `Attendance` (`attendance_pct`, `0.1` step), `Hours_Studied` (`study_hours_week`, `0.1` step), and lossy binary `has_tutoring` (`Tutoring_Sessions > 0` / `tutoring == True`). The 4 unavailable production features are never fabricated.
- **UI Features:** `Reset` (`5,604`-row training defaults), `Generate Random` (`POST /experimental/random-profile`), Raw Model Output + `[0, 100]` clipping flag, score confidence band indicator (`Likely ... / 100`), and **Dataset & Validation Note**.

| Model Configuration | Train Rows | Kaggle Test (`n=1,322`) | SQ Holdout (`n=80`) | SQ `< 55` (`n=5` synthetic) |
| :--- | :---: | :--- | :--- | :--- |
| **Model A: Production 8-Feature** | `5,284` KAG | **`R² = 0.7515` \| `MAE = 0.9097`** | — | — |
| **Model B: Kaggle 4-Feature Baseline** | `5,284` KAG | `R² = 0.6653` \| `MAE = 1.3052` | `R² = -0.2006` \| `MAE = 9.6923` | `MAE = 10.5551` |
| **Model D: `100`-SQ Ablation** | `5,284 + 100` | `R² = 0.6563` \| `MAE = 1.3346` | `R² = -0.1144` \| `MAE = 9.4156` | — |
| **Model C: `320`-SQ Main 4-Feature** | `5,284 + 320` | `R² = 0.6045` \| `MAE = 1.4927` | `R² = +0.0201` \| `MAE = 8.9618` | `MAE = 12.3474` *(min pred `62.88`)* |
| **3-Feature Tutoring Ablation** | `5,284 + 320` | `R² = 0.6032` \| `MAE = 1.4970` | `R² = +0.0237` \| `MAE = 8.9421` | — |

> **Honest Negative Result:** Synthetic augmentation **did not** improve `<55` prediction—it degraded untouched Kaggle `R²` (`0.6653 -> 0.6045`) and worsened synthetic `<55` `MAE` (`10.56 -> 12.35`) due to `Hours_Studied` covariate shift (`20.01` vs `4.81 hrs/wk`) and differing domain slopes. See [`docs/Dataset_Integration_Report.md`](docs/Dataset_Integration_Report.md).

---

## Quick Start & Local Setup

### Prerequisites
- **Python 3.10+** and `pip`
- **Node.js 18+** and `npm`

### Option A: One-Click Windows Launcher (`run.bat`)
```bash
git clone https://github.com/anshuman-rai-cse/student-score-predictor.git
cd student-score-predictor
pip install -r backend/requirements.txt
.\run.bat
```
`run.bat` verifies Python and Node.js, automatically trains `linear_model.pkl` and `academic_risk_model.pkl` if missing, installs `frontend/node_modules` if missing, launches FastAPI (`http://127.0.0.1:8000`) and Vite (`http://localhost:5173`), and opens the dashboard in your browser.

### Option B: Manual Setup, Training & Testing
```bash
# 1. Install backend dependencies & optionally retrain pipelines
pip install -r backend/requirements.txt
python -m backend.ml.train
python -m backend.risk_model.train
python -m backend.experimental.train

# 2. Run automated backend tests (5 tests)
python -m pytest backend/tests/test_experimental.py -v

# 3. Start FastAPI backend server (Terminal 1)
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# 4. Install frontend dependencies & start Vite dev server (Terminal 2)
cd frontend
npm install
npm run dev
```

- **Score Predictor UI:** `http://localhost:5173`
- **Risk Assessment UI:** `http://localhost:5173/risk-assessment`
- **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

---

## API Reference

All **12** endpoints are mounted at both root (`/`) and `/api` (e.g., `/predict` and `/api/predict`) with **21** Pydantic v2 schemas:

| Module | Method | Endpoint | Purpose |
| :--- | :---: | :--- | :--- |
| **Model 1 (8F)** | `GET` | `/health` | Server health and regression pipeline readiness |
| **Model 1 (8F)** | `GET` | `/metadata` | 8-feature ranges, `X_train` medians/modes, coefficients, baseline comparison |
| **Model 1 (8F)** | `POST` | `/predict` | Predicted score, score band, 8 grouped contributions, 8 counterfactual What-If cards |
| **Model 1 (8F)** | `POST` | `/random-profile` | Sample 1 cleaned 8-feature profile (never returns `Exam_Score`) |
| **Shared EDA** | `GET` | `/insights` | Score distribution, correlations, bivariate trends, coefficients, and UCI risk analytics |
| **Model 2 (Risk)** | `GET` | `/risk/health` | UCI academic risk classifier readiness |
| **Model 2 (Risk)** | `GET` | `/risk/metadata` | UCI dataset stats, metrics, confusion matrices, odds ratios, defaults |
| **Model 2 (Risk)** | `POST` | `/risk/predict` | Failure probability, `0.45` threshold verdict, disclaimer, tailored support actions |
| **Model 2 (Risk)** | `POST` | `/risk/random-profile` | Sample 1 real 10-feature profile from `student-mat.csv` (never returns `G3`) |
| **Additional 4F** | `GET` | `/experimental/metadata` | 4-feature metadata, provenance, mappings, and Model A/B/C/D holdout metrics |
| **Additional 4F** | `POST` | `/experimental/predict` | 4-feature inference (`raw_predicted_score`, `[0, 100]` clipping indicator, disclaimer) |
| **Additional 4F** | `POST` | `/experimental/random-profile` | Sample 1 harmonized 4-feature profile (never returns `Exam_Score` or `split_role`) |

---

## Repository Structure & Documentation

```text
student-score-predictor/
├── .gitignore
├── README.md
├── run.bat
├── backend/
│   ├── requirements.txt
│   ├── app/                  # FastAPI entrypoint, 12 routes, 21 Pydantic schemas, Predictor
│   ├── ml/                   # Module 1 preprocessing, training, evaluation (5F vs 8F MLR)
│   ├── models/               # linear_model.pkl & model_metadata.json
│   ├── risk_model/           # Module 2 preprocessing, training, evaluation, RiskPredictor & .pkl
│   ├── experimental/         # Isolated 4F pipeline, ablations, diagnostics & .pkl
│   └── tests/                # test_experimental.py (5 automated pytest checks)
├── data/
│   ├── StudentPerformanceFactors.csv
│   ├── student-mat.csv
│   ├── raw/statistics_quest_student_scores.csv
│   └── processed/student_scores_experimental_merged.csv
├── docs/                     # Complete academic reports, architecture & viva guides
└── frontend/                 # React 18 + Vite + Recharts + Lucide UI
```

| Document | Format | Description |
| :--- | :--- | :--- |
| [`docs/project-report.md`](docs/project-report.md) | Markdown | Dual-module ML engineering report and Additional 4-Feature addendum |
| [`docs/Dataset_Integration_Report.md`](docs/Dataset_Integration_Report.md) | Markdown | 25-section technical report on Statistics Quest harmonization & ablations |
| [`docs/ScorePredict_Project_Summary.txt`](docs/ScorePredict_Project_Summary.txt) | Text | 41-section end-to-end engineering, math, and API study guide |
| [`docs/ScorePredict_File_Structure.txt`](docs/ScorePredict_File_Structure.txt) | Text | File-by-file architecture reference across tracked repository files |
| [`docs/ScorePredict_Viva_Questions_and_Answers.txt`](docs/ScorePredict_Viva_Questions_and_Answers.txt) | Text | 153 structured Q&As across Categories A–L |
| [`docs/ScorePredict_Viva_Quick_Revision.txt`](docs/ScorePredict_Viva_Quick_Revision.txt) | Text | High-yield revision pitches, equations, and metric comparison sheets |
| [`docs/ScorePredict_Presentation_Content.txt`](docs/ScorePredict_Presentation_Content.txt) | Text | 12-slide presentation content synced with verified codebase metrics |
| [`docs/ScorePredict_Presentation_Speaker_Notes.txt`](docs/ScorePredict_Presentation_Speaker_Notes.txt) | Text | Spoken slide scripts, transitions, and anticipated panel Q&As |

---

## Limitations, Ethics & Future Scope

### Limitations & Responsible Use
- **Correlation vs. Causation:** Linear weights and logistic odds ratios capture empirical associations in historical cohorts, not causal intervention guarantees (e.g., `schoolsup_yes` `OR = 2.32` reflects remedial selection bias).
- **Additive Linearity & Score Compression:** Module 1 assumes linear additive contributions, and because `99.36%` of Dataset 1 scores are `<= 80` (min `55`, mean `67.23`), predictions exhibit regression to the mean (max observed `79.27`, theoretical ceiling `84.73`).
- **Cohort Specificity:** Dataset 2 reflects `395` Portuguese secondary mathematics students (2008); deploying in new institutions requires local retraining and temporal validation.
- **Advisory Human-in-the-Loop Policy:** Risk probabilities are early-support screening aids—never punitive verdicts or automated academic gatekeepers.

### Future Scope
- Collect longitudinal local institutional records (LMS activity, lab attendance, internal assessments) for multi-batch temporal validation.
- Benchmark regularized linear models (`Ridge`/`Lasso`) and tree ensembles (`RandomForest`/`XGBoost`) paired with **SHAP** additive explanations.
- Add faculty authentication, persistent SQLite/PostgreSQL storage, and batch CSV class roster screening.
- Expand CI with full `pytest` and `Vitest` frontend component test suites.

---

## Dataset Citations & Author

1. **Dataset 1 (Score Prediction):** Nguyen, L. *Student Performance Factors*. Kaggle. [https://www.kaggle.com/datasets/lainguyn123/student-performance-factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors)
2. **Dataset 2 (Academic Risk Screening):** Cortez, P., & Silva, A. (2008). *Student Performance*. UCI Machine Learning Repository. DOI: [10.24432/C5TG7T](https://doi.org/10.24432/C5TG7T) (`CC BY 4.0`).
3. **Dataset 3 (Experimental Synthetic Integration):** Statistics Quest / Formula Quest. *Student exam scores (`student_scores` v1)*. [https://formulaquest.net/statistics/datasets/student_scores](https://formulaquest.net/statistics/datasets/student_scores) (`CC0-1.0`, seed `20241022`).

---

**Maintained by [Anshuman Rai](https://github.com/anshuman-rai-cse)** — B.Tech CSE  
If you find this project helpful, feel free to explore the repository or open an issue on [GitHub](https://github.com/anshuman-rai-cse/student-score-predictor).
