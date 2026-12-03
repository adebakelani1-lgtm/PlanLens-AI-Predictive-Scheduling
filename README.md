# PlanLens – AI Predictive Scheduling

Predicts how many calendar days a Jira task will take (from creation until done, including waiting time),
estimates the risk that a task overruns its planned days, and shows it in a Streamlit dashboard with a Gantt chart
and recommendations. Learned from 202,134 past Jira issues (TAWOS data) and tested once on 57,356 later issues.

**Live demo:** https://55jghflsz2e8nf8486hehs.streamlit.app/
**Team (MAI 104):** Adeebah (AI and data specialist), Husna (project manager), Maryam (documentation lead).

## Run the dashboard (Python 3.14)

```bash
# 0. get the code
git clone https://github.com/adebakelani1-lgtm/AI_Predictive_Scheduling.git
cd AI_Predictive_Scheduling
# 1. open a terminal in the project folder, then create a clean environment
python3.14 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
# 2. install the packages
pip install -r requirements.txt
# 3. start the dashboard (opens in the browser at http://localhost:8501)
streamlit run app.py
```

Command-line prediction for one task:

```bash
python predict_new_issue.py --help
python predict_new_issue.py --type Bug --project Moodle --priority Major --date "2026-11-23 09:30"
```

The dashboard and the command-line tool only need the `models/` folder (no database, no password).
The saved model must be loaded with **scikit-learn 1.9.0**.

## Project files

| File | What it is |
|---|---|
| `01_Data_Preparation.ipynb` | Stage 1 – cleaning, features, time-based train/test split |
| `02_Model_Training.ipynb` | Stage 2 – baselines and Ridge regression, time-series CV, final test check |
| `03_Model_Evaluation.ipynb` | Stage 3 – MAE, RMSE, R², calibration, buffer rules on the test set |
| `04_Model_Saving.ipynb` | Stage 4 – saving the pipeline and `predict_new_issue.py` |
| `05_Dashboard.ipynb` | Stage 5 – overrun risk, scheduling logic and dashboard tests |
| `app.py`, `scheduling_logic.py`, `predict_new_issue.py` | the dashboard and the prediction code |
| `models/` | saved model, rules and model card |
| `prepared_data/` | train and test sets made in Stage 1 (needed to re-run notebooks 02–05) |
| `Team_Handover_Report.pdf` | handover report for the team |

## Data

`TAWOS_raw.csv` (59 MB) is not in this repository.

**Notebook 01 and MySQL:** the first cells of notebook 01 import the original TAWOS SQL dump into a local MySQL
database and export `TAWOS_raw.csv` (they need `pip install mysql-connector-python sqlalchemy jupyter` and a local
MySQL server). If you already have `TAWOS_raw.csv`, skip those cells and start where the CSV is read. Notebooks 02–05,
the dashboard and the command-line tool do not need MySQL. It comes from the public TAWOS dataset of Jira issues.
Put it in the project folder to re-run notebook 01. Notebooks 02–05 run from `prepared_data/`.

## Main results (test set, 57,356 issues, June 2017 – October 2019)

| Model | MAE (log) | Within 2× of real duration |
|---|---|---|
| Median baseline | 1.546 | 26.4% |
| Type-median baseline (used in the dashboard) | 1.520 | 26.9% |
| Ridge (final) | 1.525 | 26.6% |

A typical prediction is about 4.6× too long or too short, so the dashboard always shows a range
(typical and P75 days), not one date.

## Limitations

- Weak predictions for single tasks: a typical prediction is about 4.6× too long or too short (R² on the log scale 0.013).
- Durations are calendar days from creation to done, including waiting time, not effort.
- Learned from open-source Jira projects (training up to 2016, test 2017–2019).
- Tasks are treated one by one: no dependencies or team capacity; not connected to Jira.

- The command-line tool (`predict_new_issue.py`) gives a P75 plan from one shared factor for all task types; the
  dashboard uses a more precise P75 per task type, so the two P75 numbers can differ (e.g. for an Epic).

## Contributors

Adeebah (AI and data specialist), Husna (project manager) and Maryam (documentation lead). The repository was
uploaded by Adeebah on behalf of the team; who did what is listed in the final report, section 13.1.

## Data and licence

The code (notebooks, `app.py`, `scheduling_logic.py`, `predict_new_issue.py`) is released under the MIT License — see `LICENSE`.

`prepared_data/` and the saved models are derived from the TAWOS dataset (Tawosi et al., MSR 2022,
https://github.com/SOLAR-group/TAWOS), released under the Apache License 2.0 — see `LICENSE-DATA`.
Assignee and other personal columns were removed; no personal data is used. The tool is not for employee monitoring.

## AI tools used

Claude and ChatGPT helped with code, debugging and wording. Every number was checked against the notebook outputs.
