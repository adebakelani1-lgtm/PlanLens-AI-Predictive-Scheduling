"""Predict the resolution time of new Jira issues with the saved Stage 4 files.

Use from Python (in the project folder):
    from predict_new_issue import predict_duration
    predict_duration([{"Type": "Bug", "Project_Name": "Moodle", "Priority": "Major",
                       "Creation_Date": "2026-11-23 09:30"}])

Use from a terminal (works from any folder):
    python predict_new_issue.py --type Bug --project Moodle --priority Major --date "2026-11-23 09:30"

Security: joblib files can run code when they are loaded. Only use model files from a trusted source.
Versions: use the library versions listed in models/model_card.json (scikit-learn is checked below;
numpy and joblib should also match).
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

MODELS = Path(__file__).resolve().parent / "models"      # files are found next to this script
CARD = json.loads((MODELS / "model_card.json").read_text())
RULE = json.loads((MODELS / "type_median_rule.json").read_text())

if sklearn.__version__ != CARD["versions"]["scikit-learn"]:
    warnings.warn(f"scikit-learn {sklearn.__version__} is not the version used to save the model "
                  f"({CARD['versions']['scikit-learn']}). Predictions may be different.")
MODEL = joblib.load(MODELS / "ridge_pipeline.joblib")

REQUIRED = ["Type", "Project_Name", "Creation_Date"]
NOT_A_PRIORITY = {"To be reviewed"}          # Stage 1: this label means "no priority"


def make_features(issues):
    """Check the raw information of new issues and build the model's input columns (same rules as Stage 1)."""
    df = pd.DataFrame(issues).copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required field(s): {missing}")
    for c in REQUIRED:
        empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if empty.any():
            raise ValueError(f"Empty value in required field '{c}' (row {list(df.index[empty])})")

    if "Priority" not in df.columns:
        df["Priority"] = np.nan
    priority = df["Priority"].where(df["Priority"].isna(), df["Priority"].astype(str).str.strip())
    priority = priority.where(~priority.isin(NOT_A_PRIORITY) & (priority != ""))   # "" = no priority
    unknown = set(priority.dropna()) - set(CARD["priority_map"])
    if unknown:
        raise ValueError(f"Unknown priority label(s): {sorted(unknown)}. Allowed: {sorted(CARD['priority_map'])}")

    created = pd.to_datetime(df["Creation_Date"], errors="coerce")
    if created.isna().any():
        raise ValueError("Creation_Date must be a valid date, for example '2026-11-29 10:00'")

    X = pd.DataFrame({
        "Type": df["Type"].astype(str).str.strip(),
        "Project_Name": df["Project_Name"].astype(str).str.strip(),
        "Created_Weekday": created.dt.dayofweek.astype("int64"),      # 0 = Monday
        "Created_Month": created.dt.month.astype("int64"),            # 1 = January
        "Priority_Level": priority.map(CARD["priority_map"]).astype(float),
    })
    X["Has_Priority"] = X["Priority_Level"].notna().astype("int64")
    return X[CARD["input_columns"]]


def predict_duration(issues):
    """For each new issue: the recommended Type-median rule and the Ridge model, each with a P75 plan."""
    X = make_features(issues)
    rule_days = np.expm1(X["Type"].map(RULE["median_log_by_type"]).fillna(RULE["overall_median_log"]).values)
    ridge_days = np.expm1(MODEL.predict(X))
    b_rule = CARD["buffer_factors"]["type_rule"]["P75"]
    b_ridge = CARD["buffer_factors"]["ridge"]["P75"]
    return pd.DataFrame({
        "Type": X["Type"].values,
        "Project_Name": X["Project_Name"].values,
        "type_rule_days": rule_days.round(1),                              # recommended (Stages 2-3)
        "type_rule_P75_plan_days": ((1 + rule_days) * b_rule - 1).round(1),
        "ridge_days": ridge_days.round(1),                                 # model, for comparison
        "ridge_P75_plan_days": ((1 + ridge_days) * b_ridge - 1).round(1),
        "known_type": X["Type"].isin(CARD["known_categories"]["Type"]).values,
        "known_project": X["Project_Name"].isin(CARD["known_categories"]["Project_Name"]).values,
        # only for known types: their median rests on fewer than 100 training issues
        "few_training_issues": (X["Type"].map(RULE["training_issues_by_type"]) < 100).values,
    })


def main():
    parser = argparse.ArgumentParser(description="Predict the resolution time of one new Jira issue.")
    parser.add_argument("--type", required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--priority", default=None)
    parser.add_argument("--date", required=True)
    a = parser.parse_args()
    try:
        row = predict_duration([{"Type": a.type, "Project_Name": a.project,
                                 "Priority": a.priority, "Creation_Date": a.date}]).iloc[0]
    except ValueError as err:
        print("Input error:", err)
        raise SystemExit(2)
    print(f"Typical time (Type-median rule, recommended): {row['type_rule_days']} days")
    print(f"P75 plan (75% of past issues finished within): {row['type_rule_P75_plan_days']} days")
    print(f"Ridge model (for comparison): {row['ridge_days']} days, P75 plan {row['ridge_P75_plan_days']} days")
    if not row["known_type"]:
        print("Warning: this issue type was not seen in training (check the spelling).")
    if row["known_type"] and row["few_training_issues"]:
        print("Warning: fewer than 100 training issues of this type, so its median is not reliable.")
    if not row["known_project"]:
        print("Warning: this project was not seen in training (check the spelling).")


if __name__ == "__main__":
    main()
