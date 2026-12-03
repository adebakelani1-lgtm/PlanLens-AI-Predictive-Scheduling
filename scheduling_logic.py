"""Scheduling logic for the Stage 5 dashboard (no Streamlit code here, so it can be tested on its own).

All durations are CALENDAR days from the day a task is created until it is done, including waiting time
(this is what the model learned from the past Jira issues).

- overrun_probability: chance that a task takes longer than the planned days
- p75_days:           a duration that 75% of past tasks of the same type finished within
- build_schedule:     predictions, end dates and overrun risk for a table of tasks
- recommendations:    simple, practical advice for each task and for the whole plan
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predict_new_issue import CARD, predict_duration

MODELS = Path(__file__).resolve().parent / "models"
RATIOS = json.loads((MODELS / "overrun_ratios.json").read_text())

HIGH_RISK = 0.60        # 60% or more chance of overrun
MEDIUM_RISK = 0.30      # 30% to 60%
LONG_TASK_DAYS = 60     # typical time above which a task should be split
MAX_PLANNED_DAYS = 3650


def _quantiles(task_type):
    """Ratio percentiles of this task type (pooled over all types if the type has too few past tasks)."""
    return np.array(RATIOS["by_type"].get(task_type, RATIOS["pooled"]))


def overrun_probability(typical_days, planned_days, task_types):
    """P(real duration > planned days), from how much longer than typical past tasks of the same type took.

    ratio = (1 + real days) / (1 + typical days). The task overruns if its ratio is larger than
    (1 + planned) / (1 + typical).
    """
    typical = np.atleast_1d(np.asarray(typical_days, dtype=float))
    planned = np.atleast_1d(np.asarray(planned_days, dtype=float))
    types = np.atleast_1d(np.asarray(task_types, dtype=object))
    percent = np.array(RATIOS["percent"]) / 100
    limits = np.log((1 + planned) / (1 + typical))
    return np.array([1 - np.interp(lim, np.log(_quantiles(t)), percent) for lim, t in zip(limits, types)])


def p75_days(typical_days, task_types):
    """Duration that 75% of past tasks of the same type finished within."""
    typical = np.atleast_1d(np.asarray(typical_days, dtype=float))
    types = np.atleast_1d(np.asarray(task_types, dtype=object))
    q75 = np.array([_quantiles(t)[75] for t in types])
    return (1 + typical) * q75 - 1


def risk_level(probability):
    if probability >= HIGH_RISK:
        return "High"
    if probability >= MEDIUM_RISK:
        return "Medium"
    return "Low"


def example_tasks():
    """A small example plan (6 tasks) shown when the dashboard opens."""
    return pd.DataFrame({
        "Task": ["Fix login error", "New export feature", "Update user guide", "Payment epic",
                 "Answer API question", "Refactor reports"],
        "Type": ["Bug", "New Feature", "Task", "Epic", "Question", "Improvement"],
        "Project": ["Moodle", "Moodle", "Moodle", "Moodle", "MongoDB Core Server", "Moodle"],
        "Priority": ["Critical", "Major", "Minor", "Major", "Minor", "Major"],
        "Created": pd.to_datetime(["2026-12-01", "2026-12-01", "2026-12-08", "2026-12-08",
                                   "2026-12-15", "2026-12-15"]).date,
        "Planned days": [10, 30, 7, 60, 3, 20],
    })


def build_schedule(tasks):
    """tasks: DataFrame with Task, Type, Project, Priority, Created, Planned days.
    Returns one row per task with the typical and P75 days, end dates and the overrun risk."""
    tasks = tasks.reset_index(drop=True).copy()
    planned = pd.to_numeric(tasks["Planned days"], errors="coerce")
    if planned.isna().any() or (planned < 1).any() or (planned > MAX_PLANNED_DAYS).any():
        raise ValueError(f"Planned days must be a number between 1 and {MAX_PLANNED_DAYS} for every task")
    issues = pd.DataFrame({"Type": tasks["Type"], "Project_Name": tasks["Project"],
                           "Priority": tasks["Priority"], "Creation_Date": tasks["Created"].astype(str)})
    pred = predict_duration(issues)

    created = pd.to_datetime(tasks["Created"])
    out = pd.DataFrame({
        "Task": tasks["Task"].astype(str), "Type": pred["Type"], "Project": pred["Project_Name"],
        "Created": created, "Planned days": planned.astype(float),
        "Typical days": pred["type_rule_days"],
        "Ridge days": pred["ridge_days"],
        "known_type": pred["known_type"], "known_project": pred["known_project"],
        "few_training_issues": pred["few_training_issues"],
    })
    out["P75 days"] = p75_days(out["Typical days"], out["Type"]).round(1)
    out["Planned end"] = created + pd.to_timedelta(out["Planned days"], unit="D")
    out["Typical end"] = created + pd.to_timedelta(out["Typical days"], unit="D")
    out["P75 end"] = created + pd.to_timedelta(out["P75 days"], unit="D")
    out["Overrun risk"] = overrun_probability(out["Typical days"], out["Planned days"], out["Type"]).round(2)
    out["Risk level"] = out["Overrun risk"].apply(risk_level)
    return out


def recommendations(row):
    """Practical advice for one task (a row of build_schedule)."""
    tips = []
    if row["Typical days"] > LONG_TASK_DAYS:
        tips.append(f"Split it: half of past tasks of this type ({row['Type']}) took more than "
                    f"{row['Typical days']:.0f} days.")
    if row["Risk level"] == "High":
        tips.append(f"High overrun risk ({row['Overrun risk']:.0%}). Plan about {row['P75 days']:.0f} days "
                    f"instead of {row['Planned days']:.0f} to bring the risk down to about 25%, or do less work.")
    elif row["Risk level"] == "Medium":
        tips.append(f"Medium overrun risk ({row['Overrun risk']:.0%}). Add extra days to the plan and check "
                    f"progress after {row['Typical days']:.0f} days.")
    else:
        tips.append(f"Low overrun risk ({row['Overrun risk']:.0%}): the plan already has a good buffer.")
    if not row["known_type"] or not row["known_project"]:
        tips.append("Type or project not seen in the past data: the prediction is less reliable.")
    if row["few_training_issues"]:
        tips.append("Few past tasks of this type (under 100): treat the prediction with care.")
    return tips


def plan_recommendations(schedule):
    """Advice for the whole plan."""
    tips = []
    high = schedule[schedule["Risk level"] == "High"]
    if len(high):
        tips.append(f"{len(high)} {'task has' if len(high) == 1 else 'tasks have'} a high overrun risk: {', '.join(high['Task'])}. Review them first.")
    last_typical = schedule.loc[schedule["Typical end"].idxmax()]
    planned_end = schedule["Planned end"].max()
    if last_typical["Typical end"] > planned_end:
        tips.append(f"'{last_typical['Task']}' decides the end date: at its typical time it ends on "
                    f"{last_typical['Typical end'].date()}, after the planned end {planned_end.date()}. "
                    "Split it or start it earlier.")
    tips.append("Use the typical days for a first plan and the P75 days for promises to customers.")
    tips.append("Do not add up typical days to get the total time: a few very long tasks make the real total "
                "much bigger.")
    tips.append(f"Predictions are usually about {CARD['test_results']['typical_error_factor']} times too long or "
                "too short. Use them only as a rough guide; the numbers should be updated with recent data.")
    return tips
