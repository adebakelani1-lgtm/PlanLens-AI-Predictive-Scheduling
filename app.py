"""AI Predictive Scheduling – Streamlit dashboard (Stage 5).
Start it in the project folder with:   streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

from predict_new_issue import CARD
from scheduling_logic import (MAX_PLANNED_DAYS, build_schedule, example_tasks, plan_recommendations,
                              recommendations)

st.set_page_config(page_title="AI Predictive Scheduling", layout="wide")
st.title("PlanLens – AI Predictive Scheduling")
st.caption("Predicted task duration, overrun risk, Gantt chart and recommendations – "
           "learned from 202,134 past Jira tasks (TAWOS data).")
st.info("**All durations are calendar days from the day a task is created until it is done, including waiting "
        "time** (this is what the past data measures). So enter the date the task is created, and plan days "
        "that include the expected waiting time.")

TYPES = sorted(CARD["known_categories"]["Type"])
PROJECTS = sorted(CARD["known_categories"]["Project_Name"])
PRIORITIES = [""] + sorted(CARD["priority_map"])

# ---------------------------------------------------------------- 1. input
st.header("1. Your tasks")
st.write("**Example plan: edit it to try your own.** Add, change or delete tasks. **Planned days** = the time you plan for the task.")
raw = st.data_editor(
    example_tasks(), num_rows="dynamic", width="stretch", key="tasks",
    column_config={
        "Task": st.column_config.TextColumn(required=True),
        "Type": st.column_config.SelectboxColumn(options=TYPES, required=True),
        "Project": st.column_config.SelectboxColumn(options=PROJECTS, required=True),
        "Priority": st.column_config.SelectboxColumn(options=PRIORITIES),
        "Created": st.column_config.DateColumn(required=True),
        "Planned days": st.column_config.NumberColumn(min_value=1, max_value=MAX_PLANNED_DAYS, step=1,
                                                      required=True),
    })

tasks = raw.copy()
tasks["Task"] = tasks["Task"].astype("string").str.strip()
complete = tasks[["Task", "Type", "Project", "Created", "Planned days"]].notna().all(axis=1) & (tasks["Task"] != "")
if (~complete).sum():
    st.warning(f"{int((~complete).sum())} incomplete row(s) are ignored. Fill in every column except Priority.")
tasks = tasks[complete].copy()
if tasks.empty:
    st.info("Add at least one complete task.")
    st.stop()
# Task names must be unique (one row per task in the Gantt chart)
names, seen = [], set()
for name in tasks["Task"]:
    new, n = name, 1
    while new in seen:
        n += 1
        new = f"{name} ({n})"
    seen.add(new)
    names.append(new)
tasks["Task"] = names

try:
    schedule = build_schedule(tasks)
except (ValueError, OverflowError) as err:
    st.error(f"Please check the input: {err}")
    st.stop()

# ---------------------------------------------------------------- 2. summary
st.header("2. Plan overview")
riskiest = schedule.loc[schedule["Overrun risk"].idxmax()]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Tasks", len(schedule))
c2.metric("Tasks with high overrun risk", int((schedule["Risk level"] == "High").sum()))
c3.metric("Planned end", str(schedule["Planned end"].max().date()))
c4.metric("End if tasks take their typical days", str(schedule["Typical end"].max().date()))
st.write(f"Riskiest task: **{riskiest['Task']}** ({riskiest['Overrun risk']:.0%} chance of overrun).")

# ---------------------------------------------------------------- 3. predictions and risk
st.header("3. Predicted duration and overrun risk")
st.markdown(
    "- **Typical days**: half of past tasks of this type took less, half took more.\n"
    "- **P75 days**: 75% of past tasks of this type were done within this time.\n"
    "- **Overrun risk**: chance that the task takes longer than your planned days.\n"
    "- **Risk level**: High = 60% or more, Medium = 30% to under 60%, Low = under 30%. Past durations vary a lot, "
    "so most plans are Medium or High. If you plan the P75 days, the risk drops to about 25%.\n"
    "- These numbers depend on the **task type** only (a simple rule based on past tasks of the same type).")
view = schedule[["Task", "Type", "Planned days", "Typical days", "P75 days", "Overrun risk", "Risk level"]].copy()
view["Overrun risk"] = (view["Overrun risk"] * 100).round(0).astype(int).astype(str) + "%"
colors = {"High": "background-color: #f8d7da", "Medium": "background-color: #fff3cd",
          "Low": "background-color: #d4edda"}
st.dataframe(view.style.map(lambda v: colors.get(v, ""), subset=["Risk level"]).format(precision=1),
             width="stretch", hide_index=True)

# ---------------------------------------------------------------- 4. Gantt chart
st.header("4. Gantt chart")
show_p75 = st.checkbox("Also show the P75 days (75% of past tasks were done within this time)", value=False)
st.write("For each task: **grey bar = your plan**, **blue bar = typical duration**"
         + (", **light bar = P75 days**." if show_p75 else "."))
parts = [("Your plan", "Planned end"), ("Typical duration", "Typical end")]
if show_p75:
    parts.append(("P75 days", "P75 end"))
bars = pd.concat([pd.DataFrame({"Task": schedule["Task"], "Start": schedule["Created"],
                                "End": schedule[end], "Bar": name}) for name, end in parts])
fig = px.timeline(bars, x_start="Start", x_end="End", y="Task", color="Bar",
                  color_discrete_map={"Your plan": "#9aa0a6", "Typical duration": "#2457c5",
                                      "P75 days": "#a9c1f0"})
fig.update_layout(barmode="group", legend_title_text="", height=140 + 60 * len(schedule),
                  margin=dict(l=10, r=10, t=10, b=10))
fig.update_yaxes(autorange="reversed", title=None)
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- 5. recommendations
st.header("5. Recommendations")
for tip in plan_recommendations(schedule):
    st.markdown(f"- {tip}")
st.subheader("Per task (highest risk first)")
for _, row in schedule.sort_values("Overrun risk", ascending=False).iterrows():
    icon = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[row["Risk level"]]
    with st.expander(f"{icon} {row['Task']} – {row['Risk level']} risk"):
        for tip in recommendations(row):
            st.markdown(f"- {tip}")

# ---------------------------------------------------------------- 6. about the predictions
with st.expander("About the predictions and their limits"):
    st.markdown(
        "- The **typical days** come from a simple rule: the median duration of past tasks of the same type. "
        "A machine-learning model (Ridge regression) that also uses the project, priority and creation date was "
        "not more accurate, so it is shown only for comparison below.\n"
        f"- On new data, predictions were usually about {CARD['test_results']['typical_error_factor']} times too "
        "long or too short.\n"
        "- The rule and the model learned from tasks created up to 2016; the durations in your team may be "
        "different today.\n"
        "- Each task is treated on its own: the dashboard does not know if one task must wait for another, "
        "or how many people are available.\n"
        "- The overrun risk is computed per task type from past tasks. On test data it was within 9 percentage "
        "points of what really happened in all 20 checks (at most 8.7), sometimes too high and sometimes too low.")
    st.dataframe(schedule[["Task", "Project", "Typical days", "Ridge days"]].rename(
        columns={"Ridge days": "Model (Ridge) days"}), width="stretch", hide_index=True)
