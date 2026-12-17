"""PlanPulse: a signal-or-noise dashboard for dispatchers (template, synthetic data).

Run with:  streamlit run app.py
Signal logic lives in planpulse_logic.py. Replace pl.simulate() with real data to use it.

Research outcomes built in:
1. Observations are only compared with the same weekday and the same time slot of earlier weeks.
   The weekday can be changed in the sidebar.
2. The Live tab plays a day slot by slot (play / pause / step / reset) with three charts.
   Chart 1 (observations) gives an information notification, EWMA and CUSUM tell you to look at it.
"""

import time
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

import planpulse_logic as pl

st.set_page_config(page_title="PlanPulse", layout="wide")

ICON = {0: "🟢", 1: "🔵", 2: "🔴"}
TOAST_ICON = {"info": "ℹ️", "check": "⚠️"}
ACTIONS = [
    "Change the route of the affected vehicle",
    "Reassign stops to another vehicle",
    "Send an extra vehicle",
    "Inform customers about expected delays",
    "Ask the driver for local information",
    "Update the expected travel time in the plan",
]
NAVY, GREY, RED = "#1F3A5F", "#6B7280", "#B3402F"

for key, default in (("log", []), ("feed", []), ("live_idx", -1), ("playing", False), ("live_key", None)):
    if key not in st.session_state:
        st.session_state[key] = default


@st.cache_data
def load_data(seed, scenario, weekday, start_hour, size):
    return pl.simulate(seed, scenario, weekday, start_hour, size)


def masked(values, idx):
    """Show a series up to slot idx only (the rest of the day is still to come)."""
    out = np.full(pl.N_SLOTS, np.nan)
    if idx >= 0:
        out[: idx + 1] = values[: idx + 1]
    return out


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Day and data")
    weekday_name = st.selectbox("Day of the week", pl.WEEKDAYS, index=1)
    weekday = pl.WEEKDAYS.index(weekday_name)
    hist_weeks = st.slider("Weeks of history used", 4, pl.HIST_WEEKS, pl.HIST_WEEKS)
    scenario = st.selectbox("Scenario (demo data)", pl.SCENARIOS, index=1)
    seed = st.number_input("Random seed", min_value=0, max_value=9999, value=42, step=1)
    start_hour = 9.0
    size = 0.5
    if scenario == pl.SCENARIO_INCIDENT:
        start_hour = st.slider("Incident starts at (hour)", 7.0, 17.0, 9.0, 0.25)
    if scenario != pl.SCENARIO_NORMAL:
        size = st.slider("Size of the effect", 0.1, 1.0, 0.5, 0.05)
    now_label = st.select_slider("Current time (Overview and Decision)", options=pl.SLOT_LABELS, value="10:30")

    st.header("Chart settings")
    obs_line = st.slider("Observation control line (standard deviations)", 2.0, 4.0, pl.DEFAULTS["obs_line"], 0.1)
    lam = st.slider("EWMA smoothing (lambda)", 0.05, 0.50, pl.DEFAULTS["lam"], 0.05)
    L = st.slider("EWMA control limit (width)", 2.0, 5.0, pl.DEFAULTS["L"], 0.1)
    k = st.slider("CUSUM reference value (k)", 0.25, 1.5, pl.DEFAULTS["k"], 0.05)
    h = st.slider("CUSUM decision limit (h)", 3.0, 14.0, pl.DEFAULTS["h"], 0.5)

    st.header("Decision settings")
    min_delay = st.number_input("Smallest delay worth acting on (seconds)", min_value=0, max_value=1800, value=120, step=30)
    cost_change = st.number_input("Cost of changing the plan (EUR)", min_value=0.0, max_value=1000.0, value=40.0, step=5.0)
    cost_delay = st.number_input("Cost of delay (EUR per 60 seconds)", min_value=0.0, max_value=50.0, value=2.0, step=0.5)
    remaining = st.number_input("Sections left on the route", min_value=1, max_value=20, value=3, step=1)

# ------------------------------------------------------------------ computation
names = list(pl.SECTIONS.keys())
n_sec = len(names)

log_tt, holiday = load_data(int(seed), scenario, weekday, float(start_hour), float(size))
mu, sd, n_weeks = pl.baseline(log_tt, holiday, weekday, hist_weeks)     # same weekday, same slot
today, recent = pl.today_and_recent(log_tt, weekday)
z_today = (today - mu) / sd
z_recent = (recent - mu[:, None, :]) / sd[:, None, :]

charts = [pl.run_charts(z_today[i], lam, L, k, h, obs_line) for i in range(n_sec)]
persistent, week_mean = pl.persistent_flags(z_recent)

now = pl.SLOT_LABELS.index(now_label)
status_now = [int(c["status"][now]) for c in charts]
actual_s = pl.to_seconds(today[:, now])
expected_s = pl.to_seconds(mu[:, now])
delay_s = actual_s - expected_s
lo_slot = max(0, now - 2)
smoothed_delay = [
    max(0.0, float(np.mean(pl.to_seconds(today[i, lo_slot : now + 1]) - pl.to_seconds(mu[i, lo_slot : now + 1]))))
    for i in range(n_sec)
]

# ------------------------------------------------------------------ page
st.title("PlanPulse")
st.caption(
    f"Is this delay normal, or does the plan need a look? Demo with synthetic data. "
    f"Comparing with the same time on the last {n_weeks} {weekday_name}s "
    f"({hist_weeks - n_weeks} holiday(s) left out)."
)

tab_over, tab_live, tab_decide, tab_base, tab_log = st.tabs(
    ["Overview", "Live", "Decision", "Baseline", "Log"]
)

# ---- Overview
with tab_over:
    c1, c2, c3 = st.columns(3)
    c1.metric("Look at it", status_now.count(2))
    c2.metric("More traffic than expected", status_now.count(1))
    c3.metric("Normal", status_now.count(0))
    rows = []
    for i, name in enumerate(names):
        rows.append(
            {
                "Section": name,
                "Status": f"{ICON[status_now[i]]} {pl.STATUS_NAMES[status_now[i]]}",
                "Actual (s)": int(round(actual_s[i])),
                "Expected (s)": int(round(expected_s[i])),
                "Delay (s)": int(round(delay_s[i])),
                "EWMA": round(float(charts[i]["ewma"][now]), 2),
                "CUSUM": round(float(charts[i]["cusum"][now]), 2),
                "Baseline": "May have changed" if persistent[i] else "In line",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    with st.expander("How to read this"):
        st.markdown(
            f"- **Expected** is the usual travel time for this section on a {weekday_name} at this time of day, "
            "learned from earlier weeks. Other weekdays are never mixed in.\n"
            "- **More traffic than expected** means the observation is over its control line. "
            "You don't have to do anything.\n"
            "- **Look at it** means the EWMA or CUSUM chart is over its control limit: a sustained shift.\n"
            "- **Baseline: May have changed** means the section was slow on most of the last "
            f"{pl.RECENT_WEEKS} {weekday_name}s, so its expected time in the plan may need updating.\n"
            "- The dashboard advises. The dispatcher decides."
        )
    with st.expander("About this demo"):
        st.markdown(
            "- All data is synthetic (log-normal travel times with weekday-specific rush-hour peaks). "
            "It is not real traffic.\n"
            "- Default settings were tuned on this synthetic data only. Re-tune them on real data.\n"
            "- Real travel times are autocorrelated, which makes false alarms more likely than shown here.\n"
            "- To use real data, replace `simulate()` in `planpulse_logic.py` with a loader that returns "
            "log travel times shaped (sections, weeks, weekdays, 5-minute slots) and a holiday table."
        )

# ---- Decision
with tab_decide:
    sec = st.selectbox("Section", names, index=int(np.argmax(status_now)), key="decide_section")
    i = names.index(sec)
    label, text, projected, delay_cost = pl.recommend(
        status_now[i], smoothed_delay[i], remaining, cost_delay, cost_change, min_delay, bool(persistent[i])
    )
    st.subheader(f"{ICON[status_now[i]]} {label}")
    st.write(text)
    m1, m2, m3 = st.columns(3)
    m1.metric("Current delay (seconds)", f"{smoothed_delay[i]:.0f}")
    m2.metric("Expected delay if unchanged (seconds)", f"{projected:.0f}")
    m3.metric("Cost of delay / cost of change (EUR)", f"{delay_cost:.0f} / {cost_change:.0f}")

    st.markdown("**Possible actions**")
    for j, action in enumerate(ACTIONS):
        st.checkbox(action, key=f"action_{j}_{i}")

    st.markdown("**Record your decision**")
    with st.form("decision_form", clear_on_submit=True):
        decision = st.selectbox("What did you decide?", ["Adjusted the plan", "Kept the plan", "Left it to the driver"])
        note = st.text_input("Note (optional)")
        submitted = st.form_submit_button("Save decision")
    if submitted:
        st.session_state["log"].append(
            {
                "Saved at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Day": weekday_name,
                "Simulated time": now_label,
                "Section": sec,
                "Status": pl.STATUS_NAMES[status_now[i]],
                "Advice": label,
                "Decision": decision,
                "Note": note,
            }
        )
        st.success("Decision saved in the log.")

# ---- Baseline
with tab_base:
    sec = st.selectbox("Section", names, key="base_section")
    i = names.index(sec)

    st.subheader("Expected travel time per weekday (seconds)")
    per_day = {}
    for d, dname in enumerate(pl.WEEKDAYS):
        mu_d, _, _ = pl.baseline(log_tt, holiday, d, hist_weeks)
        per_day[dname] = pl.to_seconds(mu_d[i])
    st.line_chart(
        pd.DataFrame(per_day, index=pl.SLOT_LABELS),
        color=[NAVY, "#2E7D5B", "#C98A1B", "#8A4F7D", RED],
    )
    st.caption("Weekdays differ clearly, so observations are only compared with the same weekday.")

    st.subheader(f"{weekday_name}: expected against the last {pl.RECENT_WEEKS} weeks (seconds)")
    series = {"Expected (history)": pl.to_seconds(mu[i])}
    for r in range(pl.RECENT_WEEKS):
        series[f"{pl.RECENT_WEEKS - r} week(s) ago"] = pl.to_seconds(recent[i, r, :])
    st.line_chart(
        pd.DataFrame(series, index=pl.SLOT_LABELS),
        color=[NAVY, "#B8C0CC", "#A9B2BF", "#9AA4B3", "#8B96A7"],
    )
    day_mask = (pl.HOURS >= 7.0) & (pl.HOURS < 19.0)
    shift = float(np.exp((recent[i][:, day_mask] - mu[i, day_mask]).mean()) - 1.0)
    if persistent[i]:
        st.warning(
            f"This section was slower than normal on most of the last {pl.RECENT_WEEKS} {weekday_name}s "
            f"(about {shift:+.0%} on average). The baseline may have changed, for example because of "
            "long roadworks. Consider updating its expected travel time in the plan."
        )
    else:
        st.success("Recent weeks are in line with the baseline.")
    st.dataframe(
        pd.DataFrame(
            {
                "Week": [f"{pl.RECENT_WEEKS - r} week(s) ago" for r in range(pl.RECENT_WEEKS)],
                "Average deviation (standard units)": np.round(week_mean[i], 2),
            }
        ),
        hide_index=True,
    )
    st.caption("A section is flagged when its average deviation is above 1.0 in at least 3 of the last 4 weeks.")

# ---- Log
with tab_log:
    log = st.session_state["log"]
    if log:
        df = pd.DataFrame(log)
        st.dataframe(df, hide_index=True)
        st.download_button(
            "Download log (CSV)", df.to_csv(index=False).encode("utf-8"), file_name="planpulse_log.csv", mime="text/csv"
        )
        if st.button("Clear log"):
            st.session_state["log"] = []
            st.rerun()
    else:
        st.info("No decisions saved yet. Save one on the Decision tab.")

# ---- Live (last in the script, because the play loop keeps running)
with tab_live:
    st.subheader("Live simulation")
    st.caption(
        f"Plays a {weekday_name} slot by slot against the same slot of earlier {weekday_name}s. "
        "Interacting with another control pauses the simulation."
    )
    lc1, lc2, lc3 = st.columns(3)
    live_section = lc1.selectbox("Section", names, index=1, key="live_section")
    start_label = lc2.select_slider("Start at", options=pl.SLOT_LABELS, value="06:00", key="live_start")
    speed = lc3.slider("Seconds per 5-minute slot", 0.05, 2.0, 0.3, 0.05, key="live_speed")
    b1, b2, b3, b4 = st.columns(4)
    play = b1.button("Play")
    pause = b2.button("Pause")
    step = b3.button("Step")
    reset = b4.button("Reset")

    j = names.index(live_section)
    c = charts[j]
    events = pl.notification_events(c)
    start_idx = pl.SLOT_LABELS.index(start_label)
    obs_s = pl.to_seconds(today[j])
    exp_s = pl.to_seconds(mu[j])
    upper_s = pl.to_seconds(mu[j] + obs_line * sd[j])

    live_key = (weekday, scenario, int(seed), float(start_hour), float(size), int(hist_weeks),
                live_section, float(lam), float(L), float(k), float(h), float(obs_line), start_label)
    if reset or st.session_state["live_key"] != live_key:
        st.session_state["live_key"] = live_key
        st.session_state["live_idx"] = start_idx - 1
        st.session_state["feed"] = []
        st.session_state["playing"] = False

    idx = st.session_state["live_idx"]
    if pause:
        st.session_state["playing"] = False
    if play:
        if idx >= pl.N_SLOTS - 1:
            idx = start_idx - 1
            st.session_state["feed"] = []
        st.session_state["playing"] = True

    ph_status = st.empty()
    st.markdown("**1. Observations** (information only: more traffic than expected)")
    ph1 = st.empty()
    st.markdown("**2. EWMA** (a sustained shift: look at it)")
    ph2 = st.empty()
    st.markdown("**3. CUSUM** (small, persistent shifts: look at it)")
    ph3 = st.empty()
    st.markdown("**Notifications**")
    ph_feed = st.empty()

    def show_feed():
        feed = st.session_state["feed"]
        ph_feed.markdown("\n".join(f"- {line}" for line in reversed(feed)) if feed else "No notifications yet.")

    def emit(i_slot):
        for kind, msg in events.get(i_slot, []):
            st.toast(f"{pl.SLOT_LABELS[i_slot]}: {msg}", icon=TOAST_ICON[kind])
            st.session_state["feed"].append(f"{TOAST_ICON[kind]} {pl.SLOT_LABELS[i_slot]}: {msg}")
        show_feed()

    def draw(i_slot):
        if i_slot >= 0:
            s = int(c["status"][i_slot])
            ph_status.markdown(f"**{pl.SLOT_LABELS[i_slot]}**: {ICON[s]} {pl.STATUS_NAMES[s]}")
        else:
            ph_status.markdown("Press Play or Step to start.")
        ph1.line_chart(
            pd.DataFrame(
                {"Observed (s)": masked(obs_s, i_slot), "Expected (s)": exp_s, "Upper control line (s)": upper_s},
                index=pl.SLOT_LABELS,
            ),
            color=[NAVY, GREY, RED],
        )
        ph2.line_chart(
            pd.DataFrame(
                {"EWMA": masked(c["ewma"], i_slot), "Control limit": pl.ewma_limit(lam, L, pl.N_SLOTS)},
                index=pl.SLOT_LABELS,
            ),
            color=[NAVY, RED],
        )
        ph3.line_chart(
            pd.DataFrame(
                {"CUSUM": masked(c["cusum"], i_slot), "Decision limit": np.full(pl.N_SLOTS, float(h))},
                index=pl.SLOT_LABELS,
            ),
            color=[NAVY, RED],
        )

    if step:
        st.session_state["playing"] = False
        if idx < pl.N_SLOTS - 1:
            idx += 1
            st.session_state["live_idx"] = idx
            emit(idx)

    draw(idx)
    show_feed()

    if st.session_state["playing"]:
        while idx < pl.N_SLOTS - 1:
            time.sleep(speed)
            idx += 1
            st.session_state["live_idx"] = idx
            emit(idx)
            draw(idx)
        st.session_state["playing"] = False
        ph_status.markdown(f"**End of the day** ({pl.SLOT_LABELS[-1]}). Press Reset or Play to run it again.")
