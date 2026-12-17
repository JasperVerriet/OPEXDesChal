"""PlanPulse signal logic (demo with synthetic data).

Research outcomes built in:
- Observations are only compared with observations from the SAME weekday and the SAME time slot
  (5-minute slots), taken from earlier weeks. Weekday holidays are left out of the baseline.
- Three charts per road section: (1) observations against an upper control line,
  (2) EWMA, (3) one-sided CUSUM.
- Chart 1 only gives information ("more traffic than expected, no action needed").
  EWMA and CUSUM tell the dispatcher to look at the situation.

Plain numpy, so it can be tested without Streamlit. Travel times are in seconds.
Data arrays have the shape (sections, weeks, weekdays, slots).
"""

import numpy as np

# ---------------------------------------------------------------- setup
SECTIONS = {
    "A": 900,
    "B": 1200,
    "C": 1000,
    "D": 1100,
    "E": 800,
}  # name -> base travel time in seconds

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]

SLOT_MIN = 5
START_H = 6
END_H = 20
N_SLOTS = (END_H - START_H) * 60 // SLOT_MIN          # 168
SLOT_SECONDS = SLOT_MIN * 60
SLOT_LABELS = [
    f"{START_H + (i * SLOT_MIN) // 60:02d}:{(i * SLOT_MIN) % 60:02d}" for i in range(N_SLOTS)
]
HOURS = START_H + np.arange(N_SLOTS) * SLOT_MIN / 60.0

HIST_WEEKS = 12      # earlier weeks that can be used for the baseline
RECENT_WEEKS = 4     # most recent weeks before "today", used to check whether the baseline moved
N_WEEKS = HIST_WEEKS + RECENT_WEEKS + 1   # the last week contains "today"

STATUS_NAMES = ["Normal", "More traffic than expected", "Look at it"]
MSG_INFO = "More traffic than expected. You don't have to do anything."
MSG_CHECK = "{} crossed its control limit. Please look at it."

SCENARIO_NORMAL = "Normal day"
SCENARIO_INCIDENT = "One-off incident today (section B)"
SCENARIO_BASELINE = "Baseline has changed (roadworks, section C)"
SCENARIOS = [SCENARIO_NORMAL, SCENARIO_INCIDENT, SCENARIO_BASELINE]

# Default chart settings (tuned on the synthetic data, see README)
DEFAULTS = {"lam": 0.2, "L": 3.8, "k": 0.75, "h": 9.0, "obs_line": 3.0}

# ---------------------------------------------------------------- synthetic data
# Illustrative weekday patterns, loosely inspired by the shape of the national rush-hour
# peaks per weekday: a strong Tuesday and Thursday, a weaker Wednesday, hardly any morning
# peak on Friday and an earlier, wider afternoon peak on Friday. Not real traffic data.
MORNING_AMP = [0.30, 0.42, 0.18, 0.35, 0.05]
EVENING_AMP = [0.22, 0.38, 0.30, 0.38, 0.30]
EVENING_PEAK = [17.5, 17.5, 17.5, 17.5, 16.3]
EVENING_SD = [0.9, 0.9, 0.9, 0.9, 1.3]


def rush_factor(weekday):
    """Expected slow-down factor over the day for one weekday (recurring congestion)."""
    morning = MORNING_AMP[weekday] * np.exp(-((HOURS - 8.2) ** 2) / (2 * 0.7 ** 2))
    evening = EVENING_AMP[weekday] * np.exp(
        -((HOURS - EVENING_PEAK[weekday]) ** 2) / (2 * EVENING_SD[weekday] ** 2)
    )
    return 1.0 + morning + evening


def simulate(seed=42, scenario=SCENARIO_INCIDENT, weekday=1, start_hour=9.0, size=0.5,
             duration_h=2.0):
    """Return (log travel times, holiday flags).

    log_tt has shape (sections, N_WEEKS, 5 weekdays, N_SLOTS); the last week holds "today".
    holiday has shape (N_WEEKS, 5). Travel times are log-normal (skewed to the right).
    REPLACE this function with a loader for real data in the same shape to use real data.
    """
    rng = np.random.default_rng(seed)
    n_sec = len(SECTIONS)
    base = np.array(list(SECTIONS.values()), dtype=float)[:, None, None, None]
    pattern = np.stack([rush_factor(d) for d in range(5)])[None, None, :, :]
    week_effect = rng.normal(0.0, 0.02, size=(n_sec, N_WEEKS, 5, 1))
    log_tt = rng.normal(np.log(base * pattern) + week_effect, 0.10)

    # a few weekday holidays in the history: no rush-hour peaks, flagged so they can be excluded
    holiday = np.zeros((N_WEEKS, 5), dtype=bool)
    for w, d in zip(rng.choice(HIST_WEEKS, size=3, replace=False), rng.integers(0, 5, size=3)):
        holiday[w, d] = True
        log_tt[:, w, d, :] = rng.normal(np.log(base[:, 0, 0, :]), 0.10, size=(n_sec, N_SLOTS))

    if scenario == SCENARIO_INCIDENT:
        mask = (HOURS >= start_hour) & (HOURS < start_hour + duration_h)
        log_tt[1, -1, weekday, mask] += np.log1p(size)
    elif scenario == SCENARIO_BASELINE:
        mask = HOURS >= 7.0
        for w in range(N_WEEKS - RECENT_WEEKS - 1, N_WEEKS):
            log_tt[2, w][:, mask] += np.log1p(size * 0.5)
    return log_tt, holiday


# ---------------------------------------------------------------- baseline (same weekday, same slot)
def _smooth(a, k):
    """Moving average over +-k neighbouring slots (same weekday)."""
    if k == 0:
        return a
    padded = np.pad(a, ((0, 0), (k, k)), mode="edge")
    kernel = np.ones(2 * k + 1) / (2 * k + 1)
    return np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, padded)


def baseline(log_tt, holiday, weekday, hist_weeks=HIST_WEEKS):
    """Expected log travel time and spread per section and slot for ONE weekday.

    Only the same weekday of earlier weeks is used, and holidays are left out.
    Returns (mu, sd, number of weeks used).
    """
    first = HIST_WEEKS - hist_weeks
    weeks = [w for w in range(first, HIST_WEEKS) if not holiday[w, weekday]]
    hist = log_tt[:, weeks, weekday, :]                 # (sections, weeks used, slots)
    mu = _smooth(hist.mean(axis=1), 1)
    var = _smooth(hist.var(axis=1, ddof=1), 2)           # spread pooled over neighbouring slots
    sd = np.sqrt(np.maximum(var, 0.03 ** 2))
    return mu, sd, len(weeks)


def today_and_recent(log_tt, weekday):
    today = log_tt[:, -1, weekday, :]
    recent = log_tt[:, HIST_WEEKS:HIST_WEEKS + RECENT_WEEKS, weekday, :]
    return today, recent


def to_seconds(log_values):
    return np.exp(log_values)


# ---------------------------------------------------------------- charts and notifications
def ewma_limit(lam, L, n):
    """Upper control limit of the EWMA of z-scores (exact for the first slots)."""
    t = np.arange(1, n + 1)
    sigma = np.sqrt(lam / (2.0 - lam) * (1.0 - (1.0 - lam) ** (2 * t)))
    return L * sigma


def run_charts(z, lam=DEFAULTS["lam"], L=DEFAULTS["L"], k=DEFAULTS["k"], h=DEFAULTS["h"],
               obs_line=DEFAULTS["obs_line"]):
    """The three charts on z-scores (deviation from expected, in standard deviations).

    1. observations: over the line when z > obs_line (information only)
    2. EWMA with upper control limit
    3. one-sided (upper) tabular CUSUM with decision limit h, capped at 2h so that it recovers
       soon after a disruption ends
    status per slot: 0 Normal, 1 More traffic than expected, 2 Look at it (EWMA or CUSUM over).
    """
    z = np.asarray(z, dtype=float)
    n = len(z)
    ewma = np.zeros(n)
    cusum = np.zeros(n)
    e = 0.0
    c = 0.0
    for i, zi in enumerate(z):
        e = lam * zi + (1.0 - lam) * e
        c = min(max(0.0, c + zi - k), 2.0 * h)
        ewma[i] = e
        cusum[i] = c
    limit = ewma_limit(lam, L, n)
    obs_over = z > obs_line
    ewma_over = ewma > limit
    cusum_over = cusum > h
    status = np.zeros(n, dtype=int)
    status[obs_over] = 1
    status[ewma_over | cusum_over] = 2
    return {
        "z": z, "ewma": ewma, "cusum": cusum, "ewma_limit": limit,
        "cusum_limit": np.full(n, float(h)), "obs_line": float(obs_line),
        "obs_over": obs_over, "ewma_over": ewma_over, "cusum_over": cusum_over, "status": status,
    }


REARM_SLOTS = 6   # a chart must stay under its line for 6 slots (30 minutes) before it can notify again


def _edges(flags, rearm=REARM_SLOTS):
    """True only when a chart goes over its line, not while it stays over or flickers around it."""
    flags = np.asarray(flags, dtype=bool)
    out = np.zeros(len(flags), dtype=bool)
    for i in range(len(flags)):
        if flags[i] and not flags[max(0, i - rearm):i].any():
            out[i] = True
    return out


def notification_events(sig):
    """Notifications per slot index: list of (kind, message).

    kind 'info': observations over the line, nothing to do.
    kind 'check': EWMA and/or CUSUM over their limit, the dispatcher should look at it.
    A notification is sent when a chart crosses its line, not while it stays over it, and not again
    until the chart has stayed under its line for REARM_SLOTS slots.
    """
    info = _edges(sig["obs_over"])
    ew = _edges(sig["ewma_over"])
    cu = _edges(sig["cusum_over"])
    out = {}
    for i in np.where(info | ew | cu)[0]:
        items = []
        if info[i]:
            items.append(("info", MSG_INFO))
        if ew[i] or cu[i]:
            names = " and ".join(n for n, f in (("EWMA", ew[i]), ("CUSUM", cu[i])) if f)
            items.append(("check", MSG_CHECK.format(names)))
        out[int(i)] = items
    return out


def persistent_flags(z_recent, min_weeks=3, z_level=1.0, day_from=7.0, day_to=19.0):
    """Was a section slower than normal on most recent weeks (same weekday)?

    z_recent has shape (sections, recent weeks, slots). Returns (flags, mean z per week).
    """
    mask = (HOURS >= day_from) & (HOURS < day_to)
    week_mean = z_recent[:, :, mask].mean(axis=2)
    return (week_mean > z_level).sum(axis=1) >= min_weeks, week_mean


# ---------------------------------------------------------------- decision
def recommend(status, delay_s, remaining_sections, cost_per_60s, cost_of_change,
              min_delay_s, persistent):
    """Return (label, explanation, projected_delay_s, delay_cost). The tool advises."""
    delay_s = max(float(delay_s), 0.0)
    projected = delay_s * remaining_sections
    delay_cost = projected / 60.0 * cost_per_60s

    if status == 0:
        label = "Keep plan"
        text = "Travel time is within the normal range for this weekday and time of day."
    elif status == 1:
        label = "Keep plan"
        text = ("There is more traffic than expected, but the longer-term charts do not show a "
                "sustained shift. You don't have to do anything.")
    elif delay_s < min_delay_s:
        label = "No action recommended"
        text = (f"The charts signal a shift, but the delay ({delay_s:.0f} s) is below the minimum "
                f"of {min_delay_s:.0f} s that justifies a change.")
    elif delay_cost > cost_of_change:
        label = "Adjust plan"
        text = (f"The expected cost of the delay (EUR {delay_cost:.0f}) is higher than the "
                f"cost of changing the plan (EUR {cost_of_change:.0f}).")
    else:
        label = "Look at it, change probably not worth it"
        text = (f"The charts signal a shift, but the expected cost of the delay "
                f"(EUR {delay_cost:.0f}) is not higher than the cost of changing the plan "
                f"(EUR {cost_of_change:.0f}).")
    if persistent:
        text += (" This section has also been slow on most recent weeks, so its expected "
                 "travel time may need updating in the plan.")
    return label, text, projected, delay_cost
