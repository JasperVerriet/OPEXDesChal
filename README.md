# PlanPulse (template)

A signal-or-noise dashboard for last-mile dispatchers. It compares today's travel times with
what is normal for each road section at that time of day, and shows Normal, Watch or Review plan.
The dashboard advises. The dispatcher decides.

## Run it
```
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: the dashboard (tabs: Overview, Section detail, Decision, Baseline, Log)
- `planpulse_logic.py`: signal logic (baseline, EWMA, CUSUM, status, advice). No Streamlit needed.
- `.streamlit/config.toml`: colours and font

## How the signal works
1. Baseline: for every section and 15-minute slot, the mean and spread of the log travel time over 30 days
   (log, because travel times are skewed to the right).
2. Today's deviation is turned into a z-score per slot.
3. Two charts run on the z-scores: EWMA (sustained rise) and CUSUM (small, persistent rises; capped at 2h).
4. Status: Review plan needs the EWMA or CUSUM limit to be crossed in 2 slots in a row.
   Watch needs the warning level in 2 slots in a row. Otherwise Normal.
5. Baseline check: a section slower than normal on 3 of the last 5 days is flagged
   ("baseline may have changed"), so the plan's expected time can be updated.
6. Advice: compares the expected cost of the delay with the cost of changing the plan,
   and says "no action recommended" when the delay is below a minimum.

## Results on the synthetic data (default settings)
| Check | Result |
|---|---|
| Review raised on a normal day (per section-day) | 3.9% |
| Watch or Review raised on a normal day | 9.3% |
| +50% incident (2 hours) detected | 200 of 200 runs |
| Median time from incident start to Review, +50% | 1800 seconds |
| +25% incident detected | 187 of 200 runs |
| Median time from incident start to Review, +25% | 3600 seconds |
| Baseline-change flag on the affected section | 200 of 200 runs |
| Baseline-change flag on unaffected sections | 0 of 200 runs |

These numbers come from synthetic data with independent noise. Real travel times are autocorrelated,
so expect more false alarms and re-tune the settings on real data.

## Use real data
Replace `simulate()` in `planpulse_logic.py` with a loader that returns log travel times with shape
(sections, days, time slots): 30 history days, then 5 recent days, then today.

## Status of this template
The signal logic was tested with numpy and pandas. The Streamlit page was checked with a stand-in for
Streamlit (every tab, scenario and time edge case runs without errors), but it has not been viewed in a real
browser. Run it once and check the layout.
