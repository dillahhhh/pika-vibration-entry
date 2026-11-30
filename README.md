# Vibration Trend Classifier

[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) ($20, 1 place).

`main.py` (Python 3.13 standard library only) reads one JSON line
(`timestamps`, `values`) from a `.in` file in `MAKEFUN_INPUT_DIR` and writes
one JSON line (`label`, `onset_time`) to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR`.

## Approach

1. **Active readings (floor).** Inactive periods log a low floor. In log
   space the floor is a tight cluster far below the active level; the floor
   boundary is a log-gap (≥1.5×) whose lower cluster is tight, sits well
   below the upper median, and is time-interleaved with the readings above
   it (a clean time split means a step, not a floor) — or the gap is huge
   (≥6×). Isolated low outliers are trimmed from the cluster test but still
   removed as floor, so they cannot poison the levels. A few tight high
   readings over a broad baseline are a spike, not the active mass.
2. **Insufficient data.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` — before any shape is considered.
3. **Spike first.** The peak is the highest 3-reading rolling median (a lone
   glitch cannot lift it). A spike is a clear elevation that recovers to
   about the pre level; its onset is found by walking back from the elevated
   group to the departure, and it needs ≥3 elevated readings spanning ≥1 day.
4. **Change detection.** A two-constant changepoint scan (prefix sums, O(n))
   finds the best level split; a shift counts only if the median shift is at
   least ~18% in log and the split explains the variance.
5. **Rise vs step.** A change whose post-onset level keeps climbing (late
   post median well above early post median) is `sustained_rise`, with the
   onset from the last return to the pre level (refined with the raw
   readings), falling back to an anchored hinge fit; a level that plateaus
   is `step_stable`, with the onset from the first departure from the pre
   level walking back from the split. A detected change that cannot be
   confirmed (fewer than 6 pre-onset readings spanning 10 days, or fewer
   than 7 post-onset readings spanning 14 days) is `insufficient_data`.
   Otherwise `no_change`.

Deterministic: no randomness, no wall-clock, no network. Runs in well under
the 1.2 s per-case cap (0.06 s at n=5000, 0.16 s at n=30000, linearithmic in
the number of readings).

## Results

- Kit dev examples: **8/8** (onset within tolerance on all four change
  cases, exact on three of them).
- Synthetic stress test (60–120 cases generated to the brief's rules:
  floors, gaps, glitches, restart transients, two operating levels, cycles,
  correlated/heavy-tailed noise, all five labels, rules A/B/C): **~65%**
  overall — step ~86%, no-change ~88%, spike ~57%, insufficient ~50%,
  rise onset is the hardest part (slow-starting rises). The synthetic set
  is deliberately harsher than the dev examples (sparser spikes, wider
  floors), so treat it as a lower bound, not a forecast of the hidden set.
