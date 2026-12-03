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
   readings over a broad baseline are a spike, not the active mass — but
   only when the gap is small (<1 log unit): with a ≥2.7× regime split
   and just a handful of active readings, the upper cluster IS the active
   mass (rule A).
2. **Insufficient data.** Fewer than 15 active readings, or an active span
   under 14 days, is `insufficient_data` — before any shape is considered.
   Rule C is implemented too: a clear upward departure only at the very
   end, with 2 to 5 elevated readings (glitches excluded, under 7 days by
   the brief's midpoint test), is `insufficient_data` unless an earlier
   confirmed change already explains the series. A decaying tail is a
   restart transient, not a departure, and a return to an earlier high
   level is not a departure either.
3. **Spike first.** The peak is the highest 3-reading rolling median (a lone
   glitch cannot lift it). A spike is a clear elevation that recovers to
   about the pre level, judged on the readings in the 30 days after the
   elevated group — not on the last fifth, whose median a few late
   glitches can lift. The peak must also tower over the recovered level,
   so a small step with a brief overshoot is not read as a spike. Groups
   allow multi-day gaps (sparse sampling); a two-reading group must span
   at least 3 days, or it is a restart transient.
4. **Change detection.** A two-constant changepoint scan (prefix sums, O(n))
   finds the best level split; a shift counts only if the median shift is at
   least ~18% in log and the split explains the variance. With a short
   post segment the shift must survive removing the single highest post
   reading — a 1–2 reading tail excursion is not a change.
5. **Rise vs step.** A change whose post-split level keeps climbing (late
   post median well above early post median) is `sustained_rise`; a level
   that plateaus is `step_stable`, with the onset from the first departure
   from the pre level walking back from the split. The rise onset comes
   from the last return to the pre level (band built from the pre window's
   robust MAD spread, so recurring operating levels do not trip it),
   falling back to an anchored hinge fit (pre level fixed) that is only
   trusted when the pre-kink bins sit near the pre level, do not drift
   upward, and do not scatter more than the pre window itself — or, for
   a clearly accelerating rise, a back-extrapolation of the late trend to
   the pre level. A detected change that cannot be confirmed (fewer than
   6 pre-onset readings spanning 10 days, or fewer than 7 post-onset
   readings spanning 14 days) is `insufficient_data`.
   Otherwise `no_change`.

Deterministic: no randomness, no wall-clock, no network. Runs in well under
the 1.2 s per-case cap (0.07 s at n=5000, 0.37 s at n=30000, linearithmic in
the number of readings).

## Results

- Kit dev examples: **8/8** (onset within tolerance on all four change
  cases, exact on three of them).
- Synthetic stress test, v2 (60–120 cases per seed generated to the brief's
  rules: floors, gaps, glitches, restart transients, two operating levels,
  cycles, correlated/heavy-tailed noise, all five labels, rules A/B/C):
  **124/180 (69%) on seeds 1–3 and 115/180 (64%) on fresh seeds 4–6 —
  239/360 (66%) combined, up from v1's 222/360 (62%)**. Per label on
  seeds 1–3: rise 15/34, step 28/32, spike 17/32, no-change 34/36,
  insufficient 30/46. The synthetic set is deliberately harsher than the
  dev examples (sparser spikes, wider floors), so treat it as a lower
  bound, not a forecast of the hidden set. Hardest remaining parts: rise
  onsets when an operating level sits right before the rise (the hinge
  reads the level jump as the kink), spikes swallowed by a floor interval,
  and fast saturating rises read as steps.
