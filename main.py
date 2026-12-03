#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line (timestamps, values) per .in file in MAKEFUN_INPUT_DIR
and writes one JSON line (label, onset_time) per matching .out file in
MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only, fully deterministic.

Method (see README.md for the full description):
  1. Separate inactive floor readings from active readings in log space.
  2. Rules A/B: too few active readings, or too short an active span, is
     insufficient_data. Rule C: an upward departure only at the very end,
     with 2 to 5 elevated readings, is insufficient_data too.
  3. A spike (elevation that recovers to the pre-change level, judged on
     the readings after the elevated group) is detected from the peak vs.
     the recovered level.
  4. Otherwise a two-constant changepoint scan finds a level shift; a
     post-onset level that keeps climbing is a sustained_rise (onset from
     a hinge fit, a back-extrapolation for accelerating rises, or the last
     return to the pre level), a plateau is a step_stable.
  5. A detected change that cannot be confirmed (too few pre/post readings
     or too short a pre/post span) is insufficient_data; no change is
     no_change.
"""

import json
import math
import os

LN2 = math.log(2.0)
LN6 = math.log(6.0)

CHANGE_MIN = 0.17   # smallest log level shift that counts as a change
RISE_MIN = 0.15     # smallest log climb of the post-onset level = a rise
SPIKE_MIN = 0.35    # smallest log peak above the pre level = a spike


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def tmed(xs):
    """Median of the middle half (drops the outer quarters).

    Robust to brief elevations and dropouts at either end of the window.
    """
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return median(s[n // 4:n - n // 4] or s)


def sd(xs):
    n = len(xs)
    if n < 2:
        return 0.0
    m = sum(xs) / n
    return math.sqrt(sum((x - m) * (x - m) for x in xs) / (n - 1))


def diff_sigma(xs):
    """Robust noise sigma from successive differences (MAD based).

    Operating levels and floor leaks inflate a plain window sd (they put
    a few huge jumps into the window); the median absolute successive
    difference ignores those jumps, and a slow drift contributes almost
    nothing to a one-step difference. AR(1) correlation biases it low,
    which only narrows the departure band a little.
    """
    if len(xs) < 3:
        return 0.0
    d = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    med = median(d)
    mad = median([abs(x - med) for x in d])
    if mad <= 0.0:
        return 0.0
    return mad / 0.6745 / math.sqrt(2.0)


def active_readings(t, y):
    """Split readings into active ones, dropping the inactive floor.

    Returns a list of indices (in time order) that are active.
    The floor is the lowest tight log-cluster separated from the readings
    above it by a large gap. A gap only counts as a floor boundary when
    the lower cluster is time-interleaved with the upper readings (a clean
    time split is a step, not a floor), unless the gap is huge (>= 6x).
    Isolated single low readings amid active ones are glitches and count
    as active.
    """
    n = len(t)
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    floor = set()
    cands = []
    for j in range(n - 1):
        g = ys[j + 1] - ys[j]
        if g >= math.log(1.5):
            cands.append((g, j))
    cands.sort(key=lambda c: -c[0])
    for g, j in cands:
        # trim isolated low outliers (glitches) off the bottom of the
        # lower cluster: they would otherwise break its tightness.
        # Only trim a reading separated by a large gap (>= 2x) and only
        # while at least 3 readings remain in the cluster.
        lo = 0
        while lo + 2 < j and ys[lo + 1] - ys[lo] >= LN2:
            lo += 1
        lower = ys[lo:j + 1]
        upper = ys[j + 1:]
        if len(lower) < 3 or len(upper) < 5:
            continue
        # the lower cluster must be one tight cluster, not two levels
        ig = 0.0
        for k in range(len(lower) - 1):
            d = lower[k + 1] - lower[k]
            if d > ig:
                ig = d
        if ig >= g / 2.0:
            continue
        if lower[-1] - lower[0] >= 2.5:
            continue
        # when the upper cluster is small it may be a spike (a few tight
        # high readings over a broad baseline), not the active mass: then
        # the floor must be tighter than the mass above it. A large step
        # (two equally broad levels) fails the same way. But a floor gap
        # of a full log unit or more (a >= 2.7x regime split) is not a
        # spike edge: with so few active readings the upper cluster IS
        # the active mass (rule A), so the guard only applies to small
        # gaps, where a spike edge can mimic a floor.
        if len(upper) < 8 and g < 1.0 and \
                lower[-1] - lower[0] >= upper[-1] - upper[0]:
            continue
        # the floor must sit well below the upper level, so a recurring
        # low operating level is not mistaken for a floor
        upper_med = median(upper)
        if lower[-1] >= upper_med - LN2:
            continue
        lmax = max(t[i] for i in order[:j + 1])
        umin = min(t[i] for i in order[j + 1:])
        if lmax > umin or g >= LN6:
            # the trimmed low outliers are floor too: they are low
            # readings, and leaving them active would poison the levels
            floor = set(order[:j + 1])
            break
    act = [i for i in range(n) if i not in floor]
    act.sort()
    return act


def confirmed(at, k):
    """True when a change at active index k can be confirmed.

    Needs >= 6 readings strictly before onset spanning >= 10 days, and
    >= 7 readings at/after onset spanning >= 14 days.
    """
    pre_n = k
    post_n = len(at) - k
    if pre_n < 6 or post_n < 7:
        return False
    if k > 0 and at[k - 1] - at[0] < 10.0:
        return False
    if at[-1] - at[k] < 14.0:
        return False
    return True


def step_onset(at, ay, s, pre_level, post_level):
    """Onset of a step: the first departure from the pre level.

    Walks back from the changepoint split while the readings stay above
    the midpoint between the pre and post levels, so a ramp or an
    overshoot does not push the onset late.
    """
    thr = pre_level + 0.3 * (post_level - pre_level)
    i = s
    while i > 0 and ay[i - 1] > thr:
        i -= 1
    if i == 0:
        return at[0]
    return (at[i - 1] + at[i]) / 2.0


def hinge_onset(at, ay):
    """Onset of a sustained rise: kink of y = a + b*max(0, t - tau).

    Scanned over every reading time with O(1) per candidate via prefix
    sums; returns the tau with the smallest SSE, or None.
    """
    m = len(at)
    if m < 13:
        return None
    # prefix sums of t, t^2, y, t*y, y^2
    pt = [0.0]
    pt2 = [0.0]
    py = [0.0]
    pty = [0.0]
    pyy = [0.0]
    for i in range(m):
        ti = at[i]
        yi = ay[i]
        pt.append(pt[-1] + ti)
        pt2.append(pt2[-1] + ti * ti)
        py.append(py[-1] + yi)
        pty.append(pty[-1] + ti * yi)
        pyy.append(pyy[-1] + yi * yi)
    tot_y = py[m]
    tot_yy = pyy[m]
    best = None
    for k in range(6, m - 6):
        tau = at[k]
        nk = m - k
        st = pt[m] - pt[k]
        st2 = pt2[m] - pt2[k]
        sy = tot_y - py[k]
        sty = pty[m] - pty[k]
        su = st - nk * tau
        suu = st2 - 2.0 * tau * st + nk * tau * tau
        suy = sty - tau * sy
        det = m * suu - su * su
        if det <= 0.0:
            continue
        b = (m * suy - su * tot_y) / det
        if b <= 0.0:
            continue
        a = (tot_y * suu - su * suy) / det
        sse = tot_yy - a * tot_y - b * suy
        if best is None or sse < best[0]:
            best = (sse, tau)
    if best is None:
        return None
    return best[1]


def anchored_hinge_onset(bt, by, a):
    """Kink of y = a + b*max(0, t - tau), with the pre level a fixed.

    Fixing the pre level stops the fit from chasing a pre-onset drift
    (recurring operating levels): the flat part must sit at the known
    pre level, so the kink can only move to where the rise truly starts.
    Scanned over every bin time with O(1) per candidate via prefix sums.
    """
    m = len(bt)
    if m < 13:
        return None
    # prefix sums of t, t^2, (y-a), (y-a)^2, t*(y-a)
    pt = [0.0]
    pt2 = [0.0]
    pd = [0.0]
    pd2 = [0.0]
    ptd = [0.0]
    for i in range(m):
        ti = bt[i]
        di = by[i] - a
        pt.append(pt[-1] + ti)
        pt2.append(pt2[-1] + ti * ti)
        pd.append(pd[-1] + di)
        pd2.append(pd2[-1] + di * di)
        ptd.append(ptd[-1] + ti * di)
    best = None
    for k in range(6, m - 6):
        tau = bt[k]
        nk = m - k
        st = pt[m] - pt[k]
        st2 = pt2[m] - pt2[k]
        sdi = pd[m] - pd[k]
        sd2 = pd2[m] - pd2[k]
        std = ptd[m] - ptd[k]
        su = st - nk * tau
        suu = st2 - 2.0 * tau * st + nk * tau * tau
        sud = std - tau * sdi
        if suu <= 0.0:
            continue
        b = sud / suu
        if b <= 0.0:
            continue
        # SSE = sum_{i<k} d_i^2 + sum_{i>=k} (d_i - b*u_i)^2
        sse = pd2[k] + (sd2 - 2.0 * b * sud + b * b * suu)
        if best is None or sse < best[0]:
            best = (sse, tau)
    if best is None:
        return None
    return best[1]


def smooth_bins(at, ay, nb=30):
    """Equal-time bin medians with a 3-bin rolling median.

    Returns (centers, smoothed) with None for empty bins. The rolling
    median stops one glitch or floor bin from resetting a last-return
    scan or bending a hinge fit.
    """
    m = len(at)
    span = at[-1] - at[0]
    bt = []
    by = []
    for b in range(nb):
        lo = at[0] + span * b / nb
        hi = at[0] + span * (b + 1) / nb
        vals = [ay[i] for i in range(m) if lo <= at[i] < hi or
                (b == nb - 1 and at[i] == hi)]
        bt.append(0.5 * (lo + hi))
        by.append(median(vals) if vals else None)
    sy = []
    for b in range(nb):
        neigh = [by[c] for c in (b - 1, b, b + 1)
                 if 0 <= c < nb and by[c] is not None]
        sy.append(median(neigh) if neigh else None)
    return bt, sy


def rise_onset(at, ay, pre_level, band_hi, sigma, pre_sd):
    """Onset of a sustained rise.

    Three estimates, in order of trust:
    1. Back-extrapolation, only for a clearly accelerating rise: the late
       slope of the risen segment must exceed the early slope by 1.6x AND
       the early bins must lie clearly below the late line. A linear,
       decelerating or two-stage rise fails one of the two and never
       reaches it. A slow start stays inside the noise band for days, so
       the last return and the hinge both land late on such a rise;
       extrapolating the late trend back to the pre level recovers the
       kink.
    2. An anchored hinge (pre level fixed) on smoothed bin medians, used
       only when it sits shortly before the last return, the pre-kink
       bins mostly sit near the pre level, and they do not drift upward
       (a drifting baseline pulls the hinge early; recurring operating
       levels scatter but do not drift, so they pass).
    3. The last return to the pre band, from smoothed bin medians.
       The band (passed in) clears the operating levels: it is built
       from the pre window's robust spread, so a recurring high level
       does not trip it, while a point-noise band would.
    """
    m = len(at)
    span = at[-1] - at[0]
    if span <= 0:
        return None
    nb = 30
    bt, sy = smooth_bins(at, ay, nb)
    # last return on the smoothed bins, refined with the raw readings
    lr = None
    for b in range(nb):
        if sy[b] is None or sy[b] <= band_hi:
            continue
        if all(v is None or v > band_hi for v in sy[b + 1:]):
            start = at[0] + span * (b - 1) / nb if b > 0 else at[0]
            for k in range(m - 2):
                if at[k] < start:
                    continue
                if ay[k] > band_hi and ay[k + 1] > band_hi and \
                        ay[k + 2] > band_hi:
                    lr = (at[k - 1] + at[k]) / 2.0 if k > 0 else at[k]
                    break
            if lr is None:
                lr = at[0] + span * b / nb
            break
    # anchored hinge on the smoothed bin medians
    hb_t = [bt[b] for b in range(nb) if sy[b] is not None]
    hb_y = [sy[b] for b in range(nb) if sy[b] is not None]
    bh = None
    if len(hb_t) >= 13:
        bh = anchored_hinge_onset(hb_t, hb_y, pre_level)
    # back-extrapolation for an accelerating rise
    hi_thr = pre_level + max(0.30, 3.0 * sigma)
    risen = [(bt[b], sy[b]) for b in range(nb)
             if sy[b] is not None and sy[b] > hi_thr]
    if len(risen) >= 4 and risen[-1][0] - risen[0][0] >= 15.0:
        half = len(risen) // 2
        early = risen[:half]
        late = risen[half:]
        nl = len(late)
        mt = sum(p[0] for p in late) / nl
        my = sum(p[1] for p in late) / nl
        den = sum((p[0] - mt) ** 2 for p in late)
        if den > 0.0:
            slope = sum((p[0] - mt) * (p[1] - my)
                        for p in late) / den
            icept = my - slope * mt
            if slope > 0.0:
                # slope comparison on bin-median quarters: the late
                # slope must clearly exceed the early slope
                def q_slope(seg):
                    if len(seg) < 2:
                        return 0.0
                    h = len(seg) // 2
                    a = median([p[1] for p in seg[:h]])
                    b2 = median([p[1] for p in seg[h:]])
                    dt = seg[-1][0] - seg[0][0]
                    return (b2 - a) / dt if dt > 0 else 0.0
                es = q_slope(early)
                ls = q_slope(late)
                res = [p[1] - (icept + slope * p[0]) for p in early]
                if ls > 1.6 * max(es, 0.0) and res and \
                        sum(res) / len(res) < -max(0.10, 2.0 * sigma):
                    t_star = (pre_level - icept) / slope
                    if at[0] + 5.0 <= t_star and \
                            (lr is None or t_star < lr) and \
                            (lr is None or t_star >= lr - 60.0):
                        return t_star
    if lr is not None and bh is not None and lr - 40.0 <= bh <= lr + 2.0:
        pre_pairs = [(hb_t[i], hb_y[i]) for i in range(len(hb_t))
                     if hb_t[i] < bh]
        ok = False
        if len(pre_pairs) >= 6:
            near = [y for (_, y) in pre_pairs
                    if abs(y - pre_level) <= max(0.25, 3.0 * sigma)]
            mean_pre_b = sum(y for (_, y) in pre_pairs) / len(pre_pairs)
            rng_b = max(y for (_, y) in pre_pairs) - \
                min(y for (_, y) in pre_pairs)
            ok = len(near) >= 0.6 * len(pre_pairs) and \
                abs(mean_pre_b - pre_level) <= max(0.20, 2.5 * sigma) and \
                rng_b <= 1.8 * max(pre_sd, 0.05)
            if ok:
                # drift test: the pre-kink bins must not trend upward.
                # A slow pre-onset drift pulls the hinge early; recurring
                # operating levels scatter without trending, so they pass.
                # Bins far from the pre level (floor leaks) are excluded,
                # and so are the bins just before the kink: those ARE the
                # rise starting, and their climb is not a pre-drift.
                dp = [(tt, y) for (tt, y) in pre_pairs
                      if abs(y - pre_level) <= max(0.40, 4.0 * sigma)
                      and tt < bh - 10.0]
                if len(dp) >= 6:
                    n = len(dp)
                    mt = sum(p[0] for p in dp) / n
                    my = sum(p[1] for p in dp) / n
                    den = sum((p[0] - mt) ** 2 for p in dp)
                    if den > 0.0:
                        ds = sum((p[0] - mt) * (p[1] - my)
                                 for p in dp) / den
                        # only an UPWARD drift pulls the hinge early; a
                        # downward drift cannot, so it never rejects
                        drift = ds * (bh - dp[0][0])
                        if drift > max(0.12, 1.5 * sigma):
                            ok = False
        if ok:
            return bh
        return lr
    if lr is not None:
        return lr
    if bh is not None:
        return bh
    return hinge_onset(at, ay)


def tail_rule_c(at, ay):
    """Rule C: a clear upward departure only at the very end, with 2 to 5
    elevated active readings (glitches excluded), is insufficient_data.

    Returns (True, first_tail_time) when the rule fires, else (False, None).
    The time test is the brief's own: the last active timestamp minus the
    midpoint between the last pre-departure active timestamp and the first
    elevated tail timestamp is less than 7 days. A tail that decays toward
    the end is a restart transient, not a departure, and a tail that merely
    returns to an earlier sustained high level is not a departure either.
    """
    m = len(at)
    if m < 15:
        return (False, None)
    base = tmed(ay)
    thr = base + 0.35
    # walk back from the end; at most one sub-threshold reading (a glitch)
    # may sit inside the tail
    cnt = 0
    sub = 0
    j = m - 1
    first = None
    while j >= 0:
        if ay[j] > thr:
            cnt += 1
            first = j
            if cnt > 5:
                return (False, None)
        else:
            sub += 1
            if sub >= 2:
                break
        j -= 1
    if cnt < 2 or cnt > 5 or first is None or first < 6:
        return (False, None)
    pre_idx = first - 1
    mid = 0.5 * (at[pre_idx] + at[first])
    if at[-1] - mid >= 7.0:
        return (False, None)
    tail = [ay[i] for i in range(first, m) if ay[i] > thr]
    tail_med = median(tail)
    # the tail must stay up: a tail whose elevated readings fall back
    # toward the baseline is a decaying restart transient, not a departure
    if len(tail) >= 3:
        if median(tail[-2:]) < median(tail[:2]) - 0.25:
            return (False, None)
    # a return to an earlier sustained high level is not a departure
    for a in range(0, first - 3):
        w = ay[a:a + 4]
        if median(w) > base + 0.35 and median(w) > tail_med - 0.15:
            return (False, None)
    return (True, at[first])


def classify(t, v):
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = []
    for x in v:
        if x <= 0.0 or not math.isfinite(x):
            y.append(0.0)
        else:
            y.append(math.log(x))
    act = active_readings(t, y)
    m = len(act)
    at = [t[i] for i in act]
    ay = [y[i] for i in act]
    # rule A: too few active readings; rule B: active span too short
    if m < 15 or at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)
    span = at[-1] - at[0]
    # pre level: first fifth of the span; end level: last fifth
    pre = [ay[i] for i in range(m) if at[i] <= at[0] + 0.2 * span]
    if len(pre) < 3:
        pre = ay[:max(3, m // 5)]
    end = [ay[i] for i in range(m) if at[i] >= at[-1] - 0.2 * span]
    if len(end) < 3:
        end = ay[-max(3, m // 5):]
    # pre level: first fifth of the span; end level: last fifth
    pre_level = tmed(pre)
    end_level = tmed(end)
    pre_sd = sd(pre)
    # robust noise scale for the onset band and the hinge gate
    sigma = diff_sigma(ay)
    # the departure band clears the operating levels: the pre window's
    # robust (MAD) spread, so a recurring high level does not trip it
    pre_med = median(pre)
    pre_spread = 1.4826 * median([abs(x - pre_med) for x in pre])
    band_hi = pre_level + max(0.15, 1.5 * pre_spread)
    # peak: the highest 3-reading rolling median (a real spike lifts
    # several consecutive readings; a lone glitch cannot lift a median)
    peak = max(median(ay[max(0, i - 1):i + 2]) for i in range(m))
    cand = None  # (label, onset) once a change is found
    # spike: a clear elevation that recovers to (about) the pre level.
    # Recovery is judged on the readings AFTER each elevated group, not
    # on the last fifth: a few late glitches can lift the last fifth and
    # hide a real recovery, and a tail spike has no post readings at all.
    # The peak must also tower over the recovered level, so a small step
    # with a brief overshoot is not read as a spike.
    if peak - pre_level > SPIKE_MIN:
        thr = pre_level + 0.25 * (peak - pre_level)
        # collect every qualifying elevated group; a noise excursion can
        # form one early in the series, so the best group (highest peak)
        # is the spike, not the first group found
        best_grp = None
        k = 0
        while k < m:
            if ay[k] <= thr:
                k += 1
                continue
            # the elevated group around k: consecutive readings above
            # thr, with no gap over 7 days inside the group (sparse
            # sampling can leave multi-day holes inside a real spike)
            grp = [k]
            j = k + 1
            while j < m and ay[j] > thr and at[j] - at[grp[-1]] <= 7.0:
                grp.append(j)
                j += 1
            # walk back from the group to the departure: the rising edge
            # of a spike sits below thr, so the first reading above thr
            # is days after the true onset
            low = pre_level + 0.1 * (peak - pre_level)
            i = k
            while i > 0 and ay[i - 1] > low and at[k] - at[i - 1] <= 10.0:
                i -= 1
            onset = (at[i - 1] + at[i]) / 2.0 if i > 0 else at[i]
            gmax = max(ay[g] for g in grp)
            # recovery: the level in the 30 days after the group ends
            # (bounded work per group; a longer look would be
            # quadratic in the number of excursions). Fewer than 3
            # readings there means the spike sits at the very end, so
            # fall back to the last-fifth level.
            post = []
            q = grp[-1] + 1
            while q < m and at[q] <= at[grp[-1]] + 30.0:
                if at[q] > at[grp[-1]] + 1.0:
                    post.append(ay[q])
                q += 1
            rec = tmed(post) if len(post) >= 3 else end_level
            strong = gmax - pre_level > 0.6
            # a two-reading group must clearly span multiple days: a
            # brief two-reading excursion is a restart transient, not a
            # spike (the walk-back onset inflates the span, so the
            # group's own first-to-last time is what counts)
            gspan = at[grp[-1]] - at[grp[0]]
            if (len(grp) >= 3 or (len(grp) >= 2 and strong and
                                  gspan >= 3.0)) and \
                    at[grp[-1]] - onset >= 1.0 and \
                    gmax - rec > SPIKE_MIN and \
                    rec - pre_level < min(0.25, 0.4 * (peak - pre_level)):
                if best_grp is None or gmax > best_grp[0]:
                    best_grp = (gmax, onset, i)
            k = j
        if best_grp is not None:
            if confirmed(at, best_grp[2]):
                cand = ("spike_recovery", best_grp[1])
            else:
                cand = ("insufficient_data", None)
    # two-constant changepoint scan (prefix sums, O(m))
    if cand is None:
        s1 = [0.0]
        s2 = [0.0]
        for val in ay:
            s1.append(s1[-1] + val)
            s2.append(s2[-1] + val * val)

        def seg_sse(a, b):
            cnt = b - a
            if cnt <= 0:
                return 0.0
            d1 = s1[b] - s1[a]
            d2 = s2[b] - s2[a]
            return d2 - d1 * d1 / cnt

        sse_null = seg_sse(0, m)
        best_e = None
        best_s = None
        for s in range(4, m - 3):
            e = seg_sse(0, s) + seg_sse(s, m)
            if best_e is None or e < best_e:
                best_e = e
                best_s = s
        if best_s is not None:
            # level shift from medians (robust to brief transients at
            # the start)
            mean_pre = median(ay[:best_s])
            mean_post = median(ay[best_s:])
            delta = mean_post - mean_pre
            # with a short post segment, the shift must survive removing
            # the single highest post reading: a 1-2 reading tail
            # excursion is not a change (a genuine late change shifts all
            # of its few post readings, so its trimmed median stays up)
            sustained = True
            if len(ay) - best_s < 10 and len(ay) - best_s > 1:
                post_sorted = sorted(ay[best_s:])
                trim_med = median(post_sorted[:-1])
                sustained = trim_med - mean_pre >= 0.10
            if delta >= CHANGE_MIN and best_e <= 0.85 * sse_null \
                    and sustained:
                r_on = rise_onset(at, ay, pre_level, band_hi, sigma,
                                  pre_sd)
                s_on = step_onset(at, ay, best_s, mean_pre, mean_post)
                onset_c = r_on if r_on is not None else s_on
                if onset_c is None:
                    onset_c = (at[best_s - 1] + at[best_s]) / 2.0
                # rise vs step: the post-split level keeps climbing --
                # the late third of the post-split readings sits well
                # above the early third. (A transition-width test was
                # tried and dropped: operating levels creeping up after
                # a step stretch it past any threshold that still
                # catches a saturating rise.)
                post = ay[best_s:]
                k = len(post)
                third = max(1, k // 3)
                trend = median(post[-third:]) - median(post[:third])
                if trend > RISE_MIN:
                    onset = r_on if r_on is not None else onset_c
                    k_on = 0
                    while k_on < m and at[k_on] < onset:
                        k_on += 1
                    if confirmed(at, k_on):
                        cand = ("sustained_rise", onset)
                    else:
                        cand = ("insufficient_data", None)
                else:
                    onset = s_on
                    k_on = 0
                    while k_on < m and at[k_on] < onset:
                        k_on += 1
                    if confirmed(at, k_on):
                        cand = ("step_stable", onset)
                    else:
                        cand = ("insufficient_data", None)
    # rule C: an upward departure only at the very end, with 2 to 5
    # elevated readings, is insufficient_data -- unless an earlier
    # confirmed change already explains the series
    c_hit, tail_start = tail_rule_c(at, ay)
    if cand is not None and cand[0] != "insufficient_data":
        if c_hit and cand[1] is not None and cand[1] >= tail_start:
            return ("insufficient_data", None)
        onset = cand[1]
        return (cand[0], round(onset, 4) if onset is not None else None)
    if cand is not None:
        return ("insufficient_data", None)
    if c_hit:
        return ("insufficient_data", None)
    # a downward shift has no change label: it is a regime return
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError as exc:
        sys.stderr.write("cannot list input dir: %s\n" % exc)
        return 1
    ins = [nm for nm in names if nm.endswith(".in")]
    if not ins:
        sys.stderr.write("no .in files in %s\n" % in_dir)
        return 1
    os.makedirs(out_dir, exist_ok=True)
    for nm in ins:
        with open(os.path.join(in_dir, nm), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        t = data["timestamps"]
        v = data["values"]
        label, onset = classify(t, v)
        if onset is not None:
            onset = min(max(onset, t[0]), t[-1])
        out = {"label": label, "onset_time": onset}
        stem = nm[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
