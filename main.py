#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line (timestamps, values) per .in file in MAKEFUN_INPUT_DIR
and writes one JSON line (label, onset_time) per matching .out file in
MAKEFUN_OUTPUT_DIR. Python 3.13 standard library only, fully deterministic.

Method (see README.md for the full description):
  1. Separate inactive floor readings from active readings in log space.
  2. Rules A/B: too few active readings, or too short an active span, is
     insufficient_data.
  3. A spike (elevation that recovers to the pre-change level) is detected
     from the peak vs. the end level.
  4. Otherwise a two-constant changepoint scan finds a level shift; a
     post-onset level that keeps climbing is a sustained_rise (onset from a
     hinge fit), a plateau is a step_stable.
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
        # (two equally broad levels) fails the same way.
        if len(upper) < 8 and lower[-1] - lower[0] >= upper[-1] - upper[0]:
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


def rise_onset(at, ay, pre_level, pre_sd):
    """Onset of a sustained rise.

    Two estimates are combined. The last return to the pre level (the
    first bin that leaves the pre band and never comes back, refined with
    the raw readings) is exact for a fast-starting rise, but late for a
    slow-starting one. An anchored hinge fitted to fine bin medians
    (pre level fixed) finds the kink of a slow rise. The hinge is used
    only when it sits shortly before the last return; otherwise the
    last return wins.
    """
    m = len(at)
    band_hi = pre_level + max(0.12, 1.5 * pre_sd)
    nb = min(30, max(12, m // 4))
    span = at[-1] - at[0]
    if span <= 0:
        return None
    bins = []
    for b in range(nb):
        lo = at[0] + span * b / nb
        hi = at[0] + span * (b + 1) / nb
        vals = [ay[i] for i in range(m) if lo <= at[i] < hi or
                (b == nb - 1 and at[i] == hi)]
        bins.append(median(vals) if vals else None)
    lr = None
    j = None
    for b in range(nb):
        if bins[b] is None or bins[b] <= band_hi:
            continue
        if all(v is None or v > band_hi for v in bins[b + 1:]):
            j = b
            break
    if j is not None:
        start = at[0] + span * (j - 1) / nb if j > 0 else at[0]
        for k in range(m - 2):
            if at[k] < start:
                continue
            if ay[k] > band_hi and ay[k + 1] > band_hi and \
                    ay[k + 2] > band_hi:
                if k > 0:
                    lr = (at[k - 1] + at[k]) / 2.0
                else:
                    lr = at[k]
                break
    # anchored hinge on fine bin medians: the kink of the rise with the
    # pre level fixed, so a pre-onset drift cannot pull it early
    bh = None
    nb2 = 30
    bt = []
    by = []
    for b in range(nb2):
        lo = at[0] + span * b / nb2
        hi = at[0] + span * (b + 1) / nb2
        vals = [ay[i] for i in range(m) if lo <= at[i] < hi or
                (b == nb2 - 1 and at[i] == hi)]
        if vals:
            bt.append(0.5 * (lo + hi))
            by.append(median(vals))
    if len(bt) >= 13:
        bh = anchored_hinge_onset(bt, by, pre_level)
    if lr is not None and bh is not None and lr - 40.0 <= bh <= lr + 2.0:
        # the hinge is trusted only when the bins before its kink scatter
        # no more than the pre window's own noise: a wider scatter means
        # recurring operating levels, which pull the hinge early
        pre_b = [by[i] for i in range(len(bt)) if bt[i] < bh]
        if len(pre_b) >= 6:
            rng_b = max(pre_b) - min(pre_b)
            if rng_b <= 1.8 * max(pre_sd, 0.05):
                return bh
        return lr
    if lr is not None:
        return lr
    if bh is not None:
        return bh
    return hinge_onset(at, ay)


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
    # peak: the highest 3-reading rolling median (a real spike lifts
    # several consecutive readings; a lone glitch cannot lift a median)
    peak = max(median(ay[max(0, i - 1):i + 2]) for i in range(m))
    # spike: a clear elevation that recovers to (about) the pre level
    if peak - pre_level > SPIKE_MIN and \
            end_level - pre_level < min(0.25, 0.4 * (peak - pre_level)):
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
            # thr, with no gap over 4 days inside the group
            grp = [k]
            j = k + 1
            while j < m and ay[j] > thr and at[j] - at[grp[-1]] <= 4.0:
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
            if len(grp) >= 3 and at[grp[-1]] - onset >= 1.0:
                gmax = max(ay[g] for g in grp)
                if best_grp is None or gmax > best_grp[0]:
                    best_grp = (gmax, onset, i)
            k = j
        if best_grp is not None:
            if confirmed(at, best_grp[2]):
                return ("spike_recovery", round(best_grp[1], 4))
            return ("insufficient_data", None)
    # two-constant changepoint scan (prefix sums, O(m))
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
    if best_s is None:
        return ("no_change", None)
    # level shift from medians (robust to brief transients at the start)
    mean_pre = median(ay[:best_s])
    mean_post = median(ay[best_s:])
    delta = mean_post - mean_pre
    if delta >= CHANGE_MIN and best_e <= 0.85 * sse_null:
        post = ay[best_s:]
        k = len(post)
        third = max(1, k // 3)
        early = median(post[:third])
        late = median(post[-third:])
        if late - early > RISE_MIN:
            onset = rise_onset(at, ay, pre_level, pre_sd)
            if onset is None:
                onset = (at[best_s - 1] + at[best_s]) / 2.0
            k_on = 0
            while k_on < m and at[k_on] < onset:
                k_on += 1
            if confirmed(at, k_on):
                return ("sustained_rise", round(onset, 4))
            return ("insufficient_data", None)
        onset = step_onset(at, ay, best_s, mean_pre, mean_post)
        k_on = 0
        while k_on < m and at[k_on] < onset:
            k_on += 1
        if confirmed(at, k_on):
            return ("step_stable", round(onset, 4))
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
