"""Vibration trend classifier and onset estimator."""
import json
import math
import os
import sys


def read_case(p):
    d = json.load(open(p, encoding="utf-8"))
    return [float(x) for x in d["timestamps"]], [float(x) for x in d["values"]]


def med(xs):
    s = sorted(xs)
    q = len(s)
    if not q:
        return 0.0
    return s[q // 2] if q % 2 else 0.5 * (s[q // 2 - 1] + s[q // 2])


def mad(xs):
    if len(xs) < 3:
        return 0.0
    m = med(xs)
    return med([abs(x - m) for x in xs])


def floor_cut(vs):
    s = sorted(vs)
    n = len(s)
    if n < 20:
        return None
    best = None
    for j in range(1, n // 2):
        g = s[j + 1] - s[j]
        if best is None or g > best[0]:
            best = (g, j)
    if best is None:
        return None
    g, j = best
    low = s[: j + 1]
    if g < 0.4:
        return None
    if low[-1] > 0 and s[j + 1] / max(low[-1], 1e-12) < 4.0:
        return None
    if (low[-1] - low[0]) > 0.6 * g:
        return None
    return 0.5 * (s[j] + s[j + 1])


def roll(vals, w):
    h = w // 2
    return [med(vals[max(0, i - h):min(len(vals), i + h + 1)]) for i in range(len(vals))]


def local_noise(ys, win=9):
    d = [abs(ys[i + 1] - ys[i]) for i in range(len(ys) - 1)]
    out = []
    h = win // 2
    for i in range(len(d)):
        seg = d[max(0, i - h):min(len(d), i + h + 1)]
        out.append(med(seg))
    return out



def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    cut = floor_cut(vs)
    if cut is not None:
        act = [(t, math.log(v)) for t, v in zip(ts, vs) if v > cut]
    else:
        act = [(t, math.log(v)) for t, v in zip(ts, vs)]
    na = len(act)
    if na < 15:
        return "insufficient_data", None
    if act[-1][0] - act[0][0] < 14.0:
        return "insufficient_data", None
    ts_a = [p[0] for p in act]
    ys_a = [p[1] for p in act]

    base = med(ys_a[: max(8, na // 3)])
    ln = local_noise(ys_a)
    sig = max(0.03, 1.4826 * med(ln))
    sm = roll(ys_a, 5)

    RUN = 6
    runs = []
    i = 0
    while i < na:
        if sm[i] > base + max(2.2 * sig, 0.06):
            j = i
            while j + 1 < na and sm[j + 1] > base + max(1.4 * sig, 0.04):
                j += 1
            if j - i + 1 >= RUN:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1

    for a, b in reversed(runs):
        after = ys_a[b + 1:]
        if len(after) >= 5 and (ts_a[-1] - ts_a[b]) >= 8.0:
            top = max(ys_a[a:b + 1])
            if top - base > 2.2 * sig and med(after) <= base + 0.40 * (top - base):
                return "spike_recovery", ts_a[a]

    onset_i = None
    for a, b in runs:
        if a < max(6, na // 8):
            continue
        pre = ys_a[:a]
        post = ys_a[a:]
        if len(pre) < 6 or len(post) < 7:
            continue
        if (ts_a[-1] - ts_a[a]) < 14.0:
            continue
        if med(post[len(post) // 2:]) > base + 1.5 * sig:
            onset_i = a
            break
    if onset_i is None:
        return "no_change", None

    pre = ys_a[:onset_i]
    post = ys_a[onset_i:]
    on_t = ts_a[onset_i]
    if ts_a[onset_i - 1] - ts_a[0] < 10.0:
        return "insufficient_data", None

    h = len(post) // 2
    climb = med(post[h:]) - med(post[:h])
    rise = med(post) - med(pre)
    if climb > 0.5 * rise and climb > 0.8 * sig and rise > 0:
        return "sustained_rise", on_t
    return "step_stable", on_t


def main():
    indir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    outdir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(outdir, exist_ok=True)
    if len(sys.argv) > 1:
        names = [sys.argv[1] if sys.argv[1].endswith(".in") else sys.argv[1] + ".in"]
    else:
        names = sorted(f for f in os.listdir(indir) if f.endswith(".in"))
    for nm in names:
        ts, vs = read_case(os.path.join(indir, nm))
        lab, onset = classify(ts, vs)
        with open(os.path.join(outdir, nm[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"label": lab, "onset_time": onset}) + "\n")


if __name__ == "__main__":
    main()
