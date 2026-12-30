"""Can the follow-up design recover a known effect? Real exposures, synthetic outcomes only. One process, a few seconds.
Usage: python sim_design.py <folder with the small exposure files>

Unit: country c x field f. Outcome: change in ln(top-10% papers) 2007-11 -> 2018-22, country and field means removed.
Exposure: z = s_c * a_f; s_c = log specialisation in AI topics 2002-11, a_f = rise in the field's world share of papers using
machine learning. Control: the same with specialisation in the rest of computer science."""
import json
import sys

import numpy as np

D = sys.argv[1]
g = lambda n: {x["key"].split("/")[-1]: x["count"] for x in json.load(open(f"{D}/{n}.json", encoding="utf8"))["group_by"]}
ai, cs, al = g("s_ai"), g("s_cs"), g("s_all")
C = [c for c in sorted(al, key=al.get, reverse=True) if c != "unknown" and ai.get(c, 0) >= 20][:60]
get = lambda d: np.array([d[c] for c in C], float)
z1 = lambda v: (v - v.mean()) / v.std()
s, o = z1(np.log(get(ai) / get(al))), z1(np.log((get(cs) - get(ai)) / get(al)))
a1, n1, a0, n0 = g("search"), g("allfield"), g("a_pre"), g("all_pre")
F = [f for f in sorted(n1) if f != "17"]  # computer science itself is left out
rise = 100 * np.array([a1.get(f, 0) / n1[f] - a0.get(f, 0) / n0[f] for f in F])
a = z1(rise)
N, K = len(C), len(F)
dm = lambda x: x - x.mean(-1, keepdims=True) - x.mean(-2, keepdims=True) + x.mean((-1, -2), keepdims=True)
Z, O = dm(np.outer(s, a)), dm(np.outer(o, a))
print(f"{N} countries, {K} fields; corr(AI, other-CS specialisation) = {np.corrcoef(s, o)[0, 1]:.2f}; field rise {rise.min():.2f} to {rise.max():.2f} points")
rng = np.random.default_rng(0)


ZR = Z - O * (Z * O).sum() / (O * O).sum()
# the same 199 reassignments of AI specialisation to countries serve every replicate; the outcomes are what vary
# (only the part of it that other computer science does not explain: permuting s itself rejects a true null 22% of the time)
own = s - o * (s @ o) / (o @ o)
PM = np.stack([dm(np.outer(own[rng.permutation(N)], a)) for _ in range(199)])


def est(y):
    """Slope on z given the control, its country-clustered error, and the permutation p value (Freedman-Lane)."""
    y = dm(y)
    y = y - O * (y * O).sum() / (O * O).sum()
    v = (ZR ** 2).sum()
    b = (ZR * y).sum() / v
    se = np.sqrt(((ZR * (y - b * ZR)).sum(1) ** 2).sum() * N / (N - 1)) / v
    # studentised: the same clustered t statistic for every reassignment (y held at the null)
    c, w = (PM * y).sum(2), (PM ** 2).sum(2)
    bp = c.sum(1) / w.sum(1)
    tp = bp * w.sum(1) / np.sqrt(((c - bp[:, None] * w) ** 2).sum(1) * N / (N - 1))
    return b, se, (1 + (np.abs(tp) >= abs(b / se)).sum()) / 200


def noise(sd, tilt=0.0):
    """Fat-tailed cell shocks, an unobserved factor, and (tilt) country shocks that hit exactly the fields with fast AI growth."""
    e = rng.standard_t(5, size=(N, K)) * np.sqrt(3 / 5)
    f = np.outer(rng.normal(size=N), rng.normal(size=K))
    return sd * (0.9 * e + np.sqrt(1 - 0.81) * f) + tilt * np.outer(rng.normal(size=N), a)


def run(b, sd, reps=400, conf=0.0, tilt=0.0):
    r = [], [], []
    for _ in range(reps):
        y = b * np.outer(s, a) + conf * np.outer(o, a) + noise(sd, tilt)
        e, se, p = est(y)
        r[0].append(e), r[1].append(abs(e - b) <= 2.0 * se)
        r[2].append(p <= 0.05)
    return np.mean(r[0]), np.std(r[0]), np.mean(r[1]), np.mean(r[2])


print("\nPrimary design: mean estimate, sd, 95% coverage, share with permutation p < 0.05")
for sd in (0.2, 0.35):
    for b in (0.0, 0.02, 0.04, 0.06):
        print(f"noise {sd:.2f} true {b:.2f}: %.3f %.3f %.2f %.2f" % run(b, sd))
for tilt in (0.05, 0.10):
    for b in (0.0, 0.04, 0.06):
        print(f"noise 0.35, country shocks along a {tilt:.2f}, true {b:.2f}: %.3f %.3f %.2f %.2f" % run(b, 0.35, tilt=tilt))
print("strong other-CS trend (0.05), true 0.04: %.3f %.3f %.2f %.2f" % run(0.04, 0.2, conf=0.05))

print("\nNaive design, true effect 0: change in ln(all papers) on the cell's own change in AI share")
for lab, k in (("AI papers are extra papers the cell would not have had recorded", 1), ("non-AI papers fluctuate, AI papers do not", 0)):
    q = []
    for _ in range(400):
        base = np.exp(rng.normal(6, 1, (N, K)))
        aip = base * 0.03 * np.exp(rng.normal(0, 0.5, (N, K)))
        rest = base * np.exp(0.0 if k else rng.normal(0, 0.2, (N, K)))
        share, tot = 100 * aip / (aip + rest), aip + rest
        x = dm(share)
        q.append((x * dm(np.log(tot / base))).sum() / (x ** 2).sum())
    print(f"  {lab}: {np.mean(q):+.4f} per point of AI share (sd {np.std(q):.4f})")

print("\nBurden-of-knowledge interaction z x h_f (h random, unit variance), noise 0.2: sd of the interaction estimate")
q = []
for _ in range(200):
    h = z1(rng.normal(size=K))
    X = np.stack([Z, O, dm(np.outer(s, h)), dm(np.outer(s, a * h))], -1).reshape(-1, 4)
    q.append(np.linalg.lstsq(X, dm(0.04 * np.outer(s, a) + noise(0.2)).ravel(), rcond=None)[0][-1])
print(f"  {np.std(q):.3f}; smallest effect found 80% of the time: {2.8 * np.std(q):.3f}")
