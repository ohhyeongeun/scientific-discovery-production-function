"""Estimator for PLAN-2: change[c,f] = country_c + field_f + theta s_c a_cf + gamma o_c a_cf + error, with a permutation interval."""
import numpy as np

SESOI = 0.04
z1 = lambda v: (v - np.nanmean(v)) / np.nanstd(v)


class Design:
    """s, o: early AI and other computer-science specialisation (N,). A: field exposure (N,K). mask: cells in the sample (N,K)."""

    def __init__(self, s, o, A, mask, B=9999, seed=1, jack=False):
        self.keep = np.flatnonzero(mask.sum(1) >= 2)
        s, o, A, m = s[self.keep], o[self.keep], A[self.keep], mask[self.keep]
        self.m, self.N, self.n = m, len(s), int(m.sum())
        self.c, self.f = np.nonzero(m)
        self.start = np.flatnonzero(np.r_[True, np.diff(self.c) > 0])
        a = self.a = A[m]
        fields = np.flatnonzero(m.any(0))
        D = np.concatenate([np.eye(self.N)[self.c], np.eye(m.shape[1])[self.f][:, fields[1:]], (o[self.c] * a)[:, None]], 1)
        self.Q = np.linalg.qr(D)[0]
        self.dof = self.n - D.shape[1] - 1
        self.jack = jack
        self.z = self.resid(s[self.c] * a)
        X = np.stack([np.ones(self.N), o], 1)
        own = s - X @ np.linalg.lstsq(X, s, rcond=None)[0]  # the part of AI strength that other computer science does not explain
        g = np.random.default_rng(seed)
        P = np.empty((B, self.n), np.float32)
        for i in range(0, B, 500):
            k = min(500, B - i)
            P[i:i + k] = self.resid(np.stack([own[g.permutation(self.N)][self.c] for _ in range(k)]) * a)
        self.P = P
        self.w, self.cz = self.by_country(P * P), self.by_country(P * self.z.astype(np.float32))
        self.w0 = self.by_country(self.z ** 2)

    def by_country(self, x):
        return np.add.reduceat(x, self.start, axis=-1, dtype=np.float64)

    def dot(self, r):
        """by_country(P * r), as one matrix product per country."""
        r, ends = r.astype(np.float32), np.r_[self.start[1:], self.n]
        return np.stack([self.P[:, a:b] @ r[a:b] for a, b in zip(self.start, ends)], 1).astype(np.float64)

    def resid(self, y):
        return y - (y @ self.Q) @ self.Q.T

    def t(self, c, w):
        W = w.sum(-1, keepdims=True)
        b = c.sum(-1, keepdims=True) / W
        e = c - b * w
        if self.jack:
            e = e / (1 - w / W)
        se = np.sqrt((e ** 2).sum(-1) * self.N / (self.N - 1)) / W[..., 0]
        return b[..., 0], se

    def quad(self, c, w, cz):
        """Estimate and squared error of c - theta * cz for every theta: b0 - theta b1, and s00 - 2 theta s01 + theta^2 s11."""
        W = w.sum(-1, keepdims=True)
        k = 1 / (1 - w / W) if self.jack else 1.0
        b0, b1 = c.sum(-1, keepdims=True) / W, cz.sum(-1, keepdims=True) / W
        e0, e1 = (c - b0 * w) * k, (cz - b1 * w) * k
        h = self.N / (self.N - 1) / W[..., 0] ** 2
        return b0[..., 0], b1[..., 0], h * (e0 * e0).sum(-1), h * (e0 * e1).sum(-1), h * (e1 * e1).sum(-1)

    def load(self, y):
        """y: cells of the sample in order, or the full (N,K) table."""
        y = y[self.keep][self.m] if y.ndim == 2 else y
        r = self.resid(np.asarray(y, float))
        c0 = self.by_country(r * self.z)
        return r, c0, self.quad(c0, self.w0, self.w0), self.quad(self.dot(r), self.w, self.cz)

    def p(self, got, theta=0.0):
        t2 = lambda q: (q[0] - theta * q[1]) ** 2 / (q[2] - 2 * theta * q[3] + theta ** 2 * q[4])
        return float((1 + (t2(got[3]) >= t2(got[2]) * (1 - 1e-10)).sum()) / (len(self.P) + 1))

    def interval(self, got):
        b, se = self.t(got[1], self.w0)
        ends = []
        for sign in (-1, 1):
            grid = b + sign * se * np.linspace(0, 8, 81)
            inside = [j for j, v in enumerate(grid) if self.p(got, v) > 0.05]
            j = max(inside)
            if j == 80:
                ends.append(float(sign * np.inf)); continue
            lo, hi = grid[j], grid[j + 1]
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self.p(got, mid) > 0.05 else (lo, mid)
            ends.append(float(lo))
        return ends

    def fit(self, y):
        got = self.load(y)
        b, se = self.t(got[1], self.w0)
        return {"theta": float(b), "ci": self.interval(got), "p": self.p(got), "clustered_se": float(se), "clustered_F": float((b / se) ** 2),
                "countries": self.N, "cells": self.n}

    def fit_point(self, y):
        b, se = self.t(self.load(y)[1], self.w0)
        return {"theta": float(b), "clustered_se": float(se)}

    def residuals(self, y):
        """Residuals of the fitted model, inflated for the coefficients used."""
        r, c0 = self.load(y)[:2]
        return (r - self.t(c0, self.w0)[0] * self.z) * np.sqrt(self.n / self.dof)


PRE_TREND = {"pass": "Pre-period gate passed",
             "trend": "Pre-existing trend: no claim about AI",
             "not ruled out": "Pre-trend not ruled out (the pre-period interval is too wide; this is not evidence of a trend): no claim about AI"}


def pre_trend(ci, limit=SESOI):
    """Gate 3 in three outcomes. Only "pass" allows a claim."""
    lo, hi = ci
    if not lo <= 0 <= hi:
        return "trend"
    return "pass" if lo >= -limit and hi <= limit else "not ruled out"


def verdict(gate1, gate3, main, false, any_topic=None):
    """Decision table with Amendments 1 and 2. main, false, any_topic: intervals; any_topic is None when that check was not done."""
    inside = lambda ci: ci[0] >= -SESOI and ci[1] <= SESOI
    if not gate1:
        return "Study stops: early AI strength does not explain adoption"
    if gate3 != "pass":
        return PRE_TREND[gate3]
    if main[0] > 0:
        what = "Early AI strength preceded more top-10%-cited papers in AI-using fields (association; AI papers may simply attract more citations)"
        return what if false[0] <= 0 <= false[1] else what + "; the false exposure also differs from 0, so read 'new methods in general', not AI"
    if not inside(main):
        return "Inconclusive"
    if any_topic is None:
        return "Primary interval within +/-0.04, but the any-topic check was not done, so 'no effect' is not claimed"
    if not inside(any_topic):
        return "Primary interval within +/-0.04, but the any-topic check disagrees, so 'no effect' is not claimed"
    return "No effect of the size of interest (both intervals within +/-0.04)"


def noise(d, g, sd, tilt):
    """Fat-tailed cell shocks, an unobserved factor, and country shocks proportional to the field exposure."""
    e = 0.9 * g.standard_t(5, d.n) * np.sqrt(3 / 5) + np.sqrt(0.19) * (g.normal(size=d.N)[d.c] * g.normal(size=d.m.shape[1])[d.f])
    return sd * e + tilt * g.normal(size=d.N)[d.c] * d.a


def coverage(d, reps=1000, seed=3):
    """Share of intervals that contain the truth. The interval is an inverted test, so this equals the share with p(truth) > 0.05;
    end points are also computed for 25 replicates as a check of the inversion."""
    out = []
    zraw = d.z
    for sd, tilt, need in ((0.20, 0, 0.93), (0.35, 0, 0.93), (0.35, 0.05, 0.93), (0.35, 0.10, 0.92)):
        g = np.random.default_rng(seed)
        hit, est, rej, agree, width = [], [], [], [], []
        for i in range(reps):
            got = d.load(SESOI * zraw + noise(d, g, sd, tilt))
            hit.append(d.p(got, SESOI) > 0.05)
            rej.append(d.p(got) <= 0.05)
            est.append(d.t(got[1], d.w0)[0])
            if i < 25:
                lo, hi = d.interval(got)
                agree.append((lo <= SESOI <= hi) == hit[-1])
                width.append(hi - lo)
        out.append({"cell_sd": sd, "country_shock": tilt, "coverage": float(np.mean(hit)), "needed": need, "mean_estimate": float(np.mean(est)),
                    "power_at_0.04": float(np.mean(rej)), "mean_width": float(np.mean(width)), "end_points_agree": float(np.mean(agree))})
    return {"scenarios": out, "accepted": all(x["coverage"] >= x["needed"] for x in out)}


def power(d, e, scale=1.0, theta=SESOI, reps=1000, seed=4):
    """Power with real residuals: random signs by country keep every dependence inside a country."""
    g = np.random.default_rng(seed)
    return float(np.mean([d.p(d.load(theta * d.z + scale * e * g.choice([-1.0, 1.0], d.N)[d.c])) <= 0.05 for _ in range(reps)]))


def holm(p):
    order, out, top = np.argsort(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        top = max(top, min(1.0, (len(p) - r) * p[i]))
        out[i] = float(top)
    return out
