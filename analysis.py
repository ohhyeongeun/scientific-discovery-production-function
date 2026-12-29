"""The study's analyses. Each function returns plain numbers for results.json."""
import itertools

import numpy as np

import kpf
from kpf import ISO, M, OUT, YEARS, ahead, ci, coefs, col, cross, data, fit, rss, weights

B = 2000
P = ("alpha", "beta", "delta")
LAGS, DEPS = (1, 2, 3, 5), (0.0, 0.05, 0.10, 0.15, 0.20)


def ratio(b, d):
    return {"est": float(b), "ci": ci(d), "p_below_1": float((d < 1).mean())}


def show(b, d):
    return {"est": float(b), "ci": ci(d), "p_positive": float((d > 0).mean())}


def table(r, names=P):
    o = {n: show(r["b"][j], r["draws"][:, j]) for j, n in enumerate(names)}
    return {**o, "n": r["n"], "countries": r["countries"]}


# 1. Output per researcher ---------------------------------------------------------------------------
def trends():
    """Annual log trend of output per FTE researcher, 2000-2021, same countries at both ends."""
    res = {}
    yrs = np.arange(2000, 2022)
    s = slice(col(2000), col(2021) + 1)
    pop = np.nan_to_num(M["pop"]).max(1)
    for o in OUT:
        y, h = kpf.output(o)[:, s], M["H"][:, s]
        ok = np.isfinite(y) & np.isfinite(h) & (y >= 10)
        i = np.flatnonzero(ok.all(1) & ((pop >= 1e6) | (ISO == "TWN")))  # no gaps, so aggregate sums compare like with like
        y, h = y[i], h[i]
        x = yrs - yrs.mean()
        slope = lambda v: v @ x / (x @ x)
        W = weights(len(i), B)
        each = slope(np.log(y / h))
        r = {"countries": len(i), "equal_weight": show(each.mean(), W @ each / len(i)),
             "aggregate": show(slope(np.log(y.sum(0) / h.sum(0))), slope(np.log((W @ y) / (W @ h)))),
             "output_growth": float(slope(np.log(y.sum(0)))), "researcher_growth": float(slope(np.log(h.sum(0)))),
             "index": (y.sum(0) / h.sum(0) / (y[:, 0].sum() / h[:, 0].sum())).round(4).tolist(),
             "share_of_countries_falling": float((each < 0).mean()),
             "researchers_per_output": [float(h[:, j].sum() / y[:, j].sum()) for j in (0, -1)]}
        j = ~np.isin(ISO[i], ["CHN"])
        r["aggregate_without_china"] = float(slope(np.log(y[j].sum(0) / h[j].sum(0))))
        k = kpf.stock(kpf.output(o))[i][:, s].sum(0)
        r["corr_lnH_lnK_aggregate"] = float(np.corrcoef(np.log(h.sum(0)), np.log(k))[0, 1])
        if o != "patents":  # proportional growth of the stock per researcher, the definition of Bloom et al. (2020)
            for n, init in (("stock_from_zero", False), ("inventory_start", True)):
                ks = kpf.stock(kpf.output(o), init=init)[i][:, col(1999):col(2021)]  # stock before the year's output
                r["proportional_productivity_" + n] = show(slope(np.log(y.sum(0) / ks.sum(0) / h.sum(0))),
                                                           slope(np.log((W @ y) / (W @ ks) / (W @ h))))
        res[o] = r
    w = kpf.WORLD
    res["world_top10_share"] = [float((w.top10 / w["all"]).loc[y]) for y in (2000, 2021)]
    return res


# 2. Panel -------------------------------------------------------------------------------------------
def primary():
    y, X, m, i = data()
    r = fit(y, X, m, B, jack=True)
    o = table(r)
    o["jackknife"] = {n: show(r["jack"][j], r["jack_draws"][:, j]) for j, n in enumerate(P)}
    o["draw_correlation"] = {"alpha_delta": float(np.corrcoef(r["draws"][:, 0], r["draws"][:, 2])[0, 1]),
                             "beta_delta": float(np.corrcoef(r["draws"][:, 1], r["draws"][:, 2])[0, 1])}
    a, b = r["draws"][:, 0], r["draws"][:, 1]
    o["one_pct_researchers_equals_pct_compute"] = {"est": float(r["b"][0] / r["b"][1]), "ci_of_beta_over_alpha": ci(b / a),
                                                   "share_draws_alpha_le_0": float((a <= 0).mean()), "share_draws_beta_le_0": float((b <= 0).mean())}
    # how much of ln K is left once the other regressors are removed
    Z = np.where(m[..., None], X, 0)
    k, HC = Z[..., 2], Z[..., :2]
    left = rss(cross(k, HC, m)[0].sum(0))
    within = cross(k, HC[..., :0], m, yfe=False)[0].sum(0)[-1, -1]
    twoway = rss(cross(k, HC[..., :0], m)[0].sum(0))
    o["lnK_variance_left"] = {"after_country_effects": 1.0, "after_year_effects_too": float(twoway / within), "after_H_and_C_too": float(left / within)}
    kc = Z[..., 1]
    o["lnC_variance_left_after_effects"] = float(rss(cross(kc, HC[..., :0], m)[0].sum(0)) / cross(kc, HC[..., :0], m, yfe=False)[0].sum(0)[-1, -1])
    e = kpf.full_fit(y, X, m)[2]
    o["residual"] = {"sd": float(e[m].std()), "rho_raw": noise(e, m)[0], "rho": noise(e, m)[1]}
    o["without"] = {"K": table(fit(y, X[..., :2], m, B), P[:2]), "C": table(fit(y, X[..., [0, 2]], m, B), ("alpha", "delta"))}
    o["sample"] = " ".join(ISO[i])
    return o


def grid():
    rows = []
    for o, L, d in itertools.product(OUT, LAGS, DEPS):
        r = table(fit(*data(out=o, lag=L, dep=d)[:3], B))
        rows.append({"out": o, "lag": L, "dep": d, "n": r["n"], "countries": r["countries"],
                     **{f"{p}{s}": v for p in P for s, v in (("", r[p]["est"]), ("_lo", r[p]["ci"][0]), ("_hi", r[p]["ci"][1]))}})
    s = {"specs": len(rows)}
    for p in P:
        v, lo, hi = (np.array([r[p + q] for r in rows]) for q in ("", "_lo", "_hi"))
        s[p] = {"min": v.min(), "median": np.median(v), "max": v.max(), "share_positive": (v > 0).mean(),
                "share_ci_above_0": (lo > 0).mean(), "share_ci_below_0": (hi < 0).mean()}
    return {"rows": rows, "summary": {k: {a: float(b) for a, b in v.items()} if isinstance(v, dict) else v for k, v in s.items()}}


def differences(gap):
    """One-year differences (year effects) or one long difference per country (gap=None)."""
    y, X, m, _ = data()
    if gap is None:  # first and last usable year: fixed effects on two dates are a long difference
        c = m.cumsum(1)
        m = m & ((c == 1) | (c == m.sum(1, keepdims=True)))
        return fit(y, X, m, B)
    return fit(y[:, gap:] - y[:, :-gap], X[:, gap:] - X[:, :-gap], m[:, gap:] & m[:, :-gap], B, cfe=False)


def variants():
    v = {}
    for n, kw in {"floor 0.1x": dict(floor=0.1), "floor 1x": dict(floor=1.0), "listed 10+ years only": dict(listed=10),
                  "R&D spending as H": dict(h="gerd"), "K relative to 2004": dict(kform="rel"), "without China and USA": dict(drop=("CHN", "USA")),
                  "K with 1990 starting stock": dict(init=True)}.items():
        v[n] = table(fit(*data(**kw)[:3], B))
    v["first differences"] = table(differences(1))
    v["long differences"] = table(differences(None))
    v["with country trends"] = table(fit(*data()[:3], B, ctrend=True))
    for o in OUT:
        ly = kpf.output(o)
        r = table(fit(*data(out=o, extra=np.log(np.where(ly > 0, ly, np.nan)))[:3], B), P + ("ln_Y_now",))
        v["with current output" + ("" if o == "top10" else f", {o}")] = r
    y, X, m, _ = data(kform="world")
    v["world K, no year effects"] = table(fit(y, X, m, B, yfe=False))
    trend = np.broadcast_to(YEARS - 2012.0, M["H"].shape)
    y, X, m, _ = data(kform="world", extra=trend)
    v["world K, linear trend"] = table(fit(y, X, m, B, yfe=False), P + ("trend",))
    y, X, m, _ = data()
    h, c = (X[..., j] - np.nanmean(X[..., j]) for j in (0, 1))
    v["with lnH x lnC"] = table(fit(y, np.concatenate([X, (h * c)[..., None]], -1), m, B), P + ("interaction",))
    return v


# 3. Placebos ----------------------------------------------------------------------------------------
def placebos():
    lc = np.log(kpf.compute())
    out = {}
    y, X, m, i = data(extra=ahead(lc, 3))
    out["with_compute_3y_ahead"] = table(fit(y, X, m, B), P + ("lead",))
    y, X, m, i = data(extra=ahead(lc, 5))
    out["compute_3y_after_outcome"] = table(fit(y, X[..., [0, 3, 2]], m, B), P)
    y, X, m, i = data()
    b = coefs(cross(y, X, m)[0].sum(0))[-2]
    g = np.random.default_rng(2)
    n, perm = 2000, []
    for _ in range(n):
        Q = X.copy()
        Q[..., 1] = X[g.permutation(len(X)), :, 1]
        perm.append(coefs(cross(y, Q, m)[0].sum(0))[-2])
    out["permutation"] = {"beta": float(b), "p_two_sided": float((1 + (np.abs(perm) >= abs(b)).sum()) / (n + 1)), "null_range95": ci(perm)}
    # physical sciences minus social and health sciences, same country and year
    ln = {d: np.log(np.where(M[f"dom{d}"] >= 10, M[f"dom{d}"], np.nan)) for d in (1, 2, 3, 4)}
    for name, d in (("physical", 3), ("life", 1)):
        gap = ln[d] - (ln[2] + ln[4]) / 2
        gap[:, YEARS > kpf.TY] = np.nan
        for lead in (0, 1):
            s = slice(col(kpf.T0), col(kpf.T1) + 1)
            x = np.stack([np.log(M["H"]), lc] + ([ahead(lc, 3)] if lead else []), -1)[i][:, s]
            yy = ahead(gap, 2)[i][:, s]
            ok = np.isfinite(yy) & np.isfinite(x).all(-1)
            k = ok.sum(1) >= 12
            out[f"{name}_minus_social_health" + "_with_lead" * lead] = table(fit(yy[k], x[k], ok[k], B), ("alpha", "beta", "lead")[:2 + lead])
    return out


# 4. Identification ----------------------------------------------------------------------------------
def noise(e, m):
    """AR(1) persistence (corrected for the few years per country, capped at 0.98) and shock size of within-country residuals."""
    pair = m[:, 1:] & m[:, :-1]
    a, b = e[:, 1:][pair], e[:, :-1][pair]
    raw = float(a @ b / (b @ b))
    return raw, float(min(raw + (1 + raw) / (m.sum() / len(m)), 0.98)), float((a - raw * b).std())


def simulate(delta, kind, reps=1000, alpha=0.5, beta=0.05, seed=0):
    """Generate outputs from the model on the real H and C paths and re-estimate it. K is rebuilt from simulated output.
    Country effects, year effects and noise are those the real data would have if (alpha, beta, delta) were true."""
    y, X, m, i = data()
    N, T = y.shape
    L, raw = 2, kpf.output("top10")[i]
    truth = np.array([alpha, beta, delta])
    q = np.where(m, y - np.nan_to_num(X) @ truth, 0)
    D = np.concatenate([np.repeat(np.eye(N)[:, None], T, 1), np.broadcast_to(np.eye(T)[:, 1:], (N, T, T - 1))], -1)
    fe = D @ np.linalg.lstsq(D[m], q[m], rcond=None)[0]
    left = np.where(m, q - fe, 0)
    rho, shock = noise(left, m)[1:]
    real_sd = float(np.sqrt((left[m] ** 2).mean()))
    slope_sd = 0.0
    if kind == "independent":
        rho, shock = 0.0, real_sd
    line = np.arange(T) - (T - 1) / 2
    if kind == "country trends":  # unobserved growth differences between countries, as large as in the real residuals
        lx = np.where(m, line, 0)
        lx = np.where(m, lx - lx.sum(1, keepdims=True) / m.sum(1, keepdims=True), 0)
        slope = (lx * left).sum(1) / (lx ** 2).sum(1)
        slope_sd = float(slope.std())
        rho, shock = noise(left - slope[:, None] * lx, m)[1:]
    h = X[..., 0].copy()
    for r in h:  # inputs missing at the edges: hold constant, only to keep K running; those cells are not used in estimation
        ok = np.isfinite(r)
        r[:] = np.interp(np.arange(T), np.flatnonzero(ok), r[ok])
    g = np.random.default_rng(seed)
    k0 = raw[:, :col(kpf.T0)].sum(1)
    first = raw[:, col(kpf.T0):col(kpf.T0) + L]
    est, se, jack, sds, ceil, detr = [], [], [], [], [], []
    for _ in range(reps):
        e = g.normal(size=(N, T)) * shock
        e[:, 0] /= np.sqrt(1 - rho ** 2)
        for t in range(1, T):
            e[:, t] += rho * e[:, t - 1]
        e += g.normal(size=(N, 1)) * slope_sd * line
        Ys, k = np.empty((N, T + L)), k0.copy()
        Ys[:, :L] = first
        XX, yy = X.copy(), np.empty((N, T))
        for t in range(T):
            k = k + Ys[:, t]
            XX[:, t, 2] = -np.log1p(k)
            yy[:, t] = fe[:, t] + alpha * h[:, t] + beta * X[:, t, 1] + delta * XX[:, t, 2] + e[:, t]
            Ys[:, t + L] = np.exp(yy[:, t])
        if kind == "error in H":
            XX[..., 0] = XX[..., 0] + 0.1 * g.normal(size=(N, T))
        b, s, _ = kpf.full_fit(yy, XX, m)
        z = np.where(m, e, 0)
        sds.append(np.sqrt(rss(cross(z, X[..., :0], m)[0].sum(0)) / m.sum()))
        if delta == 0:  # does a ceiling 5% above the final stock "fit better" although there is none?
            kk = np.expm1(-XX[..., 2])
            no, yes = (rss(cross(yy - f, XX[..., :2], m)[0].sum(0)) for f in (0, np.log1p(-kk / (1.05 * kk[:, [-1]]))))
            ceil.append(yes < no)
        detr.append(coefs(cross(yy, XX, m, ctrend=True)[0].sum(0))[-3:])
        half = [coefs(cross(yy, XX, z)[0].sum(0))[-3:] for z in kpf.halves(m)]
        est.append(b), se.append(s), jack.append(2 * b - (half[0] + half[1]) / 2)
    est, se, jack, detr = map(np.array, (est, se, jack, detr))
    return {"true_delta": delta, "kind": kind, "rho": rho, "slope_sd": slope_sd, "real_sd": real_sd, "simulated_sd": float(np.mean(sds)),
            **({"ceiling_wins_although_absent": float(np.mean(ceil))} if ceil else {}),
            **{p: {"true": float(truth[j]), "mean": float(est[:, j].mean()), "bias": float(est[:, j].mean() - truth[j]),
                   "sd": float(est[:, j].std()), "range95": ci(est[:, j]), "jackknife_bias": float(jack[:, j].mean() - truth[j]),
                   "country_trend_estimator_bias": float(detr[:, j].mean() - truth[j]),
                   "coverage": float((np.abs(est[:, j] - truth[j]) <= 1.96 * se[:, j]).mean())} for j, p in enumerate(P)}}


def profile():
    """Fit and other coefficients when delta is fixed; and alternative shapes for rising difficulty."""
    y, X, m, i = data()
    y0 = np.where(m, y, 0)
    W = weights(len(y), B)
    grid = np.round(np.arange(-1.5, 1.51, 0.05), 2)
    tot = rss(cross(y0, X[..., :0], m)[0].sum(0))
    rows, best = [], None
    for d in grid:
        S = cross(np.where(m, y - d * np.nan_to_num(X[..., 2]), 0), X[..., :2], m)[0]
        a = coefs(S.sum(0))[-2:]
        rows.append({"delta": float(d), "r2": float(1 - rss(S.sum(0)) / tot), "alpha": float(a[0]), "beta": float(a[1])})
    raw = kpf.output("top10")[i]
    k = kpf.stock(raw)[:, col(kpf.T0):col(kpf.T1) + 1]
    shapes = {"power, free delta": X, "exponential, free rate": data(kform="exp")[1], "no K term": X[..., :2]}
    S = {n: cross(y, x, m)[0] for n, x in shapes.items()}
    base = S["power, free delta"]
    res = {n: float(1 - rss(s.sum(0)) / tot) for n, s in S.items()}
    ceil = []
    for mult in (1.02, 1.05, 1.1, 1.25, 1.5, 2, 3, 5, 10, 100):  # ln(1 - K/Kmax) with coefficient 1, Kmax = mult x K in 2021
        s = cross(np.where(m, y - np.log1p(-k / (mult * k[:, [-1]])), 0), X[..., :2], m)[0]
        diff = rss(np.tensordot(W, s, 1)) - rss(np.tensordot(W, S["no K term"], 1))
        ceil.append({"kmax_over_K2021": mult, "r2": float(1 - rss(s.sum(0)) / tot), "rss_minus_no_K": show(rss(s.sum(0)) - rss(S["no K term"].sum(0)), diff)})
    e = rss(np.tensordot(W, S["exponential, free rate"], 1)) - rss(np.tensordot(W, base, 1))
    b = coefs(S["exponential, free rate"].sum(0))[-1]
    return {"rows": rows, "shape_r2": res, "exponential_rate": float(b), "exponential_minus_power_rss": show(rss(S["exponential, free rate"].sum(0)) - rss(base.sum(0)), e),
            "ceiling": ceil}


# 5. Forecasts ---------------------------------------------------------------------------------------
def forecast(h=5, origins=range(2010, 2019), out="top10"):
    """Predict ln Y[T+h] at origin T. Regressions are pooled over pairs (t, t+h) that end by T."""
    i = data(out=out)[3]
    ly = np.log(np.where(kpf.output(out)[i] > 0, kpf.output(out)[i], np.nan))
    pop = np.log(np.where((ISO == "TWN")[:, None], 23e6, M["pop"]))[i]  # the World Bank has no Taiwan; its population is nearly constant
    k, c, lh = np.log1p(kpf.stock(kpf.output(out)))[i], np.log(kpf.compute())[i], np.log(M["H"])[i]

    def feats(t):
        j = col(t)
        one = np.ones(len(i))
        return {"1": one, "y": ly[:, j], "g": ly[:, j] - ly[:, j - 5], "H": lh[:, j], "C": c[:, j], "K": k[:, j], "P": pop[:, j]}
    models = {"pooled growth": "1", "autoregressive": "1yg", "H only": "1yH", "H, C and K": "1yHCK",
              "autoregressive + H": "1ygH", "autoregressive + C": "1ygC",
              "autoregressive + H, C": "1ygHC", "autoregressive + population": "1ygP", "autoregressive + K": "1ygK", "full": "1ygHCK"}
    err = {n: [] for n in ("no change", "country drift", *models)}
    used = []
    for T in origins:
        tr = range(max(2004, T - h - 12), T - h + 1)
        f, now = [feats(t) for t in tr], feats(T)
        dy = np.concatenate([ly[:, col(t + h)] - ly[:, col(t)] for t in tr])
        full = lambda F: np.isfinite(np.stack(list(F.values()))).all(0)
        ok = np.concatenate([full(x) for x in f]) & np.isfinite(dy)
        act = ly[:, col(T + h)] - ly[:, col(T)]
        use = full(now) & np.isfinite(act)
        used.append(np.where(use)[0])
        err["no change"].append(act[use])
        err["country drift"].append((act - now["g"] * h / 5)[use])
        for n, s in models.items():
            A = np.concatenate([np.stack([x[v] for v in s], 1) for x in f])[ok]
            g = np.linalg.lstsq(A, dy[ok], rcond=None)[0]
            err[n].append((act - np.stack([now[v] for v in s], 1) @ g)[use])
    who = np.concatenate(used)
    E = {n: np.bincount(who, np.concatenate(e) ** 2, len(i)) for n, e in err.items()}
    n = np.bincount(who, minlength=len(i))
    W = weights(len(i), B)
    r = {a: {"rmse": float(np.sqrt(e.sum() / n.sum())),
             "ratio_to_autoregressive": ratio(np.sqrt(e.sum() / E["autoregressive"].sum()), np.sqrt((W @ e) / (W @ E["autoregressive"])))} for a, e in E.items()}
    r["full"]["ratio_to_H_only"] = ratio(np.sqrt(E["full"].sum() / E["H only"].sum()), np.sqrt((W @ E["full"]) / (W @ E["H only"])))
    return {"models": r, "forecasts": int(n.sum()), "countries": int((n > 0).sum()), "origins": [min(origins), max(origins)], "horizon": h}


# 6. What the form implies ---------------------------------------------------------------------------
def path(delta, growth, years=100, k0=1.0, rate0=0.05, step=0.01):
    """1+K with inputs index growing at `growth`, starting at a rate of rate0; exact solution of the separable equation."""
    t = np.arange(0, years + 1.0)
    A = rate0 * (1 + k0) ** (1 + delta) * (t if growth == 0 else np.expm1(growth * t) / growth)
    return ((1 + k0) ** (1 + delta) + (1 + delta) * A) ** (1 / (1 + delta))


def implications(theta):
    a, b, d = theta
    o = {"input_index_growth_for_1pct_K_growth": 1 + d,
         "researcher_growth_for_1pct_K_growth_fixed_compute": (1 + d) / a if a > 0 else None,
         "example": {}}
    for dd in (0.0, 0.5, 1.0, 3.0):
        p = path(dd, 0.0, 1000)
        o["example"][str(dd)] = {"K_multiple_after_100y": p[100] / p[0], "after_1000y": p[1000] / p[0],
                                 "growth_rate_year_0": 0.05, "growth_rate_year_100": float(np.log(p[101] / p[100])),
                                 "input_index_growth_needed_for_5pct": (1 + dd) * 0.05}
    return o
