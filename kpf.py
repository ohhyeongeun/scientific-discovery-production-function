"""Data access and estimators for ln Y[i,t+L] = a_i + b_t + alpha ln H + beta ln C - delta ln(1+K)."""
import numpy as np
import pandas as pd

Y0, Y1 = 1990, 2024
YEARS = np.arange(Y0, Y1 + 1)
_p = pd.read_csv("data/kpf_panel.csv", keep_default_na=False, na_values=[""])
ISO = np.array(sorted(_p.iso.unique()))
M = {v: _p.pivot(index="iso", columns="year", values=v).reindex(index=ISO, columns=YEARS).to_numpy(float)
     for v in _p.columns if v not in ("iso", "year")}
WORLD = pd.read_csv("data/world.csv").set_index("year")
OUT = {"top10": "oa_top10", "all": "oa_all", "top1": "oa_top1", "articles": "articles", "patents": "patents"}
LABEL = {"top10": "Top-10% papers", "all": "All papers", "top1": "Top-1% papers", "articles": "S&E articles",
         "patents": "Resident patents"}
T0, T1, TY = 2004, 2021, 2023  # first and last input year, last outcome year


def col(y):
    return y - Y0


def output(name):
    """Annual output with short gaps closed, for accumulation. OpenAlex lists the 200 largest countries, so absent means almost none."""
    a = M[OUT[name]]
    if name in ("top10", "all", "top1"):
        return np.nan_to_num(a)
    f = np.log(np.where(a > 0, a, np.nan))
    for r in f:
        ok = np.flatnonzero(np.isfinite(r))
        for j, k in zip(ok[:-1], ok[1:]):
            if 1 < k - j <= 4:  # at most 3 missing years
                r[j:k + 1] = np.linspace(r[j], r[k], k - j + 1)
    return np.exp(f)


def stock(y, dep=0.0, init=False):
    """K[t] = (1-dep) K[t-1] + Y[t]: output up to and including t. NaN from the first missing year on, or if data start after 1996."""
    k = np.full_like(y, np.nan)
    for i, r in enumerate(y):
        ok = np.flatnonzero(np.isfinite(r))
        if not len(ok) or YEARS[ok[0]] > 1996:
            continue
        s = 0.0
        if init:  # perpetual-inventory start: output had grown forever at the rate of its first 10 years
            f = r[ok[0]:ok[0] + 11]
            s = r[ok[0]] / (max(np.log(max(f[-1], 1) / max(f[0], 1)) / 10, 0.03) + dep)
        for j in range(ok[0], len(r)):
            if not np.isfinite(r[j]):
                break
            s = (1 - dep) * s + r[j]
            k[i, j] = s
    return k


def compute(floor=0.5):
    e = WORLD.top500_entry_tf.to_numpy()
    return np.maximum(np.where(np.isfinite(e), np.nan_to_num(M["top500_tf"]), np.nan), floor * e)


def ahead(a, n):
    """a at t+n (n may be negative); NaN outside the data."""
    o = np.full_like(a, np.nan)
    if n >= 0:
        o[:, :a.shape[1] - n] = a[:, n:]
    else:
        o[:, -n:] = a[:, :n]
    return o


def data(out="top10", lag=2, dep=0.0, h="H", floor=0.5, kform="log1p", init=False, listed=0, drop=(), extra=None, minyears=12):
    """y (N,T), X (N,T,3+), mask (N,T), country rows. Inputs dated T0..T1, outcomes no later than TY."""
    raw = output(out)
    y = np.log(np.where(raw >= 10, raw, np.nan))
    y[:, YEARS > TY] = np.nan
    k = stock(raw, dep, init)
    base = k[:, [col(T0)]]
    if kform == "world":
        kk = np.broadcast_to(np.log(WORLD[OUT[out][3:]].cumsum().to_numpy()), k.shape)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            kk = {"log1p": np.log1p(k), "rel": np.log1p(k / base), "exp": k / base}[kform]
    xs = [np.log(M[h]), np.log(compute(floor)), -kk] + ([] if extra is None else [extra])
    s = slice(col(T0), col(T1) + 1)
    X, yl = np.stack([x[:, s] for x in xs], -1), ahead(y, lag)[:, s]
    ok = np.isfinite(yl) & np.isfinite(X).all(-1) & np.isfinite(k[:, s])
    pop = np.nan_to_num(M["pop"]).max(1)
    keep = ((pop >= 1e6) | (ISO == "TWN")) & (ok.sum(1) >= minyears) & ~np.isin(ISO, drop)
    keep &= ~(np.nan_to_num(raw[:, col(T0):col(TY) + 1], nan=99) < 10).any(1)
    if listed:
        keep &= (np.nan_to_num(M["top500_tf"][:, s]) > 0).sum(1) >= listed
    i = np.flatnonzero(keep)
    return yl[i], X[i], ok[i], i


def cross(y, X, mask, cfe=True, yfe=True, ctrend=False):
    """Per-country cross products of [year dummies, X, y]; country means (and straight lines, if ctrend) removed when cfe."""
    N, T, _ = X.shape
    if yfe:
        D = np.broadcast_to(np.eye(T)[:, int(cfe):], (N, T, T - int(cfe)))
    else:
        D = np.ones((N, T, 0 if cfe else 1))
    m = mask[..., None]
    Z = np.concatenate([D, np.where(m, X, 0), np.where(m, y[..., None], 0)], -1) * m
    if cfe:
        Z = (Z - Z.sum(1, keepdims=True) / np.maximum(m.sum(1, keepdims=True), 1)) * m
    if ctrend:
        t = np.arange(T) * mask
        t = ((t - t.sum(1, keepdims=True) / np.maximum(mask.sum(1, keepdims=True), 1)) * mask)[..., None]
        Z = Z - t * (t * Z).sum(1, keepdims=True) / np.maximum((t * t).sum(1, keepdims=True), 1e-12)
    return np.matmul(Z.transpose(0, 2, 1), Z), Z


def coefs(S):
    A = S[..., :-1, :-1]
    return np.linalg.solve(A + 1e-8 * np.eye(A.shape[-1]), S[..., :-1, -1:])[..., 0]


def rss(S):
    return S[..., -1, -1] - (S[..., :-1, -1] * coefs(S)).sum(-1)


def weights(N, B, seed=1):
    return np.random.default_rng(seed).multinomial(N, np.full(N, 1 / N), size=B).astype(float)


def halves(mask):
    first = mask.cumsum(1) <= mask.sum(1, keepdims=True) / 2
    return mask & first, mask & ~first


def fit(y, X, mask, B=2000, seed=1, jack=False, **kw):
    """Estimate and bootstrap draws over whole countries; optionally the half-panel jackknife."""
    p = X.shape[-1]
    W = weights(len(y), B, seed)

    def est(m):
        S = cross(y, X, m, **kw)[0]
        return coefs(S.sum(0))[-p:], coefs(np.tensordot(W, S, 1))[..., -p:]
    b, d = est(mask)
    r = {"b": b, "draws": d, "n": int(mask.sum()), "countries": len(y)}
    if jack:
        h = [est(m) for m in halves(mask)]
        r["jack"], r["jack_draws"] = (2 * a - (h[0][j] + h[1][j]) / 2 for j, a in enumerate((b, d)))
    return r


def full_fit(y, X, mask):
    """Two-way fixed effects with country-clustered standard errors (CR1). Returns slopes, their errors, within residuals."""
    p, N = X.shape[-1], len(y)
    S, Z = cross(y, X, mask)
    A = S.sum(0)
    Ai = np.linalg.inv(A[:-1, :-1] + 1e-9 * np.eye(len(A) - 1))
    g = Ai @ A[:-1, -1]
    e = Z[..., -1] - Z[..., :-1] @ g
    u = np.einsum("ntp,nt->np", Z[..., :-1], e)
    V = Ai @ (u.T @ u) @ Ai * N / (N - 1)
    return g[-p:], np.sqrt(np.diag(V))[-p:], e


def ci(d):
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]
