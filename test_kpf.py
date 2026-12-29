import numpy as np

import kpf


def fake(N=60, T=18, theta=(0.5, 0.1, 0.3), noise=0.0, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(N, T, 3)).cumsum(1)
    y = X @ np.array(theta) + r.normal(size=(N, 1)) + r.normal(size=(1, T)) + noise * r.normal(size=(N, T))
    m = r.random((N, T)) > 0.1
    return np.where(m, y, np.nan), X, m


def test_recovers_known_parameters():
    y, X, m = fake()
    assert np.allclose(kpf.fit(y, X, m, B=1)["b"], [0.5, 0.1, 0.3], atol=1e-6)
    y, X, m = fake(noise=0.2)
    r = kpf.fit(y, X, m, B=300, jack=True)
    assert np.allclose(r["b"], [0.5, 0.1, 0.3], atol=0.03) and np.allclose(r["jack"], [0.5, 0.1, 0.3], atol=0.05)
    b, se, _ = kpf.full_fit(y, X, m)
    assert np.allclose(b, r["b"]) and np.all(np.abs(r["draws"].std(0) / se - 1) < 0.35)


def test_matches_dummy_regression():
    y, X, m = fake(noise=0.3, seed=3)
    i, t = np.nonzero(m)
    D = np.column_stack([np.eye(60)[i], np.eye(18)[t][:, 1:], X[m]])
    g, res = np.linalg.lstsq(D, y[m], rcond=None)[:2]
    assert np.allclose(g[-3:], kpf.fit(y, X, m, B=1)["b"])
    assert np.isclose(res[0], kpf.rss(kpf.cross(y, X, m)[0].sum(0)))


def test_stock_accumulates():
    y = np.full((1, len(kpf.YEARS)), 2.0)
    assert np.allclose(kpf.stock(y)[0, :3], [2, 4, 6])
    assert np.allclose(kpf.stock(y, 0.5)[0, :3], [2, 3, 3.5])
    y[0, 5] = np.nan
    assert np.isnan(kpf.stock(y)[0, 5:]).all()


def test_no_look_ahead(monkeypatch):
    """Changing any figure after year t must not move the inputs used at t."""
    X, idx = kpf.data()[1::2]
    t = 2012
    new = {k: v * np.where((kpf.YEARS > t) & (k != "pop"), 1.5, 1) for k, v in kpf.M.items()}
    monkeypatch.setattr(kpf, "M", new)
    X2, idx2 = kpf.data()[1::2]
    assert np.array_equal(idx, idx2)
    j = t - kpf.T0 + 1
    assert np.allclose(X[:, :j], X2[:, :j], equal_nan=True) and not np.allclose(X[:, j:], X2[:, j:], equal_nan=True)


def test_outcome_is_dated_after_the_stock():
    y, X, m, idx = kpf.data(lag=2)
    raw, j = kpf.M["oa_top10"][idx], kpf.col(2010)
    assert np.allclose(np.exp(y[:, 6]), raw[:, j + 2])
    assert np.allclose(np.expm1(-X[:, 6, 2]), np.nan_to_num(raw)[:, :j + 1].sum(1))


def test_growth_formula_solves_the_equation_and_never_saturates():
    import analysis
    for d in (0.0, 0.5, 3.0):
        k, a, n = 2.0, 0.05 * 2.0 ** (1 + d), 20000  # 1+K, input index, Euler steps over 100 years
        for _ in range(n):
            k += a * k ** -d * 100 / n
        assert abs(analysis.path(d, 0.0)[100] / k - 1) < 1e-3
        p = analysis.path(d, 0.0, 16 * 10 ** 6)  # 16 times the time multiplies the stock by 16^(1/(1+delta)): slower, but no ceiling
        assert abs(p[-1] / p[10 ** 6] / 16 ** (1 / (1 + d)) - 1) < 1e-3
    g = np.diff(np.log(analysis.path(1.0, 0.04, 2000)))
    assert abs(g[-1] - 0.04 / 2) < 1e-6  # stock growth tends to input growth / (1 + delta)


def test_simulation_recovers_the_truth_when_noise_is_benign():
    import analysis
    r = analysis.simulate(0.0, "persistent", reps=40)
    assert abs(r["alpha"]["bias"]) < 0.05 and abs(r["beta"]["bias"]) < 0.02 and abs(r["delta"]["bias"]) < 0.08
