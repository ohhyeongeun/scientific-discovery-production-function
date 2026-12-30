import numpy as np

from exposure import PRE_TREND, Design, holm, pre_trend, verdict


def make(seed=0, N=40, K=20):
    g = np.random.default_rng(seed)
    o = g.normal(size=N)
    s = 0.8 * o + 0.6 * g.normal(size=N)
    A = np.tile(g.normal(size=K), (N, 1)) + 0.01 * g.normal(size=(N, K))
    m = g.random((N, K)) > 0.15
    return g, s, o, A, m


def table(s, o, A, theta, g, sd):
    return theta * s[:, None] * A + 0.3 * o[:, None] * A + g.normal(size=(len(s), 1)) + g.normal(size=(1, A.shape[1])) + sd * g.normal(size=A.shape)


def test_recovers_effect_despite_other_cs_country_and_field_effects():
    g, s, o, A, m = make()
    d = Design(s, o, A, m, B=199)
    assert abs(d.fit(table(s, o, A, 0.1, g, 1e-6))["theta"] - 0.1) < 1e-5
    r = d.fit(table(s, o, A, 0.1, g, 0.2))
    assert r["ci"][0] < 0.1 < r["ci"][1] and abs(r["theta"] - 0.1) < 0.05


def test_matches_dummy_regression():
    g, s, o, A, m = make(1)
    y = table(s, o, A, 0.1, g, 0.3)
    c, f = np.nonzero(m)
    X = np.column_stack([np.eye(40)[c], np.eye(20)[f][:, 1:], (o[:, None] * A)[m], (s[:, None] * A)[m]])
    assert np.isclose(np.linalg.lstsq(X, y[m], rcond=None)[0][-1], Design(s, o, A, m, B=99).fit(y)["theta"])


def test_interval_inverts_the_test_and_null_is_rarely_rejected():
    g, s, o, A, m = make(2)
    d = Design(s, o, A, m, B=199)
    got = d.load(table(s, o, A, 0.0, g, 0.3))
    lo, hi = d.interval(got)
    assert d.p(got, lo + 1e-4) > 0.05 >= d.p(got, lo - 5e-3) and d.p(got, hi - 1e-4) > 0.05 >= d.p(got, hi + 5e-3)
    p = [d.p(d.load(table(s, o, A, 0.0, g, 0.3))) for _ in range(300)]
    assert np.mean(np.array(p) <= 0.05) < 0.10


def test_holm():
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_pre_period_gate_has_three_outcomes():
    assert pre_trend((-0.03, 0.02)) == "pass"
    assert pre_trend((0.01, 0.03)) == pre_trend((-0.09, -0.01)) == "trend"  # a small but clear trend is still a trend
    assert pre_trend((-0.06, 0.02)) == pre_trend((-0.01, 0.05)) == "not ruled out"
    assert all("no claim about AI" in PRE_TREND[k] for k in ("trend", "not ruled out"))
    assert "not evidence of a trend" in PRE_TREND["not ruled out"]


def test_verdicts():
    ok, wide, zero = (-0.02, 0.03), (-0.02, 0.06), (-0.01, 0.01)
    assert verdict(False, "pass", (0.01, 0.05), zero).startswith("Study stops")
    assert verdict(True, "not ruled out", (0.01, 0.05), zero) == PRE_TREND["not ruled out"]
    up = verdict(True, "pass", (0.01, 0.05), zero)
    assert "more top-10%-cited papers" in up and "output growth" not in up and "new methods" not in up
    assert "new methods in general" in verdict(True, "pass", (0.01, 0.05), (0.01, 0.02))
    assert verdict(True, "pass", wide, zero, ok) == "Inconclusive"
    assert verdict(True, "pass", ok, zero, ok).startswith("No effect")
    assert "not claimed" in verdict(True, "pass", ok, zero, wide) and "not claimed" in verdict(True, "pass", ok, zero)
