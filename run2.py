"""PLAN-2, offline and in one process: uv run --locked python run2.py
Gates 1-4 always run. The main outcome is computed only once data/f2_top10_post.csv exists and results/f2_gates.json is committed."""
import json, os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pandas as pd

try:
    import orx_run as orx
except Exception:  # no helper: the run goes on and reports nothing
    sys.stderr.write("orx_run.py is missing, so this run reports no progress\n")
    class _Off:
        def __getattr__(self, name): return self
        def __call__(self, *args, **kwargs): return self
        def __enter__(self): return self
        def __exit__(self, *exc): return False
    sys.modules["orx_run"] = _Off()
    import orx_run as orx

from exposure import PRE_TREND, SESOI, Design, coverage, holm, power, pre_trend, verdict, z1

D = os.environ.get("F2_DATA", "data")
OUT = os.environ.get("F2_OUT", "results")
read = lambda n, **k: pd.read_csv(f"{D}/{n}.csv", keep_default_na=False, **k)
spec = read("f2_specialisation").set_index("iso").sort_index()
fields = read("f2_fields").set_index("field").name
ISO, F = list(spec.index), list(fields.index)
P = {"p0": range(2002, 2007), "p1": range(2007, 2012), "p2": range(2018, 2023), "precovid": range(2018, 2020)}
s = z1(np.log(spec.ai / spec["all"]).to_numpy())
o = z1(np.log((spec.cs - spec.ai) / spec["all"]).to_numpy())


def grid(d, col, years):
    """Country x field totals over the given years."""
    x = d[d.year.isin(list(years))].groupby(["iso", "field"])[col].sum().unstack()
    return x.reindex(index=ISO, columns=F).to_numpy(float)


cells, pre = read("f2_cells"), read("f2_top10_pre")
world = read("f2_world").set_index(["field", "period"])
W = {(c, p): world[c].unstack().loc[F, p].to_numpy(float) for c in ("all", "ai", "false") for p in ("p0", "p1", "p2")}
n = {(c, p): grid(cells, c, P[p]) for c in ("all", "ai") for p in ("p0", "p1", "p2")}
loo = {p: (W["ai", p] - n["ai", p]) / (W["all", p] - n["all", p]) for p in ("p1", "p2")}
rise = 100 * (loo["p2"] - loo["p1"])  # points; field share without the country's own papers
A = z1(rise)
T = {p: grid(pre, "top10", P[p]) for p in ("p0", "p1")}
ln = lambda x: np.log(np.maximum(x, 0.5))
MAIN, PLACEBO = T["p1"] >= 20, T["p0"] >= 20
flat = lambda v: z1(np.tile(v, (len(ISO), 1)))
FALSE = flat(100 * (W["false", "p2"] / W["all", "p2"] - W["false", "p1"] / W["all", "p1"]))


def gates(run):
    r = {"sample": {"countries": len(ISO), "iso": " ".join(ISO), "fields": len(F), "main_cells": int(MAIN.sum()), "placebo_cells": int(PLACEBO.sum()),
                    "corr_ai_other_cs": float(np.corrcoef(s, o)[0, 1]),
                    "field_ai_rise_points": {fields[f]: round(float(v), 3) for f, v in sorted(zip(F, rise.mean(0)), key=lambda x: -x[1])}}}
    with run.phase("coverage"):
        cov = Design(s, o, A, MAIN, B=999)
        r["interval_coverage"] = coverage(cov)
        jack = not r["interval_coverage"]["accepted"]
        if jack:
            r["interval_coverage_leave_one_out"] = coverage(Design(s, o, A, MAIN, B=999, jack=True))
    r["leave_one_out_errors"] = jack
    with run.phase("gates"):
        d = Design(s, o, A, MAIN, jack=jack)
        share = 100 * (n["ai", "p2"] / np.maximum(n["all", "p2"], 1) - n["ai", "p1"] / np.maximum(n["all", "p1"], 1))
        g1 = d.fit(share)
        r["gate1_first_stage"] = {**g1, "unit": "points of AI share per SD x SD", "pass": g1["clustered_F"] >= 10 and g1["theta"] > 0}
        try:
            a = json.load(open(f"{D}/f2_audit.json", encoding="utf8"))
            ok = [x["uses_ml"] for x in a if x["set"] == "ai"]
            no = [x["uses_ml"] for x in a if x["set"] == "other"]
            r["gate2_audit"] = {"precision": float(np.mean(ok)), "n_ai": len(ok), "missed_share_in_unlabelled": float(np.mean(no)), "n_other": len(no),
                                "pass": bool(np.mean(ok) >= 0.8)}
        except FileNotFoundError:
            r["gate2_audit"] = {"pass": None}
        dp = Design(s, o, A, PLACEBO, jack=jack)
        y = ln(T["p1"]) - ln(T["p0"])
        g3 = dp.fit(y)
        r["gate3_placebo"] = {**g3, "outcome": pre_trend(g3["ci"]), "pass": pre_trend(g3["ci"]) == "pass"}
        e = dp.residuals(y)
        small = Design(s, o, A, PLACEBO, B=999, jack=jack)
        pw = {"residual_sd": float(np.sqrt((e ** 2).mean())), "theta": SESOI, "as_observed": power(small, e), "scaled_to_11_years": power(small, e, np.sqrt(11 / 5))}
        r["power"] = {**pw, "at_least_80pct_both": min(pw["as_observed"], pw["scaled_to_11_years"]) >= 0.8}
        g4 = Design(s, o, FALSE, PLACEBO, jack=jack).fit(y)
        r["gate4_false_exposure_pre_period"] = {**g4, "pass": g4["ci"][0] <= 0 <= g4["ci"][1], "corr_with_ai_rise": float(np.corrcoef(FALSE[0], rise.mean(0))[0, 1])}
        for k in ("gate1_first_stage", "gate3_placebo", "gate4_false_exposure_pre_period"):
            run.row("results", test=k, estimate=r[k]["theta"], low=r[k]["ci"][0], high=r[k]["ci"][1])
    return r


def main_outcome(run, g):
    jack = g["leave_one_out_errors"]
    post, sec = read("f2_top10_post"), read("f2_secondary")
    kw = read("f2_world_keywords").set_index(["field", "period"]).kw.unstack().reindex(F).fillna(0)
    y2 = grid(post, "top10", P["p2"])
    y = ln(y2) - ln(T["p1"])
    r = {}
    with run.phase("main"):
        d = Design(s, o, A, MAIN, jack=jack)
        r["primary"] = m = d.fit(y)
        run.row("results", test="MAIN", estimate=m["theta"], low=m["ci"][0], high=m["ci"][1])
        e = d.residuals(y)
        r["residual_sd"] = float(np.sqrt((e ** 2).mean()))
        r["zero_cells_after"] = int((y2[MAIN] == 0).sum())
        r["false_exposure"] = Design(s, o, FALSE, MAIN, jack=jack).fit(y)
        both = Design(s, o, A, MAIN, jack=jack)  # AI exposure holding the false exposure fixed
        zf = both.resid(s[both.c] * FALSE[both.keep][both.m]); zz = both.z - zf * (both.z @ zf) / (zf @ zf)
        r["ai_given_false_exposure_point_estimate"] = float(both.load(y)[0] @ zz / (zz @ zz))
        g1 = g["gate1_first_stage"]["theta"]
        r["implied_pct_per_point_of_ai_share"] = {"est": 100 * m["theta"] / g1, "note": "ratio of point estimates; descriptive"}
        t10ai = {p: grid(sec, "top10_ai", P[p]) for p in ("p1", "p2")}
        r["companion_non_ai_top10"] = d.fit(ln(y2 - t10ai["p2"]) - ln(T["p1"] - t10ai["p1"]))
        t1 = {p: grid(sec, "top1", P[p]) for p in ("p1", "p2")}
        S = {"all papers": (ln(n["all", "p2"]) - ln(n["all", "p1"]), MAIN), "top-10% share of papers": (y - ln(n["all", "p2"]) + ln(n["all", "p1"]), MAIN),
             "top-1% papers": (ln(t1["p2"]) - ln(t1["p1"]), MAIN & (t1["p1"] >= 5))}
        r["secondary"] = {k: Design(s, o, A, mk, jack=jack).fit(v) for k, (v, mk) in S.items()}
        for q, x in zip(holm([x["p"] for x in r["secondary"].values()]), r["secondary"].values()):
            x["p_holm"] = q
    with run.phase("sensitivity"):
        fit = lambda y_, A_=A, m_=MAIN: Design(s, o, A_, m_, B=1999, jack=jack).fit(y_)
        drop = lambda *names: MAIN & ~np.isin([fields[f] for f in F], names)[None, :]
        big = np.array([c not in ("CN", "US") for c in ISO])[:, None]
        assert drop("Medicine").sum() < MAIN.sum()
        r["sensitivity"] = v = {
            "2018-2019 only": fit(ln(grid(post, "top10", P["precovid"]) * 2.5) - ln(T["p1"])),
            "without Medicine and Immunology": fit(y, m_=drop("Medicine", "Immunology and Microbiology")),
            "without Engineering and Mathematics": fit(y, m_=drop("Engineering", "Mathematics")),
            "without China and USA": fit(y, m_=MAIN & big),
            "keyword-based AI labels": fit(y, flat(100 * (kw.p2.to_numpy() / W["all", "p2"] - kw.p1.to_numpy() / W["all", "p1"]))),
            "base 2002-2006": fit(ln(y2) - ln(T["p0"]), m_=PLACEBO & MAIN)}
        if os.path.exists(f"{D}/f2_any_topic.csv"):  # papers counted in every field any of their topics belongs to; same cells and exposure
            t = read("f2_any_topic")
            v["any-topic fields"] = Design(s, o, A, MAIN, jack=jack).fit(ln(grid(t, "top10", P["p2"])) - ln(grid(t, "top10", P["p1"])))
        r["drop_one_field"] = {fields[f]: Design(s, o, A, MAIN & (np.array(F) != f)[None, :], B=2).fit_point(y) for f in F}
        every = pd.concat([pre, post])
        r["by_year"] = {str(t): Design(s, o, A, MAIN, B=2).fit_point(ln(grid(every, "top10", [t])) - ln(T["p1"] / 5)) for t in [*range(2002, 2012), *range(2018, 2023)]}
        for k, x in v.items():
            run.row("results", test=k, estimate=x["theta"], low=x["ci"][0], high=x["ci"][1])
    any_ci = v["any-topic fields"]["ci"] if "any-topic fields" in v else None
    r["any_topic_check"] = "done" if any_ci else "not done"
    says = verdict(g["gate1_first_stage"]["pass"], g["gate3_placebo"]["outcome"], m["ci"], r["false_exposure"]["ci"], any_ci)
    r["verdict"], r["lead_with_power"] = says, not g["power"]["at_least_80pct_both"]
    return r


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return x.item() if isinstance(x, np.bool_) else x if isinstance(x, (bool, int, str, type(None))) else float(f"{float(x):.5g}")


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    opened = os.path.exists(f"{D}/f2_top10_post.csv") and os.path.exists(f"{OUT}/f2_gates.json")
    orx.plan(["coverage", "gates"] + (["main", "sensitivity"] if opened else []))
    run = orx.progress()
    g = rounded(gates(run))
    json.dump(g, open(f"{OUT}/f2_gates.json", "w", encoding="utf8", newline="\n"), indent=1)
    print(json.dumps(g, indent=1))
    if opened:
        r = rounded(main_outcome(run, g))
        json.dump(r, open(f"{OUT}/f2_main.json", "w", encoding="utf8", newline="\n"), indent=1)
        print(json.dumps(r, indent=1))
        run.step(1, theta=r["primary"]["theta"], theta_low=r["primary"]["ci"][0], theta_high=r["primary"]["ci"][1])
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
