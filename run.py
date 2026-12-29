"""Reproduce every number and figure offline: uv run --locked python run.py"""
import csv, json, os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from concurrent.futures import ProcessPoolExecutor, as_completed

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

import analysis as A

EST = ["primary", "trends", "grid", "variants", "placebos", "profile"]
F_OUT = ("top10", "all", "articles", "patents")
PLANNED = ("independent", "persistent", "error in H")
MC = ([(d, k) for k in PLANNED for d in (-0.5, 0.0, 0.5)] + [(-1.0, "persistent")]
      + [(d, "country trends") for d in (-1.0, -0.5, 0.0, 0.5, 1.0)])


def call(name, args):
    return getattr(A, name)(*args)


def verdicts(r):
    """The decision rules of PLAN.md, applied mechanically."""
    p, pl, g = r["primary"], r["placebos"], r["grid"]["summary"]
    lead = pl["with_compute_3y_ahead"]
    c = {"interval_above_0": p["beta"]["ci"][0] > 0,
         "survives_lead": lead["beta"]["ci"][0] > 0 and lead["lead"]["ci"][0] <= 0 <= lead["lead"]["ci"][1],
         "permutation_p_below_0.05": pl["permutation"]["p_two_sided"] < 0.05 and p["beta"]["est"] > 0,
         "positive_in_80pct_of_grid": g["beta"]["share_positive"] >= 0.8}
    fail = [f"{q} | {s['kind']}, true delta {s['true_delta']}: bias {s[q]['bias']:+.3f}, coverage {s[q]['coverage']:.3f}"
            for s in r["monte_carlo"] if (s["true_delta"], s["kind"]) in MC[:9]
            for q in A.P if abs(s[q]["bias"]) > 0.1 or s[q]["coverage"] < 0.85]
    d = {"monte_carlo_passes": not fail, "delta_one_sign_on_grid": g["delta"]["share_positive"] in (0, 1),
         "jackknife_within_0.1": abs(p["jackknife"]["delta"]["est"] - p["delta"]["est"]) <= 0.1}
    return {"articles_per_researcher_falling": r["trends"]["articles"]["equal_weight"]["ci"][1] < 0,
            "compute_evidence": all(c.values()), "compute_checks": c,
            "parameters_separated": all(d.values()), "separation_checks": d, "monte_carlo_failures": fail,
            "full_model_forecasts_better": r["forecast"]["top10"]["models"]["full"]["ratio_to_autoregressive"]["ci"][1] < 1}


def rounded(x):
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    return x if isinstance(x, (bool, int, str, type(None))) else float(f"{float(x):.5g}")


def main():
    t0 = time.time()
    os.makedirs("results", exist_ok=True)
    n_est = len(EST) + len(F_OUT)
    orx.plan([{"phase": "estimate", "of": n_est, "unit": "analyses"},
              {"phase": "montecarlo", "of": len(MC), "unit": "scenarios"}, "figures"])
    r = {"forecast": {}}
    run = orx.progress()
    with ProcessPoolExecutor(4) as ex:
        jobs = {ex.submit(call, n, ()): n for n in EST}
        jobs |= {ex.submit(call, "forecast", (5, range(2010, 2019), o)): ("forecast", o) for o in F_OUT}
        sims = {ex.submit(call, "simulate", a): a for a in MC}
        with run.phase("estimate", total=n_est, unit="analyses") as ph:
            for i, f in enumerate(as_completed(jobs), 1):
                n = jobs[f]
                if isinstance(n, tuple):
                    r["forecast"][n[1]] = f.result()
                else:
                    r[n] = f.result()
                print(f"{time.time() - t0:5.0f}s estimated {n}", flush=True)
                ph.step(i)
            for q in A.P:
                e = r["primary"][q]
                ph.row("primary", parameter=q, estimate=e["est"], low=e["ci"][0], high=e["ci"][1])
            for o in A.OUT:
                e = r["trends"][o]["equal_weight"]
                ph.row("trend", output=o, pct_per_year=100 * e["est"], low=100 * e["ci"][0], high=100 * e["ci"][1])
            ph.step(n_est, **{q: r["primary"][q]["est"] for q in A.P},
                    rmse_ratio=r["forecast"]["top10"]["models"]["full"]["ratio_to_autoregressive"]["est"])
        got = {}
        with run.phase("montecarlo", total=len(MC), unit="scenarios") as ph:
            for i, f in enumerate(as_completed(sims), 1):
                s = got[sims[f]] = f.result()
                ph.row("simulation", noise=s["kind"], true_delta=s["true_delta"], mean_estimate=s["delta"]["mean"], coverage=s["delta"]["coverage"])
                print(f"{time.time() - t0:5.0f}s simulated {sims[f]}", flush=True)
                ph.step(i)
    r["monte_carlo"] = [got[a] for a in MC]
    r["verdicts"] = verdicts(r)
    r["implications"] = A.implications([r["primary"][q]["est"] for q in A.P])
    rows = r["grid"].pop("rows")
    with open("results/grid.csv", "w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rounded(rows))
    with open("results/results.json", "w", encoding="utf8", newline="\n") as f:
        json.dump(rounded(r), f, indent=1)
    with run.phase("figures"):
        sys.path.insert(0, "figs")
        import make_figures
        make_figures.main()
    for q in A.P:
        e = r["primary"][q]
        print(f"{q:6s} {e['est']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]")
    print(json.dumps(r["verdicts"], indent=1))
    print(f"finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
