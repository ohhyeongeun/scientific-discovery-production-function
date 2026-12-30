"""After the result: does leaving out a country's own papers explain the negative first stage? Point estimates only, no new verdict.
Written with separate code from exposure.py, so the first row also recomputes gate 1. Run: uv run --locked python diagnose2.py"""
import json

import numpy as np
import pandas as pd


def z(v):
    return (v - v.mean()) / v.std(ddof=0)


def first_stage(own_left_in=False, drop=()):
    read = lambda n: pd.read_csv(f"data/f2_{n}.csv", keep_default_na=False)
    spec, cells, world, top = read("specialisation").set_index("iso"), read("cells"), read("world"), read("top10_pre")
    when = lambda y: np.select([y.between(2007, 2011), y.between(2018, 2022)], ["p1", "p2"], "")
    g = cells.assign(period=when(cells.year)).query("period != ''").groupby(["iso", "field", "period"])[["all", "ai"]].sum().reset_index()
    g = g.merge(world, on=["field", "period"], suffixes=("", "_w"))
    g["own"] = 100 * g.ai / g["all"].clip(lower=1)
    g["exposure"] = 100 * (g.ai_w - (0 if own_left_in else g.ai)) / (g.all_w - (0 if own_left_in else g["all"]))
    p = g.pivot(index=["iso", "field"], columns="period", values=["own", "exposure"])
    e = pd.DataFrame({"y": p.own.p2 - p.own.p1, "a": z(p.exposure.p2 - p.exposure.p1)}).reset_index()
    e["s"] = e.iso.map(z(np.log(spec.ai / spec["all"])))
    e["o"] = e.iso.map(z(np.log((spec.cs - spec.ai) / spec["all"])))
    base = top[when(top.year) == "p1"].groupby(["iso", "field"]).top10.sum()
    e = e[(base.reindex(pd.MultiIndex.from_frame(e[["iso", "field"]])).to_numpy() >= 20) & ~e.iso.isin(drop)]
    X = np.column_stack([e.s * e.a, e.o * e.a, pd.get_dummies(e.iso), pd.get_dummies(e.field).iloc[:, 1:]]).astype(float)
    P = np.linalg.pinv(X)
    b = P @ e.y.to_numpy()
    score = pd.Series(P[0] * (e.y.to_numpy() - X @ b)).groupby(e.iso.to_numpy()).sum()
    n = len(score)
    se = np.sqrt((score ** 2).sum() * n / (n - 1))
    return {"estimate": round(float(b[0]), 4), "F": round(float((b[0] / se) ** 2), 3), "cells": len(e), "countries": n}


if __name__ == "__main__":
    r = {"as run": first_stage(), "own papers left in": first_stage(own_left_in=True), "without China and the USA": first_stage(drop=("CN", "US"))}
    json.dump(r, open("results/f2_diagnosis.json", "w", encoding="utf8", newline="\n"), indent=1)
    print(json.dumps(r, indent=1))
