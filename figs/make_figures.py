"""Draw the four figures from results/. Regenerate: uv run --locked python figs/make_figures.py"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from orx_figstyle import BASELINE, PALETTE, TEXT, figure_grid, panel_labels, save, use_style

NAME = {"all": "All papers", "top10": "Top-10% papers", "top1": "Top-1% papers", "articles": "S&E articles", "patents": "Resident patents"}
COLOR = dict(zip(NAME, (PALETTE[k] for k in ("blue", "orange", "green", "purple", "red"))))
STYLE = dict(zip(NAME, ("-", "--", ":", "-.", (0, (4, 1, 1, 1, 1, 1)))))


def dots(ax, rows, ref, xlabel, colors=None):
    """Horizontal estimates with intervals; rows are (label, estimate, (low, high))."""
    for j, (n, e, (lo, hi)) in enumerate(rows):
        c = colors[j] if colors else PALETTE["blue"]
        ax.plot([lo, hi], [j, j], color=c, lw=1.2)
        ax.plot(e, j, "o", color=c)
    ax.axvline(ref, color=BASELINE, lw=0.8)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def productivity(r):
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.46)
    for o, n in NAME.items():
        a.plot(range(2000, 2022), r["trends"][o]["index"], color=COLOR[o], ls=STYLE[o], label=n)
    a.axhline(1, color=BASELINE, lw=0.8)
    a.set(xlabel="Year", ylabel="Output per researcher (2000 = 1)", xticks=(2000, 2005, 2010, 2015, 2020))
    fig.legend(loc="outside lower center", ncols=5)
    dots(b, [(n, 100 * r["trends"][o]["equal_weight"]["est"], [100 * v for v in r["trends"][o]["equal_weight"]["ci"]]) for o, n in NAME.items()],
         0, "Trend, mean of countries (% per year)", list(COLOR.values()))
    panel_labels((a, b))
    save(fig, f"{HERE}/fig1_productivity")


def specifications(r):
    rows = list(csv.DictReader(open(f"{HERE}/../results/grid.csv", encoding="utf8")))
    fig, axes = figure_grid(1, 3, width=TEXT, ratio=0.46)
    for ax, q, s in zip(axes, ("alpha", "beta", "delta"), (r"$\alpha$ (researchers)", r"$\beta$ (TOP500 compute)", r"$\delta$ (difficulty)")):
        for j, x in enumerate(sorted(rows, key=lambda x: float(x[q]))):
            c = COLOR[x["out"]]
            ax.plot([j, j], [float(x[q + "_lo"]), float(x[q + "_hi"])], color=c, lw=0.7, alpha=0.6)
            ax.plot(j, float(x[q]), "o", ms=1.6, color=c)
        ax.axhline(0, color="black", lw=0.8)
        ax.set(xlabel="Specification (sorted)", ylabel=s, xticks=(0, 50, 99), xticklabels=("1", "51", "100"))
    fig.legend(handles=[axes[0].plot([], [], "o-", color=COLOR[o], label=n)[0] for o, n in NAME.items()], loc="outside lower center", ncols=5)
    panel_labels(axes)
    save(fig, f"{HERE}/fig2_specifications")


def identification(r):
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.56)
    p = r["primary"]["delta"]
    a.axhspan(*p["ci"], color=BASELINE, alpha=0.25, lw=0, label="Estimate in the real data")
    a.axhline(p["est"], color=BASELINE, lw=0.8)
    a.plot([-1.1, 1.1], [-1.1, 1.1], color="black", lw=0.6, ls=":", label="Perfect recovery")
    for k, c, mk, dx in (("persistent", PALETTE["blue"], "o", -0.03), ("country trends", PALETTE["red"], "s", 0.03)):
        s = sorted((x for x in r["monte_carlo"] if x["kind"] == k), key=lambda x: x["true_delta"])
        m = np.array([x["delta"]["mean"] for x in s])
        lo, hi = np.array([x["delta"]["range95"] for x in s]).T
        a.errorbar([x["true_delta"] + dx for x in s], m, [m - lo, hi - m], fmt=mk, color=c, lw=1, ms=3,
                   label={"persistent": "Simulated: persistent noise", "country trends": "Simulated: country trends too"}[k])
    a.set(xlabel=r"True $\delta$ in the simulation", ylabel=r"Estimated $\delta$", ylim=(-1.6, 1.15))
    fig.legend(loc="outside lower center", ncols=2)
    v = r["variants"]
    sel = [("Primary", r["primary"]), ("Half-panel jackknife", r["primary"]["jackknife"]), ("First differences", v["first differences"]),
           ("Long differences", v["long differences"]), ("Country trends", v["with country trends"]), ("World stock, no\nyear effects", v["world K, no year effects"]),
           ("World stock,\nlinear trend", v["world K, linear trend"]), ("R&D spending\nas input", v["R&D spending as H"]), ("Adding current\noutput", v["with current output"])]
    dots(b, [(n, x["delta"]["est"], x["delta"]["ci"]) for n, x in sel], 0, r"$\delta$ in the real data")
    panel_labels((a, b))
    save(fig, f"{HERE}/fig3_identification")


def forecast(r):
    import analysis
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.46)
    m = r["forecast"]["top10"]["models"]
    names = {"no change": "No change", "pooled growth": "Same growth for all", "country drift": "Own past growth", "H only": "Level + H", "autoregressive + population": "AR + population",
             "autoregressive + K": "AR + K", "autoregressive + C": "AR + C", "autoregressive + H": "AR + H", "autoregressive + H, C": "AR + H, C", "full": "Full (AR + H, C, K)"}
    dots(a, [(n, m[k]["ratio_to_autoregressive"]["est"], m[k]["ratio_to_autoregressive"]["ci"]) for k, n in names.items()], 1,
         "5-year error relative to AR")
    for d, c, ls in ((0.0, "blue", "-"), (0.5, "orange", "--"), (1.0, "green", "-."), (3.0, "red", ":")):
        k = analysis.path(d, 0.0)
        b.plot(k / k[0], color=PALETTE[c], ls=ls, label=rf"$\delta={d:g}$")
    b.set(xlabel="Years with constant inputs", ylabel="Knowledge stock (1+K), start = 1")
    b.legend()
    panel_labels((a, b))
    save(fig, f"{HERE}/fig4_forecast_and_growth")


def main():
    use_style()
    r = json.load(open(f"{HERE}/../results/results.json", encoding="utf8"))
    for f in (productivity, specifications, identification, forecast):
        f(r)


if __name__ == "__main__":
    main()
