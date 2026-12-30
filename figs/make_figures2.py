"""Draw the follow-up's figures from results/f2_*.json. Regenerate: uv run --locked python figs/make_figures2.py [results dir] [output dir]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
from orx_figstyle import BASELINE, MUTED, PALETTE, TEXT, figure, figure_grid, panel_labels, save, use_style

SESOI = 0.04
RES, OUT = (sys.argv[1:3] + [f"{HERE}/../results", HERE][len(sys.argv) - 1:])[:2]


def dots(ax, rows, xlabel):
    """Rows are (label, fit, colour name)."""
    ax.axvspan(-SESOI, SESOI, color=MUTED, alpha=0.45, lw=0)
    ax.axvline(0, color=BASELINE, lw=0.8)
    for j, (_, x, c) in enumerate(rows):
        ax.plot(x["ci"], [j, j], color=PALETTE[c], lw=1.2)
        ax.plot(x["theta"], j, "o", color=PALETTE[c])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)


def gates(g):
    """World rise of AI by field; first stage; pre-period checks."""
    fig, (a, b, c) = figure_grid(1, 3, width=TEXT, ratio=0.62, width_ratios=(1.25, 0.8, 1))
    top = list(g["sample"]["field_ai_rise_points"].items())
    a.barh([k.split(",")[0].replace(" and ", " & ") for k, _ in top], [v for _, v in top], color=PALETTE["blue"])
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", labelsize=5.5)
    a.set_xlabel("Rise in world AI share\n(percentage points)")
    x = g["gate1_first_stage"]
    b.errorbar([0], [x["theta"]], [[x["theta"] - x["ci"][0]], [x["ci"][1] - x["theta"]]], fmt="o", color=PALETTE["red"], lw=1.2)
    b.axhline(0, color=BASELINE, lw=0.8)
    b.set(xlim=(-1, 1), xticks=(0,), xticklabels=("First stage",), ylabel="AI-share points per SD $\\times$ SD")
    dots(c, [("AI\nexposure", g["gate3_placebo"], "blue"), ("False\nexposure", g["gate4_false_exposure_pre_period"], "orange")], "Pre-period effect\n(log points)")
    panel_labels((a, b, c))
    save(fig, f"{OUT}/f2_gates")


def main():
    use_style()
    g = json.load(open(f"{RES}/f2_gates.json", encoding="utf8"))
    gates(g)
    if not os.path.exists(f"{RES}/f2_main.json"):  # gate 1 failed: the main outcome was never opened
        return
    m = json.load(open(f"{RES}/f2_main.json", encoding="utf8"))
    unit = r"$\theta$ (log points per SD $\times$ SD)"
    rows = [("Pre-period placebo", g["gate3_placebo"], "orange"), ("False exposure, pre-period", g["gate4_false_exposure_pre_period"], "orange"),
            ("Top-10% papers (primary)", m["primary"], "blue"), ("False exposure, main period", m["false_exposure"], "orange"),
            ("Non-AI top-10% papers", m["companion_non_ai_top10"], "green")]
    rows += [(k[0].upper() + k[1:], x, "green") for k, x in m["secondary"].items()]
    fig, ax = figure(width=TEXT, ratio=0.5)
    dots(ax, rows, unit)
    save(fig, f"{OUT}/f2_fig1_estimates")
    fig, ax = figure(width=TEXT, ratio=0.45)
    dots(ax, [("Primary", m["primary"], "blue")] + [(k[0].upper() + k[1:], x, "purple") for k, x in m["sensitivity"].items()], unit)
    save(fig, f"{OUT}/f2_fig2_sensitivity")
    fig, (a, b) = figure_grid(1, 2, width=TEXT, ratio=0.75)
    top = list(g["sample"]["field_ai_rise_points"].items())
    a.barh([k for k, _ in top], [v for _, v in top], color=PALETTE["blue"])
    a.invert_yaxis()
    a.grid(axis="y", visible=False)
    a.tick_params(axis="y", labelsize=5.5)
    a.set_xlabel("Rise in world AI share (points)")
    for part in (range(2002, 2012), range(2018, 2023)):
        x = [m["by_year"][str(t)] for t in part]
        b.errorbar(part, [v["theta"] for v in x], [1.96 * v["clustered_se"] for v in x], fmt="o-", color=PALETTE["blue"], ms=2.5, lw=1)
    b.axhline(0, color=BASELINE, lw=0.8)
    b.axvspan(2011.5, 2017.5, color=MUTED, alpha=0.45, lw=0)
    b.set(xlabel="Year (2012–17 not collected)", ylabel=r"$\theta$ relative to 2007–11 mean", xticks=(2002, 2007, 2012, 2017, 2022))
    panel_labels((a, b))
    save(fig, f"{OUT}/f2_fig3_exposure_and_years")


if __name__ == "__main__":
    main()
