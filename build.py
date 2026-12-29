"""Turn the raw cache into the committed panel. Usage: python build.py <raw dir>"""
import csv, json, sys
import numpy as np
import pandas as pd

RAW = sys.argv[1]
load = lambda n: json.load(open(f"{RAW}/{n}.json", encoding="utf8"))
names = pd.read_csv("data/names.csv", keep_default_na=False).set_index("iso").name
top = pd.read_csv("data/panel_long.csv", keep_default_na=False, na_values=[""])
top = top[top["var"] == "top500_tf"].set_index(["iso", "year"]).v
meta = {}


def wb(code):
    d = [(r["countryiso3code"], int(r["date"]), r["value"]) for r in load(f"wb_{code}")[1] if r["value"] is not None]
    meta.update({r["country"]["id"]: r["countryiso3code"] for r in load(f"wb_{code}")[1]})
    d = pd.DataFrame(d, columns=["iso", "year", "v"])
    return d[d.iso.isin(names.index)].set_index(["iso", "year"]).v


P = {"pop": wb("SP.POP.TOTL"), "articles": wb("IP.JRN.ARTC.SC"), "patents": wb("IP.PAT.RESD")}
P["gerd"] = wb("GB.XPD.RSDV.GD.ZS") / 100 * wb("NY.GDP.MKTP.PP.KD")
wb_h = wb("SP.POP.SCIE.RD.P6") * P["pop"] / 1e6
iso2 = {**{k: v for k, v in meta.items() if v in names.index}, "TW": "TWN"}

world = {}
for m in ("all", "top10", "top1"):
    r = {}
    for y in range(1990, 2025):
        world[m, y] = load(f"oa_field_{m}_{y}")["meta"]["count"]
        for g in load(f"oa_country_{m}_{y}")["group_by"]:
            c = iso2.get(g["key"][-2:])
            if c:
                r[c, y] = g["count"]
    P[f"oa_{m}"] = pd.Series(r)
for d in (1, 2, 3, 4):
    P[f"dom{d}"] = pd.Series({(iso2[g["key"][-2:]], y): g["count"] for y in range(2000, 2025)
                              for g in load(f"oa_dom{d}_top10_{y}")["group_by"] if g["key"][-2:] in iso2})


def msti():
    r = [(x["REF_AREA"], int(x["TIME_PERIOD"]), float(x["OBS_VALUE"])) for x in
         csv.DictReader(open(f"{RAW}/msti_researchers.csv", encoding="utf8")) if x["OBS_VALUE"]]
    s = pd.DataFrame(r, columns=["iso", "year", "v"]).set_index(["iso", "year"]).v
    assert s.index.is_unique
    return s[s.index.get_level_values(0).isin(names.index) & (s > 0)]


def fill(s, gap=3):
    """Interpolate runs of at most `gap` missing years in logs; never extrapolate."""
    s = np.log(s.reindex(range(1981, 2026)))
    run = s.isna().groupby(s.notna().cumsum()).transform("sum")
    return np.exp(s.interpolate(limit_area="inside").where(s.notna() | (run <= gap)))


oe, rows, src = msti(), {}, {}
since = lambda s, c: s[c][s[c].index >= 2000] if c in s.index.get_level_values(0) else pd.Series(dtype=float)
for c in names.index:
    a, b = since(oe, c), since(wb_h, c)
    pick = "OECD" if len(a) >= 10 else "UNESCO/WB" if len(b) >= 1 else None
    if pick:
        raw = (oe if pick == "OECD" else wb_h)[c]
        for y, v in fill(raw).dropna().items():
            rows[c, y] = v
            src[c, y] = (pick, int(y not in raw.index))
P["H"] = pd.Series(rows)
P["H_interp"] = pd.Series({k: v[1] for k, v in src.items()})
P["H_oecd"] = pd.Series({k: int(v[0] == "OECD") for k, v in src.items()})
P["top500_tf"] = top[top.index.get_level_values(0) != "_ENTRY"]
d = pd.DataFrame(P)
d.index.names = ["iso", "year"]
d = d[d.index.get_level_values(1).isin(range(1990, 2025))]
d = d[d.index.get_level_values(0).isin(set(P["H"].index.get_level_values(0)))]
d.map(lambda x: float(f"{x:.7g}")).to_csv("data/kpf_panel.csv", lineterminator="\n")
w = pd.Series(world).unstack(0)
w["top500_entry_tf"] = top["_ENTRY"]
w.rename_axis("year").to_csv("data/world.csv", lineterminator="\n")
print(d.shape, d.index.get_level_values(0).nunique(), "countries with researchers"); print(d.notna().sum().to_dict())
print(w.iloc[::6])
