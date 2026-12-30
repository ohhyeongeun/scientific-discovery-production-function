"""Turn the raw cache into compact tables. Usage: python build2.py <raw dir> exposures|outcomes|anytopic"""
import json, sys
import pandas as pd

RAW, STAGE = sys.argv[1:3]
FIELDS = [f for f in range(11, 37) if f != 17]
load = lambda n: json.load(open(f"{RAW}/{n}.json", encoding="utf8"))
tail = lambda g: g["key"].split("/")[-1]


def cells(name, col, keep):
    r = {}
    for f in FIELDS:
        for g in load(f"{name}_{f}")["group_by"]:
            if tail(g) in keep:
                for y in g["groups"]:
                    r[tail(g), f, int(y["key"])] = y["count"]
    return pd.Series(r, name=col, dtype=float)


def save(cols, path, keep, years):
    ix = pd.MultiIndex.from_product([sorted(keep), FIELDS, years], names=["iso", "field", "year"])
    pd.DataFrame({c.name: c.reindex(ix).fillna(0).astype(int) for c in cols}).to_csv(path, lineterminator="\n")


Y0, Y2 = list(range(2002, 2012)), list(range(2018, 2023))
if STAGE == "exposures":
    s = pd.DataFrame({n: {tail(g): g["count"] for g in load(f"s_{n}")["group_by"]} for n in ("ai", "cs", "all")})
    s = s[(s.index != "unknown") & (s.ai >= 20)].sort_values("all", ascending=False).head(60).astype(int)
    s.rename_axis("iso").to_csv("data/f2_specialisation.csv", lineterminator="\n")
    w = pd.DataFrame({(int(tail(g)), p, n): {"v": g["count"]} for n in ("all", "ai", "false") for p in ("p0", "p1", "p2")
                      for g in load(f"w_{n}_{p}")["group_by"] if tail(g).isdigit()}).T.v.unstack().reindex(columns=["all", "ai", "false"]).fillna(0).astype(int)
    w.rename_axis(["field", "period"]).loc[FIELDS].to_csv("data/f2_world.csv", lineterminator="\n")
    names = {int(tail(g)): g["key_display_name"] for g in load("w_all_p2")["group_by"]}
    pd.Series({f: names[f] for f in FIELDS}, name="name").rename_axis("field").to_csv("data/f2_fields.csv", lineterminator="\n")
    save([cells("all", "all", s.index), cells("ai", "ai", s.index)], "data/f2_cells.csv", s.index, Y0 + Y2)
    save([cells("top10pre", "top10", s.index)], "data/f2_top10_pre.csv", s.index, Y0)
elif STAGE == "anytopic":
    k = pd.read_csv("data/f2_specialisation.csv", keep_default_na=False).iso
    save([cells("anytopic", "top10", set(k))], "data/f2_any_topic.csv", set(k), list(range(2007, 2012)) + Y2)
else:
    k = pd.read_csv("data/f2_specialisation.csv", keep_default_na=False).iso
    save([cells("top10post", "top10", set(k))], "data/f2_top10_post.csv", set(k), Y2)
    save([cells("top1", "top1", set(k)), cells("top10ai", "top10_ai", set(k))], "data/f2_secondary.csv", set(k), Y0 + Y2)
    w = pd.DataFrame({(int(tail(g)), p): {"kw": g["count"]} for p in ("p1", "p2") for g in load(f"w_kw_{p}")["group_by"] if tail(g).isdigit()}).T
    w.rename_axis(["field", "period"]).to_csv("data/f2_world_keywords.csv", lineterminator="\n")
