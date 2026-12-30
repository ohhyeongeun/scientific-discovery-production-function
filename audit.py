"""Gate 2, blind label audit. python audit.py <raw dir> show <file>: writes the 200 papers in random order, without saying which sample
each came from. python audit.py <raw dir> join <answers>: adds the hidden labels to the judgements ("number y/n" per line)."""
import json, random, re, sys

RAW, WHAT, PATH = sys.argv[1:4]
# the same neutral extraction for both samples: the opening, then every sentence that mentions a method-like word
WORDS = re.compile(r"learn|network|forest|vector|machine|classif|predict|algorithm|neural|artificial|intelligen|comput|autom|model|regress|data", re.I)


def text(w):
    inv = w.get("abstract_inverted_index") or {}
    t = " ".join(x for _, x in sorted((i, x) for x, at in inv.items() for i in at))
    keep = [s for s in re.split(r"(?<=[.!?]) ", t[250:]) if WORDS.search(s)]
    return t[:250] + (" [...] " + " ".join(keep) if keep else "")


papers = [(s, w) for s in ("ai", "other") for w in json.load(open(f"{RAW}/audit_{s}.json", encoding="utf8"))["results"]]
random.Random(20261230).shuffle(papers)
if WHAT == "show":
    with open(PATH, "w", encoding="utf8", newline="\n") as f:
        for i, (_, w) in enumerate(papers):
            f.write(f"#{i} {w['title']}\n   {text(w)[:1100]}\n")
    print(len(papers), "papers")
else:
    a = dict(x.split()[:2] for x in open(PATH, encoding="utf8") if x.strip())
    assert len(a) == len(papers) and set(a.values()) <= {"y", "n"}
    out = [{"id": w["id"].split("/")[-1], "set": s, "uses_ml": a[str(i)] == "y"} for i, (s, w) in enumerate(papers)]
    json.dump(out, open("data/f2_audit.json", "w", encoding="utf8", newline="\n"), indent=0)
    print("saved", len(out))
