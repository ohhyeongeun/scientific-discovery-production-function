"""Download OpenAlex grouped counts for the follow-up, one request at a time. Usage: python fetch2.py <raw dir> exposures|outcomes|anytopic
No key, no personal details; cached; stops when under $0.01 of the free daily budget is left."""
import json, os, sys, time, urllib.error, urllib.parse, urllib.request

RAW, STAGE = sys.argv[1:3]
os.makedirs(RAW, exist_ok=True)
AI = '"machine learning" OR "deep learning" OR "neural network" OR "neural networks" OR "random forest" OR "support vector machine"'
FALSE = 'CRISPR OR "next generation sequencing"'
T10 = "citation_normalized_percentile.is_in_top_10_percent:true"
T1 = "citation_normalized_percentile.is_in_top_1_percent:true"
FIELDS = [f for f in range(11, 37) if f != 17]
PER = {"p0": "2002-2006", "p1": "2007-2011", "p2": "2018-2022"}


def url(years, *extra, group="authorships.countries,publication_year", search=None, **kw):
    f = ["type:article|review", f"publication_year:{years}", *extra] + ([f"title_and_abstract.search:{search}"] if search else [])
    return "https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": ",".join(f), **({"group_by": group} if group else {}), "per_page": 200, **kw}, safe=":|,")


jobs = {}
if STAGE == "exposures":
    for n, x in (("ai", "primary_topic.subfield.id:1702"), ("cs", "primary_topic.field.id:17"), ("all", None)):
        jobs[f"s_{n}"] = url(PER["p0"], *([x] if x else []), group="authorships.countries")
    for p, y in PER.items():
        g = dict(group="primary_topic.field.id")
        jobs[f"w_all_{p}"], jobs[f"w_ai_{p}"], jobs[f"w_false_{p}"] = url(y, **g), url(y, search=AI, **g), url(y, search=FALSE, **g)
    for f in FIELDS:
        x = f"primary_topic.field.id:{f}"
        jobs[f"all_{f}"] = url("2002-2011|2018-2022", x)
        jobs[f"ai_{f}"] = url("2002-2011|2018-2022", x, search=AI)
        jobs[f"top10pre_{f}"] = url("2002-2011", x, T10)
    s = dict(group=None, sample=100, seed=7, select="id,title,abstract_inverted_index")
    nocs = "primary_topic.field.id:!17"
    jobs["audit_ai"] = url(PER["p2"], nocs, search=AI, **s)
    jobs["audit_other"] = url(PER["p2"], nocs, **s)
elif STAGE == "anytopic":  # sensitivity check, only once the primary outcome is complete
    if not all(os.path.exists(f"{RAW}/top10post_{f}.json") for f in FIELDS):
        sys.exit("primary outcome incomplete; any-topic counts not fetched")
    for f in FIELDS:
        jobs[f"anytopic_{f}"] = url("2007-2011|2018-2022", f"topics.field.id:{f}", T10)
else:
    for f in FIELDS:  # the primary outcome first, so that the allowance cannot leave it incomplete
        jobs[f"top10post_{f}"] = url("2018-2022", f"primary_topic.field.id:{f}", T10)
    for p in ("p1", "p2"):
        jobs[f"w_kw_{p}"] = url(PER[p], "keywords.id:machine-learning|deep-learning|artificial-neural-network", group="primary_topic.field.id")
    for f in FIELDS:
        x = f"primary_topic.field.id:{f}"
        jobs[f"top1_{f}"] = url("2002-2011|2018-2022", x, T1)
        jobs[f"top10ai_{f}"] = url("2002-2011|2018-2022", x, T10, search=AI)
spent = 0.0
for n, u in jobs.items():
    p = f"{RAW}/{n}.json"
    if os.path.exists(p):
        continue
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib research script"}), timeout=60)
    except urllib.error.HTTPError as e:
        print("FAILED", n, e.code, e.read()[:300]); break
    b = r.read(); json.loads(b)
    open(p, "wb").write(b)
    spent += float(r.headers.get("X-RateLimit-Cost-USD", 0)); left = float(r.headers.get("X-RateLimit-Remaining-USD", 1))
    if left < 0.01:
        print("budget nearly used; stopping, left", left); break
    time.sleep(0.1)
print(sum(os.path.exists(f"{RAW}/{n}.json") for n in jobs), "of", len(jobs), f"cached; spent ${spent:.4f}")
