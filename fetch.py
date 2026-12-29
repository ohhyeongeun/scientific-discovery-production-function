"""Download raw sources into a cache folder (network). Usage: python fetch.py <raw dir>
No key, no personal details in requests; at most 4 parallel; cached files are never fetched again."""
import json, os, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor

RAW = sys.argv[1]
os.makedirs(RAW, exist_ok=True)
OA = "https://api.openalex.org/works?per_page=200&group_by={g}&filter=type:article|review,publication_year:{y}{f}"
M = {"all": "", "top10": ",citation_normalized_percentile.is_in_top_10_percent:true",
     "top1": ",citation_normalized_percentile.is_in_top_1_percent:true"}
jobs = {}
for y in range(1990, 2026):
    for m, f in M.items():
        jobs[f"oa_country_{m}_{y}.json"] = OA.format(g="authorships.countries", y=y, f=f)
        jobs[f"oa_field_{m}_{y}.json"] = OA.format(g="primary_topic.field.id", y=y, f=f)
for y in range(2000, 2025):
    for d in (1, 2, 3, 4):
        for m in ("all", "top10"):
            jobs[f"oa_dom{d}_{m}_{y}.json"] = OA.format(g="authorships.countries", y=y, f=f",primary_topic.domain.id:{d}{M[m]}")
for c in ["SP.POP.SCIE.RD.P6", "SP.POP.TOTL", "IP.JRN.ARTC.SC", "IP.PAT.RESD", "GB.XPD.RSDV.GD.ZS", "NY.GDP.MKTP.PP.KD"]:
    jobs[f"wb_{c}.json"] = f"https://api.worldbank.org/v2/country/all/indicator/{c}?format=json&per_page=20000&date=1990:2025"
S = "https://sdmx.oecd.org/public/rest/data/OECD.STI.STP,DSD_MSTI@DF_MSTI,1.3/{}?startPeriod=1981&format=csvfile"
jobs["msti_researchers.csv"] = S.format(".A.T_RS.FTE._Z._Z")
jobs["msti_gerd.csv"] = S.format(".A.G.USD_PPP.Q._Z")
stop = []


def get(kv):
    n, u = kv
    p = f"{RAW}/{n}"
    if os.path.exists(p) or (stop and n.startswith("oa_")):
        return
    try:
        r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "python-urllib research script"}), timeout=90)
        b = r.read()
        if n.startswith("oa_"):
            json.loads(b)["group_by"]
            if int(r.headers.get("X-RateLimit-Remaining", 99)) < 20:
                stop.append(n)
        open(p, "wb").write(b)
    except Exception as e:
        print("FAILED", n, e)
        if "429" in str(e):
            stop.append(n)


with ThreadPoolExecutor(4) as ex:
    list(ex.map(get, jobs.items()))
print(sum(os.path.exists(f"{RAW}/{n}") for n in jobs), "of", len(jobs), "cached; stopped early:", bool(stop))
