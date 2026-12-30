"""Check every number in main.tex against the result files. Run: uv run --locked python paper/check_numbers.py

1. Each \\res{key}{value} and \\ci{key}{value}{low}{high} must equal the rounded value in the JSON file.
2. No other digit may appear in the text, except the design constants listed below, each as an exact phrase.
"""
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
FILES = {"r": "results/results.json", "f": "results/f2_gates.json", "g": "results/f2_diagnosis.json"}
DATA = {k: json.loads((HERE.parent / f).read_text(encoding="utf-8")) for k, f in FILES.items()}

# Not results: definitions and settings from the plan, and dates.
CONSTANTS = [
    "between 2002 and 2006", "from 2007--2011 to 2018--2022", "from 2002--2006 to 2007--2011", r"$F \ge 10$", r"within $\pm 0.04$", r"effect of 0.04",
    r"top 10\% papers", r"at least 93\%; 92\% with the largest", r"at least 80\% &",
    r"top 10\% by citations", r"the top 1\%", "accumulated since 1990", "TOP500", r"Y_{i,t+2}", "inputs from 2004 to 2021", r"95\% intervals from 2,000 bootstrap draws",
    r"at least 80\% of the grid", "2000--2021", "between 2000 and 2021", r"a true $\delta$ of 0.5", r"the 95\% interval contains",
    r"$\delta = -1$", r"$\delta > 0$", "$A > 0$", "includes $-1$", r"has a 10\% error", r"95\% intervals for", "true value of $-0.5$ and severe at 1.",
    r"(1+K)^{\delta}", r"\ln(1+K_{it})", r"(1+K_t)^{1+\delta} = (1+K_0)^{1+\delta} + (1+\delta)", r"\delta \neq -1", r"$\delta > -1$", r"finite $\delta > -1$", r"$\delta < -1$"]


def floor_use():
    """How often the main sample's compute is the assigned entry level instead of a listed total."""
    sys.path.insert(0, str(HERE.parent))
    import kpf
    import numpy as np
    _, _, used, rows = kpf.data()
    listed = np.nan_to_num(kpf.M["top500_tf"][rows, kpf.col(kpf.T0):kpf.col(kpf.T1) + 1]) > 0
    never = int((~(listed & used).any(1)).sum())
    return {"floor_share": 100 * float((~listed)[used].mean()), "never_listed": never}


def lookup(key):
    key, _, scale = key.partition("*")
    source, path = key.split(":", 1)
    if source == "d":
        return DERIVED[path]
    v = DATA[source]
    for p in path.split("/"):
        v = v[int(p)] if isinstance(v, list) else v[p]
    k = float(scale) if scale else 1
    if isinstance(v, dict):
        return [v["est" if "est" in v else "theta"] * k, *sorted(x * k for x in v["ci"])]
    return v * k


def differs(value, shown):
    plain = shown.replace("{,}", "")
    return f"{value:.{len(plain.partition('.')[2])}f}" != plain


DERIVED = floor_use()


def main():
    text = (HERE / "main.tex").read_text(encoding="utf-8")
    text = text.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    arg = r"\{((?:[^{}]|\{,\})*)\}"
    bad, n = [], 0
    for key, *shown in re.findall(r"\\ci" + arg * 4, text):
        for value, s in zip(lookup(key), shown):
            n += 1
            if differs(value, s):
                bad.append(f"{key}: text {s}, file {value}")
    for key, s in re.findall(r"\\res" + arg * 2, text):
        n += 1
        if differs(lookup(key), s):
            bad.append(f"{key}: text {s}, file {lookup(key)}")
    rest = re.sub(r"\\ci" + arg * 4 + r"|\\res" + arg * 2, " ", text)
    rest = re.sub(r"\\(?:citet|citep|ref|eqref|label|includegraphics(?:\[[^\]]*\])?|url)\{[^}]*\}", " ", rest)
    rest = re.sub(r"p\{[\d.]+\\linewidth\}", " ", rest)  # column widths
    rest = re.sub(r"\s+", " ", rest)
    for phrase in sorted(CONSTANTS, key=len, reverse=True):
        if phrase in rest:
            rest = rest.replace(phrase, " ")
        elif not any(phrase in p and p != phrase for p in CONSTANTS):
            bad.append(f"listed constant not in the text: {phrase}")
    bad += [f"unlisted number: ...{rest[max(0, m.start() - 40):m.end() + 25]}..." for m in re.finditer(r"\d+", rest)]
    print("\n".join(bad) or f"{n} values match the result files; no unlisted number in the text")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
