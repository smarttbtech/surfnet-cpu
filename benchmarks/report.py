"""Recompute elapsed-time and working-memory summaries from the released tables."""
import csv
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open(encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))

def require(ok, label):
    if not ok:
        raise ValueError(f"Inconsistent measurements for {label}")

def main():
    pairs = read("patches.csv")
    require(len(pairs) == 7 and all(int(r['mismatches']) == 0 for r in pairs), "paired fields")
    main = [r for r in pairs if r["study"] == "main"]
    other = [r for r in pairs if r["study"] == "transfer"]
    stock = [r for r in pairs if r["study"] == "stock"]
    require((len(main),len(other),len(stock))==(4,2,1), "cohorts")
    require(sum(int(r["hashes"]) for r in main+other) == 114, "field count")
    for title, group in [
        ("PHerc. 139", main), ("PHerc. 139 without restart", [r for r in main if r["case"] != "W059T0"]),
        ("PHerc. 211", other), ("Stock scheduling control", stock)
    ]:
        a,b = [sum(float(r[key]) for r in group) for key in ("A_s","B_s")]
        print(f"{title}    {a:.2f} s -> {b:.2f} s    {a/b:.2f}x")
    process = read("process.csv")
    require([r["mode"] for r in process] == ["reference","fast","compact","compact","fast","reference"],"order")
    for mode in ("reference","fast","compact"):
        t=mean(float(r["wall_s"]) for r in process if r["mode"]==mode)
        print(f"Mean process wall time ({mode})    {t:.2f} s")
    peak=read("peak.csv")
    measured=read("solver.csv")
    for sample in ("locate","refine"):
        rows=[r for r in measured if r["sample"]==sample and r["warmup"]=="0"]
        sizes={(int(r["v25_bytes"]),int(r["v31_bytes"])) for r in rows}
        require(len(rows)==6 and len(sizes)==1, sample)
        a,b=sizes.pop()
        print(f"{sample} working arrays    {a:,} -> {b:,} bytes    {100*(1-b/a):.2f}% less")
        for mode in ("v25","v31"):
            rss=[int(r["after_kib"]) for r in peak if r["sample"]==sample and r["mode"]==mode]
            require(len(rss)==4, sample)
            ms=median(float(r[mode+"_ns"]) for r in rows)/1e6
            print(f"    {mode}    {ms:.2f} ms    {median(rss)/1024:.2f} MiB")

if __name__ == "__main__":
    main()
