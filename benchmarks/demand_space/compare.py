"""Compare the same expanded search space across CPU stacks."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sys

from report import CASES, SEEDS, VECTOR_CASES, VECTOR_SEEDS, TIMES, proportional, read, require, write


def fixtures(path):
    manifest = {}
    for row in read(path):
        key = row["suite"],int(row["seed"]),(row["kind"],int(row["m"]),int(row["k"]))
        require(key not in manifest,"duplicate input")
        hashes = tuple(row[field] for field in ("coefficients","pilot","input"))
        require(all(len(bytes.fromhex(h))==32 for h in hashes),key)
        manifest[key] = hashes
    expected = {("vectors",s,c) for s in VECTOR_SEEDS for c in VECTOR_CASES}
    expected.update(("base",s,c) for s in SEEDS for c in CASES)
    require(set(manifest)==expected,"incomplete fixture hashes")
    return manifest


def compare(folder, name):
    def key(r):
        return (r["kind"],int(r["m"]),int(r["k"])),int(r["seed"])
    plans = {key(r):r["auto"] for r in read(folder/"choices.csv")}
    times = defaultdict(dict)
    for r in read(folder/"samples.csv"):
        if r["macs_per_row"]:
            times[key(r)][r["tag"]] = median(int(r[t]) for t in TIMES)
    for case in sorted(VECTOR_CASES):
        group = [(plans[case,s], times[case,s]) for s in sorted(VECTOR_SEEDS)]
        def latency(tag):
            return median(t[tag] for p,t in group)
        direct = [p for p in group[0][1] if proportional(case[0],p)]
        base = min(direct,key=lambda p:(latency(p),p))
        fixed = min(group[0][1],key=lambda p:(latency(p),p))
        automatic = median(t[p] for p,t in group)
        gains = [min(t[i] for i in direct)/t[p] for p,t in group]
        counts = Counter(p for p,t in group)
        choices = " ".join(f"{p}={counts[p]}" for p in sorted(counts))
        yield [name,*case,choices,base,fixed,
               *[f"{latency(p)/1e3:.3f}" if p in group[0][1] else ""
                 for p in ("d0123","b0123","v0123","s0123",base,fixed)],
               f"{automatic/1e3:.3f}",f"{latency(base)/automatic:.5f}",
               f"{latency(base)/latency(fixed):.5f}",
               sum(t[p]<t[base] for p,t in group),sum(t[p]==t[base] for p,t in group),
               f"{min(gains):.5f}",f"{max(gains):.5f}"]


def counters(path, name):
    rows = defaultdict(dict)
    metadata = {}
    for r in read(path):
        event,tag,seed = r["event"],r["tag"],int(r["seed"])
        key = (int(r["m"]),int(r["k"]),tag,event)
        require(seed not in rows[key], key)
        require(int(r["enabled"])==int(r["running"])>0, "multiplexed event")
        require(int(r["calls"])==10 and int(r["count"])>=0,r)
        pair = r["type"],r["code"]
        require(metadata.setdefault(event,pair)==pair,event)
        rows[key][seed] = int(r["count"])/int(r["calls"])
    require({"cycles","instructions"}<=metadata.keys(),"missing hardware counters")
    expected = {(m,k,tag,e) for kind,m,k in VECTOR_CASES if kind=="two"
                for tag in ("b0123","d0123","s0123","v0123") for e in metadata}
    require(set(rows)==expected,"incomplete data")
    for key,values in sorted(rows.items()):
        require(set(values)==VECTOR_SEEDS,"missing seed")
        yield [name,*key,*metadata[key[-1]],f"{median(values.values()):.1f}"]


def check(dest, header, rows, export):
    if export:
        write(dest,header,rows)
    require(read(dest)==[dict(zip(header,map(str,row))) for row in rows],dest.name)


def main(root, export):
    sc = root/"shenchao"
    m4,linux = [fixtures(sc/f) for f in ("fixtures-m4.csv","fixtures-linux.csv")]
    matches = [sum(m4[k][i]==linux[k][i] for k in m4) for i in range(3)]
    require(matches==[50,0,0], "archived seed replay")
    print("Matching seed regeneration hashes for weights, pilot and input:",matches)
    header = ["stack","kind","m","k","chosen","best_uncompressed","best_fixed",
              "d_us","b_us","v_us","s_us","uncompressed_us","fixed_us","auto_us",
              "auto_gain","fixed_gain","auto_wins","auto_ties",
              "min_gain_vs_per_seed_uncompressed","max_gain_vs_per_seed_uncompressed"]
    trials = [(root/"vectors","m4"),(sc/"vectors","seeded"),
              (sc/"wheel","wheel"),(sc/"explicit","explicit")]
    check(sc/"comparison.csv",header,[row for path,label in trials
                                      for row in compare(path,label)],export)
    event_header = ["stack","m","k","tag","event","type","code","median_per_call"]
    check(sc/"counters.csv",event_header,[row for label in ("wheel","explicit")
                                         for row in counters(sc/(label+".csv"),label)],export)
    print("Verified expanded candidates and Linux per-call counters.")


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2:]==["--export"])
