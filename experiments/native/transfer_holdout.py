"""Second length holdout. Freeze both rules before timing any height."""
import json
import sys
from pathlib import Path

from transfer_policy import compile_plans,domain,times
from row_layout import regular_if_close

LENGTHS = (109,201,277,397)


def decisions(d,profile):
    plans,_ = compile_plans(d,profile)
    best = regular_if_close(d,plans,profile["tolerance"])
    return dict(minimum=plans[0]["name"],regular=best["name"],plans=plans)


def candidates(d,plans):
    first = plans[0]
    modes = {}
    aliases = {}
    seen = {}
    def insert(x):
        key = x["pipeline"],x["bank"],tuple(x["cuts"])
        label = seen.setdefault(key,x["name"])
        modes.setdefault(label,x)
        aliases[x["name"]] = label
    for x in plans:
        insert(x)
    for h in d.feasible_heights():
        insert(dict(first,name=f"h{h}",cuts=d.uniform(h)))
    return modes,aliases


def main(repeat=False):
    from transfer import Replay,LIB,TILE,save,WORKERS,SLOT,HEADS
    profile = json.loads(Path("sweep/training.json").read_bytes())["profile"]
    if TILE!=profile["tile"]:
        raise ValueError("wrong native width")
    frozen = {n:decisions(domain(n,TILE),profile) for n in LENGTHS}
    if repeat:
        if json.loads(Path("sweep/holdout.json").read_bytes())!=json.loads(json.dumps(frozen)):
            raise ValueError("different plans")
    else:
        save("holdout",frozen)
    team = LIB.range_team(WORKERS,SLOT,HEADS*max(LENGTHS))
    try:
        for n in LENGTHS:
            f = Replay(n)
            plans = frozen[n]["plans"]
            modes,_ = candidates(f.d,plans)
            if repeat:
                result = f.bench(team,list(modes.values()),89000+n,11,audit_cpu=True)
                save("repeat"+str(n),result)
                print(n,len(modes),min(times(result),key=times(result).get),flush=True)
                continue
            scan = f.bench(team,list(modes.values()),87000+n,5)
            y = times(scan)
            leaders = sorted(y,key=y.get)[:6]
            keys = dict.fromkeys(leaders+[x["name"] for x in plans])
            confirm = f.bench(team,[modes[k] for k in keys],88000+n,19)
            save(str(n),dict(scan=scan,confirm=confirm))
            print(n,len(y),leaders[0],min(times(confirm),key=times(confirm).get),flush=True)
    finally:
        LIB.range_release(team)


if __name__=="__main__":
    main(sys.argv[1:]==["--repeat"])
