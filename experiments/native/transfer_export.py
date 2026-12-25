"""Export generated schedules without consulting any held-out timings."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from range_policy import ROOT,SLOT,WORKERS,GROUPS,domain
from transfer_policy import TEST,compile_plans,legacy,catalog
sys.path.insert(0,str(ROOT/"experiments/pipeline"))
from inject import emit

SOURCE = ROOT/"experiments/native/schedules.json"


def policy(profile,prior=None,lengths=TEST):
    tile = profile["tile"]
    if not lengths or len(set(lengths))!=len(lengths) or any(type(n)!=int or not 2<=n<=512 for n in lengths):
        raise ValueError("expected distinct single-batch lengths from 2 to 512")
    result = dict(source=sha256(SOURCE.read_bytes()).hexdigest(),workers=WORKERS,groups=GROUPS,
                  backend="native",choices={},partitions={},tile=tile,slot=SLOT)
    for n in lengths:
        d = domain(n,tile)
        menu,_ = compile_plans(d,profile)
        modes = menu[:1]
        if prior:
            modes = catalog(menu,legacy(d,prior["rates"]))[0].values()
        result["choices"][str(n)] = menu[0]["name"]
        result["partitions"][str(n)] = {p["name"]:list(p["cuts"]) for p in modes}
    return result


def controls(config,n,compact):
    # auto is the physical plan itself. Do not time or count it twice.
    best = config["choices"][str(n)]
    plans = config["partitions"][str(n)]
    if compact:
        return [k for k in plans if k!=best and plans[k]==plans[best] and k[-1]==best[-1]]
    return [k for k in plans if k!=best]+(["sync128","wave","joint"] if n in (128,512) else [])


def prompts(requests,dest):
    data = json.loads(Path(requests).read_bytes())
    for j,n in enumerate(TEST):
        ids = next(r["ids"] for r in data if r["n"]==512 and r["request"]==j)
        if len(ids)!=512:
            raise ValueError("incomplete WikiText input")
        (dest/f"{n}.ids").write_text(" ".join(map(str,ids[:n])))


def main(path,mode,requests):
    if mode=="prompts":
        prompts(requests,path)
        return
    if mode not in ("full","compact","deploy"):
        raise ValueError("expected full, compact, deploy or prompts")
    profile = json.loads((path/"training.json").read_bytes())["profile"]
    prior = None if mode=="deploy" else json.loads((path/"prior.json").read_bytes())
    lengths = tuple(map(int,requests.split(","))) if mode=="deploy" and requests else TEST
    config = policy(profile,prior,lengths)
    engine = Path("engine")
    (engine/"policy.json").write_text(json.dumps(config,separators=(",",":")))
    Path("llama-src/src/schedules.inc").write_text(emit(SOURCE,config))
    if not prior:
        return
    prompts(requests,engine)
    with (engine/"modes.inc").open("w") as out:
        for n in TEST:
            for name in controls(config,n,mode=="compact"):
                cond = "" if name=="sync128" else " && steps==1"
                out.write(f'if(n=={n}{cond}) order.push_back("{name}");\n')


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3] if len(sys.argv)>3 else None)
