"""Freeze partitions for native Qwen3. Does not read exhaustive timing files."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from range_policy import ROOT,WORKERS,GROUPS,SLOT,domain,finalists,pick
sys.path.insert(0,str(ROOT/"experiments/pipeline"))
from inject import emit


def policy(source,prices,frozen):
    result = dict(source=sha256(source.read_bytes()).hexdigest(),workers=WORKERS,groups=GROUPS,
                  backend="native",choices={},partitions={},tile=prices["tile"],slot=SLOT)
    for test in json.loads(source.read_bytes())["tests"]:
        if len(test["shape"])!=5:
            continue
        n = test["shape"][0]
        record = frozen[str(n)]
        options = finalists(domain(n,prices["tile"]),prices["rates"])
        selected = pick(options,record["trial"])
        # The model pilot executes every exported schedule. Refuse a partial menu.
        for option in options:
            pick([option],record["trial"])
        if selected["name"]!=record["choice"]:
            raise ValueError("decision changed")
        result["choices"][str(n)] = record["choice"]
        result["partitions"][str(n)] = {p["name"]:list(p["cuts"]) for p in options}
    return result


if __name__=="__main__":
    folder = Path(sys.argv[1])
    source = ROOT/"experiments/native/schedules.json"
    result = policy(source,json.loads((folder/"prices.json").read_bytes()),
                    json.loads((folder/"frozen.json").read_bytes()))
    dest = Path(sys.argv[2]) if len(sys.argv)==3 else Path("range_eval")
    (dest/"policy.json").write_text(json.dumps(result,separators=(",",":")))
    Path("llama-src/src/schedules.inc").write_text(emit(source,result))
    with (dest/"range_modes.inc").open("w") as out:
        for n,modes in result["partitions"].items():
            for key in modes:
                out.write(f'if(n=={n}) order.push_back({{"native","{key}"}});\n')
