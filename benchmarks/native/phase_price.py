"""Calibrate on one captured group before a fresh, independent llama run."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from phase_group import run,ROOT
from inject import emit
sys.path.insert(0,str(ROOT/"compiler/folda"))
from group_schedule import select,candidates


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    library = ROOT/"build/bin/libllama.dylib"
    lib = ct.CDLL(str(library))
    source = ROOT/"benchmarks/native/schedules.json"
    tests = json.loads(source.read_bytes())["tests"]
    policy = dict(source=sha256(source.read_bytes()).hexdigest(),backend="native",
                  groups=8,workers=4,choices={})
    data = dict(binary=sha256(library.read_bytes()).hexdigest(),records=[])
    for test in tests:
        if len(test["shape"])!=5:
            continue
        before = perf_counter_ns()
        record = run(test,lib,pricing=True)
        priced = perf_counter_ns()
        menu = list(candidates(test,record))
        layer = select(menu,8,4)
        single = select(menu,1,4)
        end = perf_counter_ns()
        record.update(layer=layer,single=single,calibration_ns=priced-before,solve_ns=end-priced)
        policy["choices"][str(record["n"])] = layer["choice"]
        data["records"].append(record)
        print(record["n"],single["choice"],layer["choice"],layer["costs"],flush=True)
    for name,result in (("prices",data),("policy",policy)):
        with Path("selection",name+".json").open("x") as f:
            json.dump(result,f,allow_nan=False,separators=(",",":"))
    Path("llama-src/src/schedules.inc").write_text(emit(source,policy))
