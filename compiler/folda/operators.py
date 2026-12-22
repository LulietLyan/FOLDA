"""Lower operator plans to native C++ template instantiations."""
from dataclasses import dataclass,asdict
import json
import re


@dataclass(frozen=True)
class Operator:
    op: str
    name: str
    backend: str
    fuse: bool = False
    block: int = 0
    late: bool = False
    partition: str = "serial"


def lower(spec):
    if not isinstance(spec.name,str) or not re.fullmatch('[a-z][a-z0-9_]*',spec.name):
        raise ValueError("Invalid operator name")
    if type(spec.fuse)!=bool or type(spec.late)!=bool or type(spec.block)!=int:
        raise ValueError("Invalid transformation options")
    partitions=("serial","contiguous","pairs")
    if spec.partition not in partitions or (spec.partition!="serial" and spec.op!="causal"):
        raise ValueError("Invalid softmax partition")
    backend=spec.backend
    library=backend in ("accelerate","mpgemm","maxmul")
    mm="mm_"+backend if library else "nullptr"
    flag=lambda value: str(value).lower()
    if spec.op in ("gemm","rms_linear"):
        rms=spec.op=="rms_linear"
        if backend=="self":
            if spec.late or spec.block or spec.fuse:
                raise ValueError("Incompatible self-hosted linear plan")
            return f"linear<Plan::self,{flag(rms)},{flag(spec.fuse)}>"
        if not library and backend not in ("raw","packed","once"):
            raise ValueError("Unknown linear kernel")
        if spec.late or spec.block or (spec.fuse and (library or not rms)):
            raise ValueError("Incompatible linear plan")
        plan="library" if library else backend
        return f"linear<Plan::{plan},{flag(rms)},{flag(spec.fuse)},{mm}>"
    if spec.op!="causal" or spec.fuse or (not library and backend not in ("sme","self")):
        raise ValueError("Invalid attention plan")
    if spec.block<0 or spec.block%64 or spec.block>65536:
        raise ValueError("Expected a nonnegative multiple of 64")
    if backend=="self":
        return f'attention<{spec.block},{flag(spec.late)},nullptr,false,{partitions.index(spec.partition)}>'
    return f'attention<{spec.block},{flag(spec.late)},{mm},{flag(backend=="accelerate")},{partitions.index(spec.partition)}>'


def generate(graph,out):
    specs=[Operator(**row) for row in graph["operators"]]
    if not specs or len(set((s.op,s.name) for s in specs))!=len(specs):
        raise ValueError("Expected unique operator variants")
    code=['#include "folda/matrix.h"']
    if any(s.op=="causal" for s in specs):
        code.append('#include "folda/attention.h"')
    code.extend(["using namespace folda;","static const Variant variants[]={"])
    meta=[]
    for s in specs:
        native=lower(s)
        code.append(f'    {{"{s.op}","{s.name}",{native}}},')
        meta.append(dict(**asdict(s),kernel=native))
    out.mkdir(exist_ok=True,parents=True)
    (out/"functions.inc").write_text("\n".join(code+["};"])+"\n")
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n")
