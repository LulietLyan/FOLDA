"""Single-token SwiGLU. Partition disjoint outputs, never split a dot product."""
from dataclasses import dataclass
from .lowering import SwiGLU


@dataclass(frozen=True)
class VectorSchedule:
    op: SwiGLU
    kernel: str
    tasks: int
    fuse_gate: bool
    panel: bool


def schedule_vector(op, meta, opts):
    d, r = op.width, op.hidden
    unit = 64 if opts.vector == "tile" else 4
    if min(d, r) < opts.tasks*unit:
        raise ValueError("Not enough complete output blocks for the requested tasks")
    meta.update(projection="gemv", rows=1, vector=opts.vector, panel=opts.panel,
                tasks=opts.tasks, fuse_gate=opts.fuse_gate, options_hash=opts.hash())
    if opts.panel:
        meta.update(prepare=f"prepare_panel<{d},{r},64,false>", weight_floats=2*d*r,
                    prepare_down=f"prepare_down<{d},{r}>", down_weight_floats=d*r)
    return VectorSchedule(op, opts.vector, opts.tasks, opts.fuse_gate, opts.panel)


def emit_vector(plan, meta):
    d, r = plan.op.width, plan.op.hidden
    code = ['#include "arm_cpu/decode.h"']
    if plan.panel:
        code.append('#include "arm_cpu/sme.h"')
    code.extend([f"static void kernel_{plan.op.name}(ARGS) {{",
                 "    if(m!=1)__builtin_trap();",
                 f"    constexpr int D={d}, R={r};"])
    if plan.kernel == "blas":
        code.extend(["    folda::gemv(D,R,x,g,work);",
                     "    folda::gemv(D,R,x,u,work+R);",
                     "    gate_rows(1,R,work,work+R,R,work+2*R);",
                     "    folda::gemv(R,D,work,b,y);"])
    else:
        conf = f"{plan.tasks},{str(plan.kernel=='tile').lower()},{str(plan.panel).lower()}"
        g, u = ("combined","combined+D*R") if plan.panel else ("g","u")
        if plan.fuse_gate:
            code.append(f"    folda::gated<D,R,{conf}>(x,{g},{u},work);")
        else:
            code.extend([f"    folda::project<D,R,{conf}>(x,{g},work);",
                         f"    folda::project<D,R,{conf}>(x,{u},work+R);",
                         "    gate_rows(1,R,work,work+R,R,work+2*R);"])
        code.append(f"    folda::project<R,D,{conf}>(work,b,y);")
    return "\n".join(code+["}"])+"\n"
