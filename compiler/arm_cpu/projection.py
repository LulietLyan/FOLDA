"""Lower the two SwiGLU inputs to explicit SME tiles or padded BLAS views."""
from dataclasses import dataclass
from .lowering import SwiGLU


@dataclass(frozen=True)
class Projection:
    op: SwiGLU
    kind: str
    down: str
    columns: int
    branches: int
    packed: bool
    loop: str
    pad: int
    handoff: str


def plan(op, meta, opts):
    d, r = op.width, op.hidden
    kind = opts.projection
    pair = kind == "paired"
    cols = 64 if kind == "sme64" else 32
    branches = 2 if pair else 1
    fmt, size = "nullptr", 0
    if opts.pad:
        joined = kind == "joined"
        fmt = ("prepare_join" if joined else "prepare_split") + f"<{d},{r},{opts.pad}>"
        size = d * (2*r + (1 if joined else 2)*opts.pad)
        if size >= 2**31:
            raise ValueError("Padded weights exceed the index range")
        cols, branches = (2*r if joined else r), 1
    else:
        if opts.panel:
            fmt = f"prepare_panel<{d},{r},{cols*branches},{str(pair).lower()}>"
            size = 2*d*r
        meta.update(svl_fp32=16, za_tiles=cols*branches//16, loop=opts.loop,
                    panel=opts.panel, x_stride=d, x_passes=2*r//(cols*branches))
    down = opts.library
    if opts.handoff != "library":
        down = "sme64"
        meta.update(prepare_down=f"prepare_down<{d},{r}>", handoff=opts.handoff,
                    down_weight_floats=d*r)
    meta.update(projection=kind, library=down, pad=opts.pad, prepare=fmt,
                weight_floats=size, options_hash=opts.hash())
    return Projection(op, kind, down, cols, branches, opts.panel, opts.loop, opts.pad, opts.handoff)


def tile(p, branch):
    """Assign one ZA tile per 16 columns and generate each distinct load once."""
    direct = p.handoff in ("vertical","reverse")
    n = p.columns//16
    tiles = n*p.branches
    loops = [f"for(int j=0;j<R;j+={p.columns})", "for(int i=0;i<m;i+=16)"]
    if p.loop == "rows":
        loops.reverse()
    lines = [*loops, "{", "    svzero_za();", "    #pragma clang loop unroll_count(2)",
             "    for(int h=0;h<D;h+=4){",
             "        auto xv=svld1_f32_x4(pn,px+i*D+h*16);"]
    if p.packed:
        addr = "combined" if branch == 0 else "combined+D*R"
        loads = [(tiles, f"{addr}+j*D*{p.branches}+k*{16*tiles}")]
    else:
        loads = [(n, f"{w}+k*R+j") for w in ("g","u")[branch:branch+p.branches]]
    for step in range(4):
        lines.extend(["        {", f"            int k=h+{step};",
                      f"            auto a=svget4_f32(xv,{step});"])
        first = 0
        for group, (count, addr) in enumerate(loads):
            lines.append(f"            auto v{group}=svld1_f32_x{count}(pn,{addr});")
            for col in range(count):
                weight = f"svget{count}_f32(v{group},{col})"
                args = f"{weight},a" if p.handoff=="reverse" else f"a,{weight}"
                lines.append(f"            svmopa_za32_f32_m({first+col},pg,pg,{args});")
            first += count
        lines.append("        }")
    bound = "r<16" if direct else "r<16 && i+r<m"
    lines.extend(["    }", f"    for(int r=0;{bound};r++){{"])
    for t in range(tiles):
        offset = "m*R+" if branch+t//n else ""
        axis = "ver" if p.handoff=="vertical" else "hor"
        addr = f"i*R+(j+{t%n*16}+r)*16" if direct else f"(i+r)*R+j+{t%n*16}"
        lines.append(f"        svst1_{axis}_za32({t},r,pg,work+{offset}{addr});")
    lines.extend(["    }", "}"])
    return "\n".join("    "+s for s in lines)


def emit(p, meta):
    op = p.op
    dims = f"    constexpr int D={op.width}, R={op.hidden};"
    code = [f'// {meta["options_hash"]}']
    direct = p.handoff in ("vertical","reverse")
    if not p.pad:
        code.extend(['#include "arm_cpu/sme.h"',
                     '__arm_new("za") __arm_locally_streaming __attribute__((noinline))',
                     f'static void project_{op.name}(ARGS) {{', dims,
                     '    auto pg=svptrue_b32(); auto pn=svptrue_c32();',
                     '    const int valid=m;'])
        if direct:
            code.append("    m=(m+15)/16*16;")
        code.extend(['    float* px=work+2*m*R+2*R;', '    pack_input<D>(valid,x,px);'])
        code.extend(tile(p, b) for b in range(0, 2, p.branches))
        code.append("}")
    code.extend([f"static void kernel_{op.name}(ARGS) {{", dims])
    if p.pad:
        n, ld = p.columns, p.columns+p.pad
        for i in range(2*op.hidden//n):
            code.append(f"    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,"
                        f"m,{n},D,1,x,D,combined+{i*ld}*D,{ld},0,work+{i*n}*m,{n});")
    else:
        code.extend(["    if(svcntsw()!=16)__builtin_trap();",
                     f"    project_{op.name}(m,x,g,u,b,combined,y,work);"])
    if p.handoff == "library":
        view = "work+R,2*R" if p.kind=="joined" else "work+m*R,R"
        code.extend([f"    gate_rows(m,R,work,{view},work+2*m*R);",
                     f"    mm_{p.down}(m,R,D,work,b,y);"])
    else:
        rows = "(m+15)/16*16" if direct else "m"
        code.extend([f"    const int rows={rows};",
                     "    gate_rows(rows,R,work,work+rows*R,R,work+2*rows*R);",
                     f"    down64<D,R,{str(direct).lower()}>(m,work,b,y);"])
    code.append("}")
    return "\n".join(code)+"\n"
