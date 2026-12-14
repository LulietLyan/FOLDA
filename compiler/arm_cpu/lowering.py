"""SwiGLU graph validation, projection coalescing and native call emission."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SwiGLU:
    name: str
    width: int
    hidden: int


@dataclass(frozen=True)
class Schedule:
    op: SwiGLU
    projections: tuple
    preparation: str
    library: str


def validate(op, metadata):
    if not isinstance(op, SwiGLU) or not re.fullmatch('[a-z][a-z0-9_]*', op.name):
        raise ValueError("Invalid SwiGLU descriptor")
    d,r=op.width,op.hidden
    if any(type(n) is not int or n<=0 or n%64 for n in (d,r)) or 2*d*r >= 2**31:
        raise ValueError("Expected positive multiples of 64 within the FP32 kernel index range")
    metadata.update(name=op.name,width=d,hidden=r,dtype="float32")
    return op


def schedule(op, metadata, options):
    # The graph has two matmuls with a common input, the same reduction
    # dimension, no bias, and a single paired pointwise user.
    r=op.hidden
    if options.projection == "separate":
        projs=(("g",r,"work"),("u",r,"work+m*R"))
    else:
        projs=(("combined",2*r,"work"),)
    metadata.update(matmuls=len(projs)+1,projection=options.projection,
                    library=options.library,options_hash=options.hash())
    return Schedule(op,projs,options.projection,options.library)


def emit_cpp(plan, metadata):
    """All storage is supplied by the caller. Each function has a static call order."""
    d,r=plan.op.width,plan.op.hidden
    fun='mm_'+plan.library
    lines=[f'// {metadata["options_hash"]}',
           f'static void kernel_{plan.op.name}(ARGS) {{',
           f'    constexpr int D={d}, R={r};']
    if plan.preparation == 'repack':
        lines.append('    join_weights(D,R,g,u,combined);')
    for weight,n,output in plan.projections:
        lines.append(f'    {fun}(m,D,{n},x,{weight},{output});')
    if plan.preparation=='separate':
        lines.append('    gate_rows(m,R,work,work+m*R,R,work+2*m*R);')
    else:
        lines.append('    gate_rows(m,R,work,work+R,2*R,work+2*m*R);')
    lines.extend([f'    {fun}(m,R,D,work,b,y);','}'])
    return '\n'.join(lines)+'\n'
