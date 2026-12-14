"""Combine two row-count domains when all three weight formats agree."""
from .lowering import SwiGLU, validate

def dispatch(name, one, many):
    dims=(one["width"],one["hidden"])
    meta={}
    validate(SwiGLU(name,*dims),meta)
    if one.get("rows")!=1 or many.get("rows") is not None:
        raise ValueError("Expected one specialized and one general implementation")
    keys=("width","hidden","target","os","dtype","prepare","prepare_down",
          "weight_floats","down_weight_floats")
    if any(one.get(k)!=many.get(k) for k in keys) or not one.get("prepare_down"):
        raise ValueError("The two implementations must share all packed weights")
    meta.update({k:many[k] for k in keys}, projection="switch",
                x_stride=max(one.get("x_stride",0),many.get("x_stride",0)),
                stages=["graph","weight_compatibility","dispatch","cpp"],
                one=one["name"],many=many["name"])
    args="m,x,g,u,b,combined,y,work"
    body=(f'static void kernel_{name}(ARGS) {{\n'
          f'    if(m==1)kernel_{one["name"]}({args});\n'
          f'    else kernel_{many["name"]}({args});\n}}\n')
    return body,meta
