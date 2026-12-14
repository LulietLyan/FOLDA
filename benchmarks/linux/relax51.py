"""Two explicit TVM Relax graphs for the pinned affine-mean residual workload."""
import os
from pathlib import Path
import torch
import tvm
import tvm_ffi
from tvm import relax as R
from tvm.relax import op


def register(lib):
    @tvm_ffi.register_global_func("bench.sgemm", override=True)
    def product(x,w,y):
        a,b,c=map(torch.from_dlpack,(x,w,y))
        lib.original(a.shape[0],b.shape[0],a.shape[1],a.data_ptr(),b.data_ptr(),c.data_ptr())

    @tvm_ffi.register_global_func("bench.dot", override=True)
    def contract(x,p,y):
        a,b,c=map(torch.from_dlpack,(x,p,y))
        lib.dot(a.shape[0],a.shape[1],a.data_ptr(),b.data_ptr(),c.data_ptr())


def build(x,model,packed,tag):
    # Explicitly supply either the large GEMM or the contracted kernel. The TVM
    # wheel lacks CBLAS; this tests graph scheduling with identical externs.
    m,k=x.shape
    n=model.gemm.out_features
    bb=R.BlockBuilder()
    def var(name,v):
        return R.Var(name,R.TensorStructInfo(list(v.shape),str(v.dtype)[6:]))
    tensors=[x]
    a=var("x",x)
    params=[a]
    def param(name,v):
        tensors.append(v)
        params.append(var(name,v))
        return params[-1]
    if packed is None:
        w=param("w",model.gemm.weight)
        b=param("bias",model.gemm.bias)
        s=param("subtract",model.subtract)
    else:
        p=param("p",packed)
    with bb.function("main",params):
        with bb.dataflow():
            if packed is None:
                z=bb.emit(R.call_dps_packed("bench.sgemm",[a,w],R.TensorStructInfo([m,n],"float32")))
                z=bb.emit(op.add(z,b))
                z=bb.emit(op.subtract(z,s))
                z=bb.emit(op.mean(z,axis=[1],keepdims=True))
            else:
                z=bb.emit(R.call_dps_packed("bench.dot",[a,p],R.TensorStructInfo([m,1],"float32")))
            # Stable logsumexp over one finite value equals that value exactly.
            result=bb.emit_output(op.add(op.nn.gelu(z),a))
        bb.emit_func_output(result)
    mod=bb.get()
    Path(tag+".relax").write_text(mod.script())
    target=tvm.target.Target({"kind":"llvm","mcpu":os.environ["TVM_CPU"]})
    ex=tvm.compile(mod,target=target)
    Path(tag+".vm").write_text(ex.as_text())
    for i,part in enumerate(ex.mod.imports):
        if part.kind=="llvm":
            Path(f"{tag}-{i}.s").write_text(part.inspect_source("asm"))
    vm=R.VirtualMachine(ex,tvm.cpu())
    args=[tvm.runtime.from_dlpack(t.detach()) for t in tensors]
    def call():
        return torch.from_dlpack(vm["main"](*args))
    return call
