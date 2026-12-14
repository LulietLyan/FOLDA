"""Static FP32 inference. Discover a projection's single-use consumer chain in FX.

Preparation assumes immutable parameters. Only feature-axis reductions with
keepdim=True can turn the projection into a scalar per row. Eager execution
of the residual graph preserves operations outside this region.
"""
import builtins
import copy
from dataclasses import dataclass
import math
import operator


@dataclass
class Region:
    start: object
    end: object
    weight: object
    bias: object
    terms: list
    reduction: str = ""

    def describe(self):
        return dict(start=self.start.name, end=self.end.name, reduction=self.reduction,
                    terms=[(op, "vector" if hasattr(v,"shape") else v) for op,v in self.terms],
                    bias=self.bias is not None)


def parameter(gm,node):
    if getattr(node,"op",None) == "get_attr":
        return gm.get_parameter(node.target)
    return None


def discover(gm):
    import torch
    from torch import nn
    if gm.training:
        raise ValueError("requires eval mode")
    for node in gm.graph.nodes:
        if node.op == "call_module":
            fc = gm.get_submodule(node.target)
            if type(fc) is nn.Linear and len(node.args)==1:
                return extend(gm, Region(node,node,fc.weight,fc.bias,[]))
        if node.op=="call_function" and node.target is torch.matmul and len(node.args)==2 and not node.kwargs:
            t = node.args[1]
            if (getattr(t,"op",None)=="call_function" and t.target is builtins.getattr
                and t.args[1]=="T" and t.args[0].op=="get_attr"):
                weight = parameter(gm,t.args[0])
                if weight.ndim==2:
                    return extend(gm, Region(node,node,weight,None,[]))
    return None


def extend(gm, region):
    import torch
    from torch import nn
    affine = True
    n = region.weight.shape[0]
    binary = {operator.add:"+",operator.sub:"-",operator.mul:"*",operator.truediv:"/"}
    while len(region.end.users)==1:
        cur = region.end
        user = next(iter(cur.users))
        if not user.args or user.args[0] is not cur:
            break
        op = user.target
        if user.op=="call_function" and op in (torch.sum,torch.mean):
            if (affine and len(user.args)==1 and user.kwargs.get("dim") in (1,-1)
                and user.kwargs.get("keepdim") is True and set(user.kwargs)=={"dim","keepdim"}):
                region.reduction = "sum" if op is torch.sum else "mean"
                region.end = user
            break
        if user.kwargs:
            break
        if user.op=="call_function" and op in binary and len(user.args)==2:
            v = user.args[1]
            if v is cur and op is operator.add:
                v,op = 2.,operator.mul
            if type(v) in (float,int):
                if not math.isfinite(v) or (op is operator.truediv and v==0):
                    break
                v = float(v)
            elif getattr(v,"op",None)=="get_attr" and op is not operator.truediv:
                v = parameter(gm,v)
                if v.shape!=(n,) or v.dtype!=torch.float32 or not v.is_contiguous() or v.device.type!="cpu":
                    break
            else:
                break
            region.terms.append((binary[op],v))
        elif user.op=="call_function" and op is torch.relu:
            region.terms.append(("relu",None))
            affine = False
        elif user.op=="call_module":
            act = gm.get_submodule(op)
            if type(act) is nn.LeakyReLU and not act.inplace:
                region.terms.append(("leaky",float(act.negative_slope)))
            elif type(act) is nn.Hardtanh and not act.inplace:
                region.terms.append(("clip",(float(act.min_val),float(act.max_val))))
            else:
                break
            affine = False
        else:
            break
        region.end = user
    return region


def replace(gm, region, kernel):
    """Retain every consumer after the new value, including uses of the original X."""
    from torch.fx import GraphModule
    g = copy.deepcopy(gm.graph)
    by_name = {x.name:x for x in g.nodes}
    start,end = by_name[region.start.name],by_name[region.end.name]
    out = GraphModule(gm,g)
    if hasattr(out,"folda_region"):
        raise ValueError("reserved name")
    out.add_module("folda_region",kernel)
    with g.inserting_before(start):
        node = g.call_module("folda_region",(start.args[0],))
    end.replace_all_uses_with(node)
    g.eliminate_dead_code()
    g.lint()
    out.recompile()
    return out.eval()


def emit(region):
    """Generate a vector epilogue or a reduced, double-accumulating projection."""
    vectors = []
    if region.reduction:
        return '#include "folda/contract.h"\n', vectors
    steps = []
    if region.bias is not None:
        steps.append("v=vaddq_f32(v,vld1q_f32(b+j));")
    for op,val in region.terms:
        if op=="relu":
            steps.append("v=vmaxq_f32(v,vdupq_n_f32(0));")
        elif op=="leaky":
            steps.append(f"v=vbslq_f32(vcgtq_f32(v,vdupq_n_f32(0)),v,vmulq_n_f32(v,{val}f));")
        elif op=="clip":
            lo,hi=val
            steps.append(f"v=vminq_f32(vmaxq_f32(v,vdupq_n_f32({lo}f)),vdupq_n_f32({hi}f));")
        else:
            if hasattr(val,"shape"):
                arg=f"vld1q_f32(vec[{len(vectors)}]+j)"
                vectors.append(val)
            else:
                arg=f"vdupq_n_f32({val}f)"
            fn={"+":"vaddq_f32","-":"vsubq_f32","*":"vmulq_f32","/":"vdivq_f32"}[op]
            steps.append(f"v={fn}(v,{arg});")
    return '''
struct Job {
    int m,n;
    float *y,*b,**vec;
    static void run(void* data,size_t task){
        auto [m,n,y,b,vec]=*static_cast<Job*>(data);
        for(int i=m*task/4;i<int(m*(task+1)/4);i++){
            auto row=y+i*n;
            for(int j=0;j<n;j+=4){
                auto v=vld1q_f32(row+j);
                '''+'\n                '.join(steps)+'''
                vst1q_f32(row+j,v);
            }
        }
    }
};
extern "C" void prepare(int n,int k,float* w,float* p){
    if(svcntsw()!=16||n%64||k%64)std::abort();
    pack32(n,k,w,p);
}
extern "C" void compute(int sme,int m,int n,int k,float* x,float* w,float* b,float** vec,float* y,float* tmp){
    if(n%4)std::abort();
    if(sme)blocked<256,0,true>(m,k,n,x,w,y,tmp);
    else cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1,x,k,w,k,0,y,n);
    Job job{m,n,y,b,vec};
    dispatch_apply_f(4,DISPATCH_APPLY_AUTO,&job,Job::run);
}
''', vectors
