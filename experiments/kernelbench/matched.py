"""Same contracted contribution regions and weights, direct Accelerate reference."""
import json
import os
import random
from pathlib import Path
from statistics import median
import torch
from bench import load,raw,timed
from native import build
from folda.spatial import compile_spatial,discover
from folda.consumer import replace


def emit(x, kernel, boxes):
    c,r,n=kernel.table.shape
    dim=x.ndim-2
    d,h,w=(1,)*(3-dim)+tuple(x.shape[2:])
    steps=[]
    for k,box in enumerate(boxes):
        (z,t),(y,b),(a,e)=[(0,1)]*(3-dim)+[u[:2] for u in box]
        if a==0 and e==w and y==0 and b==h:
            step=f"reduce(src+{z*h*w},{(t-z)*h*w})"
        else:
            step=f"0.; for(int z={z};z<{t};z++)for(int i={y};i<{b};i++) out[{k}]+=reduce(src+(z*{h}+i)*{w}+{a},{e-a})"
        steps.append(f"out[{k}]={step};")
    return """
static double reduce(const float* x,int count){
    double buf[2048],s=0.;
    for(int i=0;i<count;i+=2048){
        int q=std::min(count-i,2048);
        double v;
        vDSP_vspdp(x+i,1,buf,1,q);
        vDSP_sveD(buf,1,&v,q);
        s+=v;
    }
    return s;
}
constexpr int C=%d,R=%d,N=%d,S=%d;
struct Job{
    float* x;
    double* a;
    static void partial(void* ctx,size_t i){
        auto& job=*static_cast<Job*>(ctx);
        for(int c=0;c<C;c++){
            auto src=job.x+(i*C+c)*S;
            auto out=job.a+(i*C+c)*R;
            %s
        }
    }
};
extern "C" void spatial(int m,float* x,double* w,double* b,float* y,double* a,double* t){
    Job job{x,a};
    dispatch_apply_f(m,DISPATCH_APPLY_AUTO,&job,Job::partial);
    for(int i=0;i<m;i++)std::copy_n(b,N,t+i*N);
    cblas_dgemm(CblasRowMajor,CblasNoTrans,CblasNoTrans,m,N,C*R,1,a,C*R,w,N,1,t,N);
    vDSP_vdpsp(t,1,y,1,m*N);
}
"""%(c,r,n,d*h*w,"\n".join(steps))


def run(row,seed):
    i=row["id"]
    dest=raw/f"matched-{i}-{seed}.json"
    if dest.exists():
        return
    model,(x,)=load(row,seed)
    graph=torch.fx.symbolic_trace(model)
    match=discover(graph)
    net,mod,meta=compile_spatial(graph,match,x,build)
    mod.prepare()
    lib=build(f"accel_{i}",emit(x,mod,meta["boxes"]),dict(spatial=(1,6)))
    m=x.size(0)
    c,r,n=mod.table.shape
    class Lib(torch.nn.Module):
        def forward(self,x):
            a=torch.empty((m,c*r),dtype=torch.double)
            t=torch.empty((m,n),dtype=torch.double)
            y=torch.empty((m,n)+(1,)*(x.ndim-2))
            lib.spatial(m,*(u.data_ptr() for u in (x,mod.table,mod.bias,y,a,t)))
            return y
    ref=replace(graph,match[0],Lib())
    rng=random.Random(seed+i)
    methods=dict(accelerate=ref,native=net)
    runs=[]
    order=list(methods)
    err=[]
    for rnum in range(-3,5):
        rng.shuffle(order)
        trial={}
        outputs={}
        for name in order:
            outputs[name],trial[name]=timed(lambda:methods[name](x))
        err.append((outputs["native"]-outputs["accelerate"]).abs().max().item())
        assert err[-1]<1e-4
        runs.append(trial)
        if rnum==-2:
            # Change the input after preparation to test parameter reuse.
            x.uniform_(-1,1)
        if rnum==-1:
            x.uniform_(0,1)
    dest.with_suffix(".tmp").write_text(json.dumps(dict(id=i,seed=seed,pid=os.getpid(),errors=err,rounds=runs),indent=2))
    dest.with_suffix(".tmp").replace(dest)
    print(seed,i,[median(t[k] for t in runs[3:])/1e6 for k in methods],max(err),flush=True)


def main(level,seed):
    assert level=="2"
    rows=json.loads(Path("catalog.json").read_text())["levels"][level]
    selected=[r for r in rows if r["id"] in (42,44,77)]
    random.Random(seed).shuffle(selected)
    for row in selected:
        run(row,seed)
