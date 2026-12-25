import json
import os
import random
from statistics import median
import torch
from bench import timed,raw
from native import build

plans = [(1024,0,False),(128,0,False),(256,0,False),(1024,1024,False),(1024,512,False),
         (1024,0,True),(128,0,True),(256,0,True),(1024,512,True),(1024,1024,True),(1024,2048,True)]
source = """
extern "C" void pack(int sq,int n,int k,float* w,float* p){
    if(svcntsw()!=16||n%64||k%64)std::abort();
    if(sq)pack32(n,k,w,p);else keys64(n,k,w,p);
}
extern "C" void run(int op,int m,int n,int k,float* x,float* w,float* y,float* a){
    switch(op){
    case -2:cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,n,k,1,x,k,w,k,0,y,n);break;
    case -1:product<true>(m,k,n,k,x,w,y,a);break;
""" + "".join(f"case {i}:blocked<{m},{k},{str(s).lower()}>(m,k,n,x,w,y,a);break;\n"
              for i,(m,k,s) in enumerate(plans)) + "} }\n"


def main(stage):
    lib = build("probe", source, dict(pack=(3,2),run=(4,4)))
    seed = int(os.environ.get("SEED","53"))
    rng = random.Random(seed)
    torch.manual_seed(seed)
    m,k,n = 1024,8192,8192
    x = torch.rand(m,k)
    fc = torch.nn.Linear(k,n)
    w = fc.weight
    a = torch.empty_like(x)
    panels = [torch.empty_like(w) for _ in range(2)]
    info = dict(seed=seed,pid=os.getpid(),pack=[],results={},rounds=[])
    for sq,p in enumerate(panels):
        _,ns=timed(lambda:lib.pack(sq,n,k,w.data_ptr(),p.data_ptr()))
        info["pack"].append(ns)
        width=32 if sq else 64
        assert torch.equal(p.view(-1,k,width).transpose(1,2),w.view(-1,width,k))

    def calc(i):
        y=torch.empty(m,n)
        mat=w if i==-2 else panels[int(i>=0 and plans[i][2])]
        lib.run(i,m,n,k,x.data_ptr(),mat.data_ptr(),y.data_ptr(),a.data_ptr())
        return y
    with torch.autograd.profiler.profile() as prof:
        fc(x)
        x@w.T
    info["events"]=[e.name for e in prof.function_events]
    truth=x.double()@w.double().T
    ref=x@w.T
    funcs={
           "accelerate":lambda:calc(-2),"v1":lambda:calc(-1)}
    for i,(mm,kc,sq) in enumerate(plans):
        funcs[f"{32 if sq else 16}_{mm}_{kc}"]=lambda i=i:calc(i)
    names=list(funcs)
    rng.shuffle(names)
    for name in names:
        y=funcs[name]()
        bias=fc.bias if name=="linear" else 0
        err64=(y.double()-(truth+bias)).abs().max().item()
        err32=(y-(ref+bias)).abs().max().item()
        assert max(err64,err32)<1e-4
        info["results"][name]=[err64,err32]
    for r in range(-3,5):
        rng.shuffle(names)
        times={name:timed(funcs[name])[1] for name in names}
        info["rounds"].append(times)
    for name in funcs:
        print(name,median(t[name] for t in info["rounds"][3:])/1e6)
    (raw/f"probe-{seed}.json").write_text(json.dumps(info,indent=2)+"\n")
