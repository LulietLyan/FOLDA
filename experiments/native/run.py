"""FP32 complete calls. Select from independent pilots before timing fresh rounds."""
import hashlib
import json
import random
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

from check import N,B,np,ptr,check,tasks,pin
from time import process_time_ns

ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/"compiler/folda"))
from dense import calibrate

SEED = 17629
SHAPES = [(1024,1024,1024),(128,4096,2560),(512,4096,2560),(2048,2048,2048)]


def samples(rng,shape):
    bits = rng.integers(-(1<<23),1<<23,shape,dtype=np.int32)
    return bits.astype("f")*np.float32(2.**-22)


def digest(*xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def report(key,row):
    print(key,row.get("choice"),{k:round(median(t[3:])/1e6,3) for k,t in row["times"].items()})
    Path("dense",key+".json").write_text(json.dumps(row,allow_nan=False,separators=(",",":")))


def trials(methods,count,rng):
    keys = list(methods)
    results = {key:[] for key in keys}
    for _ in range(count):
        rng.shuffle(keys)
        for key in keys:
            fn = methods[key]
            start = now()
            status = fn()
            results[key].append(now()-start)
            assert status>=0,key
    return results


def verify(methods,y,refs):
    data = {}
    for name,fn in methods.items():
        y.fill(np.nan)
        assert fn()>=0
        data[name] = [float(np.max(np.abs(y-t))) for t in refs]
    return data


def dense(m,n,k,lanes):
    rng = np.random.default_rng(SEED)
    order = random.Random(SEED+m+n+k)
    x = samples(rng,(m,k))
    b = samples(rng,(k,n))/np.float32(k**0.5)
    out = np.empty((m,n),"f")
    refs = (x@b, x.astype("d")@b.astype("d"))
    a,r,c = map(ptr,(x,b,out))
    start = now()
    h = N.folda_pack(m,n,k,0,r,n)
    pack = now()-start
    assert h
    w = max(8,2*lanes)
    mr,nr = (m+w-1)//w,(n+w-1)//w
    def bind(desc):
        def method(p,s,axis,cut):
            return lambda:N.folda_execute(h,0,a,k,c,n,1,0,p,s,axis,cut)
        return {key:method(*v) for key,v in desc.items()}
    start = now()
    choice,desc,pilot = calibrate(mr,nr,4,bool(lanes),lambda d:trials(bind(d),4,order))
    prep = now()-start
    methods = bind(desc)
    assert B.threads(4)
    methods["blas4"] = lambda:B.control(m,n,k,a,r,c)
    pre = verify(methods,out,refs)
    utilization = {}
    for key in ("cpu1","cpu4","sme4","mix1m","blas4"):
        if key not in methods:
            continue
        stamp,cpu = now(),process_time_ns()
        for _ in range(3):
            assert methods[key]()>=0
        utilization[key] = (process_time_ns()-cpu)/(now()-stamp)
    print("CPU/wall",utilization)
    times = trials(methods,3+9,order)
    post = verify(methods,out,refs)
    N.folda_free(h)
    assert B.threads(1)
    single = dict(blas1=methods["blas4"],dynamic=lambda:N.folda_mm(m,n,k,0,0,a,k,r,n,c,n,1,0,-1))
    single["stripes_m"] = lambda:B.stripes(m,n,k,a,r,c,0)
    single["stripes_n"] = lambda:B.stripes(m,n,k,a,r,c,1)
    for key in ("stripes_m","stripes_n"):
        stamp,cpu = now(),process_time_ns()
        for _ in range(3):
            assert single[key]()>=0
        utilization[key] = (process_time_ns()-cpu)/(now()-stamp)
    pre.update(verify(single,out,refs))
    times.update(trials(single,3+9,order))
    post.update(verify(single,out,refs))
    assert B.threads(4)
    return dict(shape=[m,n,k],seed=SEED,digest=digest(x,b),pack=pack,pilot=pilot,
                prepare=prep,utilization=utilization,desc=desc,choice=choice,scratch=4*(mr+nr)*w*k,
                times=times,pre=pre,post=post)


def operators(t,merge=False):
    n,width,d = t["shape"][:3]
    rms = len(t["shape"])==3
    if rms:
        gen = np.random.default_rng(SEED)
        x = samples(gen,(n,width))
        scale = gen.random(width,dtype="f")+np.float32(0.5)
        b = samples(gen,(width,d*3))/np.float32(width**0.5)
        inputs = (x,scale,b)
        def reference(dtype):
            z = x.astype(dtype)
            return (z/np.sqrt((z*z).mean(1,keepdims=True)+1e-6)*scale)@b.astype(dtype)
        refs = [reference(tp) for tp in ("f","d")]
    else:
        directory = ROOT/"experiments/pipeline/inputs"
        q,k,v,y = (np.fromfile(directory/f"{n}-0-{key}.bin","f").reshape(-1,128) for key in "qkvy")
        inputs = (q,k,v)
        ranges = np.zeros((4*n,2),"i")
        ranges[:,1] = np.arange(4*n)//4+1
        refs = [y]
        for tp in ("f","d"):
            z = q.astype(tp)@k.astype(tp).T/np.dtype(tp).type(128**0.5)
            z[np.arange(n)[None,:]>=ranges[:,1:]] = -np.inf
            z = np.exp(z-z.max(1,keepdims=True))
            refs.append((z/z.sum(1,keepdims=True))@v.astype(tp))
    out = np.empty_like(refs[0])
    arena = np.empty(max(p["extent"] for p in t["plans"].values())//4,"f")
    scales = np.empty(4*n,"f")
    addresses = list(map(ptr,(*inputs,out,arena)))
    methods,storage,queues = {},[],[]
    preparation = {}
    if merge:
        assert rms
        import ctypes as ct
        i,p = ct.c_int,ct.c_void_p
        N.project_packed.argtypes = [p]+[i]*4+[p]*6
        start = now()
        packed = N.folda_pack(n,d*3,width,0,ptr(b),3*d)
        preparation["pack_ns"] = now()-start
        preparation["packed_bytes"] = 4*(n+3*d)*width
        assert packed
    assert B.threads(1)
    for name,lib in (("native",N),("blas",B)):
        before = tasks()
        handle = lib.create_queue(8)
        pin(tasks()-before)
        queues.append((lib,handle))
        for kind in ("sync128","joint"):
            p = t["plans"][kind]
            steps,tiles = (np.array(p[k],"i") for k in ("steps","tiles"))
            storage.extend([steps,tiles])
            worker = handle if kind=="joint" else None
            args = [worker,int(bool(worker)),0]
            if rms:
                fn = lib.project
                args.extend([width,d,3,len(steps),ptr(steps),*addresses])
            else:
                fn = lib.attention
                args.extend([128,len(steps),ptr(steps),ptr(tiles),ptr(ranges),*addresses,ptr(scales)])
            methods[name+"_"+kind] = lambda f=fn,a=args:f(*a)
            if merge:
                merged = np.ascontiguousarray(steps[steps[:,0]<=0])
                storage.append(merged)
                args = [worker,int(bool(worker)),0,width,3*d,1,len(merged),ptr(merged),*addresses]
                methods[name+"_merged_"+kind] = lambda f=fn,a=args:f(*a)
                if name=="native":
                    call = [worker,int(bool(worker)),width,3*d,len(merged),ptr(merged),
                            ptr(x),ptr(scale),packed,ptr(out),ptr(arena)]
                    methods["packed_"+kind] = lambda a=call:N.project_packed(*a)
    pre = verify(methods,out,refs)
    times = trials(methods,3+25,random.Random(SEED+n))
    post = verify(methods,out,refs)
    for lib,queue in queues:
        lib.destroy_queue(queue)
    if merge:
        N.folda_free(packed)
    return dict(times=times,pre=pre,post=post,digest=digest(*inputs),shape=t["shape"],seed=SEED,**preparation)


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    meta = check()
    meta["numpy"] = np.__version__
    Path("dense/meta.json").write_text(json.dumps(meta))
    cases = json.loads(Path(__file__).with_name("schedules.json").read_bytes())["tests"]
    report("readers",operators(cases[-1],merge=True))
    if sys.argv[1:]==["--readers"]:
        raise SystemExit(0)
    for case in cases:
        report("op"+str(case["shape"][0]),operators(case))
    for m,n,k in SHAPES:
        report("mm"+str(m),dense(m,n,k,meta["lanes"]))
