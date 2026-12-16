"""Force an unsafe order to exercise the native cache-hit gate on hardware."""
import sys
import torch

from heads import Multi,create,errors,references
from folda.head_joint import HeadSearch,HeadCache,compile_heads


def check(library):
    w = torch.zeros(3,8,64)
    w[:2,:,0],w[0,:,1] = 1,2.**-24
    w[2] = (w[0]-w[1])*4096
    x = torch.ones(32,64)
    gm = torch.fx.symbolic_trace(Multi(w,torch.zeros(3,8)).eval()).eval()
    cache = HeadCache()
    search = HeadSearch(gm,x,library,lazy=True)
    # Deliberately inject compressed candidates first. This is a safety
    # test only. Never use this order for performance measurements.
    cache.remember(search.signature(library),tuple(search.meta["schedules"]))
    fn,meta = compile_heads(gm,x,x,library,cache=cache)
    assert meta["cache_hit"] and meta["selected"]=="3.cpu1"
    assert meta["rejected"]=={"2.cpu1":[2**-12]*2,"2.sme1":[2**-12]*2}
    assert max(errors(fn,x,references(gm,x)))<1e-4
    print("forced rejections",meta["rejected"],"selected",meta["selected"])
    cache = HeadCache()
    for name,seed,hit in (("boundary",19417,False),("boundary",19447,True),("near",19447,False)):
        model,pilot,gate,test,_ = create(name,seed)
        out,status = compile_heads(model,pilot,gate,library,cache=cache,frontier=True)
        assert status["cache_hit"]==hit and out is not model
        assert max(errors(out,test,references(model,test)))<1e-4
        print(name,seed,status["rank"],hit)


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    torch.set_num_threads(1)
    with torch.inference_mode():
        check(sys.argv[1])
