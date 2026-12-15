"""Native attention replay for one shared KV group on M4."""
import ctypes as ct
from pathlib import Path
from time import perf_counter_ns as now

import torch
from folda.intervals import cover, schedule, visible, peak, pipeline_cover


lib = ct.CDLL(str(Path("bridge.dylib").resolve()))
lib.run.restype = None
lib.run.argtypes = [ct.c_int]*7+[ct.c_void_p]*9
OPS = ["score","softmax","join","value"]


class Native:
    fn = lib.run

    def __init__(self, q, k, v, spans, block, workers, cost):
        start = now()
        budget = max(t.area for t in cover(spans,len(k),block))
        tiles = pipeline_cover(spans,len(k),q.size(1),block,budget,cost)
        events = [(OPS.index(op),i,slot) for op,i,slot in schedule(tiles, True)]
        rows,d = q.shape
        s = len(k)
        slots = 1+max(e[2] for e in events)
        extent = peak(tiles)
        tmp = max(((t.rows+15)//16*16)*max(d,t.hi-t.lo) for t in tiles)
        size = 2*s*d+tmp+extent+workers*s+rows
        assert size < 2**31 and s*d < 2**31 and rows*d < 2**31
        plans = [spans, [list(vars(t).values()) for t in tiles], events]
        self.tables = [torch.tensor(p, dtype=torch.int32) for p in plans]
        self.meta = dict(sme=True, workers=workers, slots=slots, score_bytes=extent*4, work_bytes=size*4,
                         cells=sum(t.area for t in tiles), tiles=plans[1], events=events,
                         plan_ns=now()-start)
        self.buf = torch.full((size+32,), float("nan"))
        self.out = torch.full((rows+1,d), float("nan"))
        self.inputs = (q,k,v)
        self.args = (1,s,d,workers,len(events),extent,tmp,
                     *(x.data_ptr() for x in self.tables+[q,k,v,self.out,self.buf]))

    def __call__(self):
        self.fn(*self.args, None)
        return self.out[:-1]
