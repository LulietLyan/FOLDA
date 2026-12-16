"""Joint choice of a demand representation and its physical implementation."""
import ctypes as ct
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from .demand import Statistics, compile_demands
from .demand_groups import Grouped, ReadoutSearch
from .demand_space import partition
from .physical_cost import Kernel, split_bound
from .readout_fixed import Groups
from .readout_tiles import TiledReadouts
from .readout_tuning import validate_graph


def vector_library(path,scalable):
    lib = ct.CDLL(str(Path(path).resolve()))
    if bool(lib.folda_scalable())!=scalable:
        raise ValueError("wrong vector library")
    call = lib.folda_vector
    call.argtypes = [ct.c_int]*5+[ct.c_int64]+[ct.c_void_p]*3+[ct.c_int64,ct.c_void_p]
    call.restype = ct.c_int
    return lib,call


class Engines:
    """Per environment. Tag the CPU pool, BLAS build, affinity and frequency policy."""
    def __init__(self,tag,*,asimd=None,sve=None,streaming=None):
        if not tag:
            raise ValueError("identify the calibration environment")
        self.rules = [Kernel("mm"),Kernel("mv")]
        self.native = {}
        self.binaries = {}
        self.tag = tag
        self.sve_lanes = None
        self.stream_lanes = None
        if (sve or streaming) and not asimd:
            raise ValueError("the baseline library checks OS support before loading optional kernels")
        if asimd:
            lib,fn = vector_library(asimd,False)
            self.register("neon",fn,(1,2),asimd)
            if sve and lib.folda_has_sve():
                vl,fn = vector_library(sve,True)
                self.sve_lanes = vl.folda_vector_lanes
                self.register("sve",fn,(1,2),sve)
            if streaming and lib.folda_has_za64():
                za = ct.CDLL(str(Path(streaming).resolve()))
                self.stream_lanes = za.folda_stream_lanes
                self.lanes = self.stream_lanes()
                za.folda_blocked.argtypes = fn.argtypes
                za.folda_blocked.restype = ct.c_int
                self.register("pack",za.folda_blocked,(2,4,8),streaming,
                              capacity=2*self.lanes,align=4*self.lanes)

    def register(self,prefix,fn,blocks,path,capacity=0,align=1):
        self.binaries[prefix] = sha256(Path(path).read_bytes()).hexdigest()
        for b in blocks:
            name = prefix+str(b)
            self.rules.append(Kernel(name,b,capacity,align,8,align>1))
            self.native[name] = SimpleNamespace(run=fn,modes={name:b})

    def signature(self):
        if self.stream_lanes and self.lanes!=self.stream_lanes():
            raise ValueError("streaming length changed, rebuild engine registry")
        return dict(stream_lanes=self.lanes if self.stream_lanes else None,tag=self.tag,torch=str(torch.__version__),threads=torch.get_num_threads(),
                    sve_lanes=self.sve_lanes() if self.sve_lanes else None,
                    binaries=self.binaries.copy(),kernels=[asdict(r) for r in self.rules])


def operator(module,space,width,mode,engines):
    """Emit exactly the rows of a certified basis, or the entire direct group."""
    q = len(module.keep)
    k = module.packed.size(1)-1
    if width!=q and (not space or width!=space.width):
        raise ValueError("no certificate for requested width")
    if mode in ("mm","mv"):
        kind = (("direct","vectors") if width==q else ("basis","split"))[mode=="mv"]
        view = SimpleNamespace(module=module,options=lambda ids:(kind,),subspace=lambda ids:space)
        return Grouped(view,((tuple(range(q)),kind),)).eval()
    if width==q:
        e = module.packed[:,:k]
        tail = []
    else:
        e = module.packed[list(space.selected),:k]
        tail = [e.new_tensor([float(x) for row in space.decoder for x in row])]
    stride = k
    if mode.startswith("pack"):
        stride = 4*engines.lanes
        e = e.reshape(width,k//stride,stride).transpose(0,1)
    data = torch.cat([module.packed[:,k],e.reshape(-1),*tail])
    if not torch.isfinite(data).all():
        raise ValueError("nonfinite coefficients")
    desc = torch.tensor([[stride,width]],dtype=torch.int32,device="cpu")
    return TiledReadouts(module,(desc,data),engines.native[mode],mode).eval()


class Planner:
    """Solve an additive cost model. Calibrated costs exclude the common FX suffix."""
    def __init__(self,search,x,engines,surface,*,native_only=False):
        search.module._check_input(x)
        if engines.signature()!=surface.signature:
            raise ValueError("calibration environment changed")
        if search.space is None or search.proof!="product":
            raise ValueError("joint planning requires the stored product certificate")
        self.search,self.engines = search,engines
        self.shape = shape = tuple(x.shape)
        def prices(q,w):
            options = surface.prices(*shape,q,w)
            if native_only:
                return {h:v for h,v in options.items() if h in engines.native}
            return options
        self.prices = lru_cache(None)(prices)

    def choices(self,ids,policy="joint"):
        if policy not in ("joint","direct","rank","library"):
            raise ValueError("unknown policy")
        q = len(ids)
        r = (self.search.space if ids==self.search.full else self.search.subspace(ids)).width
        for w in sorted({q,r}):
            if not w or (policy=="rank" and w!=(r or q)) or (policy=="direct" and w!=q):
                continue
            for h,c in self.prices(q,w).items():
                if policy!="library" or h in ("mm","mv"):
                    yield c,(w,h)

    def solve(self,policy="joint",one_group=False):
        if one_group:
            group = self.search.full
            best = min(self.choices(group,policy),default=None,key=lambda x:x[0])
            if best is None:
                raise ValueError("no measured whole-group option")
            return best[0],((group,best[1]),)
        return partition(self.search.count,lambda ids:tuple(self.choices(ids,policy)))

    def certified(self):
        """Keep the whole group iff proven optimal, otherwise run subset DP."""
        ids = self.search.full
        whole = min(self.choices(ids),default=None,key=lambda x:x[0])
        lower = split_bound(len(ids),self.search.space.width,self.prices)
        skip = whole is not None and whole[0]<=lower
        explanation = dict(whole_ns=whole[0] if whole else None,
                           split_bound_ns=None if lower==float("inf") else lower,
                           pruned=skip)
        if skip:
            return whole[0],((ids,whole[1]),),explanation
        return (*self.solve(),explanation)

    def build(self,schedule):
        search = self.search
        if sorted(i for ids,_ in schedule for i in ids)!=list(search.full):
            raise ValueError("expected an exact cover")
        parts,groups = [],[]
        for ids,(w,mode) in schedule:
            if not ids or tuple(sorted(ids))!=ids or mode not in self.prices(len(ids),w):
                raise ValueError("unavailable group")
            mod = search.module
            if ids!=search.full:
                mod = Statistics(mod.packed[list(ids)],tuple(mod.keep[j] for j in ids),None).eval()
            space = search.space if ids==search.full else search.subspace(ids)
            parts.append(operator(mod,space,w,mode,self.engines))
            groups.append((ids,False))
        return parts[0] if len(parts)==1 else Groups(groups,parts).eval()


def compile_joint(gm,validation,*,engines,surface,max_consumers=8,native_only=False):
    """Explicit fixed-shape inference entry. Return the original FX graph on rejection."""
    if native_only and not engines.native:
        return gm,dict(status="native_unavailable")
    graph = compile_demands(gm,no_blas=native_only)
    if graph is None or sum(n.op=="placeholder" for n in gm.graph.nodes)!=1:
        return gm,dict(status="unsupported")
    if len(graph.folda_statistics.keep)>max_consumers:
        return gm,dict(status="outside_search_budget")
    if engines.signature()!=surface.signature:
        return gm,dict(status="profile_mismatch")
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    planner = Planner(search,validation,engines,surface,native_only=native_only)
    if not planner.prices(1,1):
        return gm,dict(status="unprofiled_shape")
    cost,schedule,proof = planner.certified()
    graph.folda_statistics = planner.build(schedule)
    meta = dict(plan=schedule,rank=search.space.width,predicted_ns=cost,shape=planner.shape,**proof)
    return validate_graph(graph,gm,validation,meta)
