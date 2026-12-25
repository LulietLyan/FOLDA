"""Compile pure FX DAGs of frozen sibling projections and pointwise joins."""
from collections import defaultdict
import copy
from dataclasses import dataclass
from math import isfinite
import operator
from threading import Lock
from time import perf_counter_ns as now

import torch
from torch import nn, fx

from .arena import Bank, describe
from .demand_space import factor
from .graph_cost import Shape, options, solve
from .graph_bound import proven,split_floor,validate_prices
from .grouped import GroupedAttention, NativeGroupedAttention
from .head_space import alternatives, certificate
from .native_linear import _check

_FUNCTIONS = {operator.add,operator.sub,operator.mul,operator.truediv,operator.getitem,
              operator.matmul,torch.cat,torch.matmul,torch.relu,torch.tanh,torch.sigmoid,
              torch.sum,torch.mean,torch.softmax,torch.rsqrt,torch.transpose,torch.reshape}
_MODULES = {nn.Linear,nn.ReLU,nn.Tanh,nn.Sigmoid,nn.SiLU,nn.GELU,nn.Softmax,GroupedAttention}
_METHODS = {"relu","sigmoid","tanh","sum","mean","softmax","rsqrt","transpose",
            "contiguous","reshape","view","unsqueeze","permute","float","half","type_as"}


def _check_module(mod):
    if (mod.training or mod._forward_hooks or mod._forward_pre_hooks or
            getattr(mod,"inplace",False) or "forward" in vars(mod)):
        raise ValueError("requires pure, unmodified eval modules")


def _regions(gm):
    """Check the entire operator set before executing the shape pass."""
    _check_module(gm)
    families = defaultdict(list)
    for node in gm.graph.nodes:
        if node.op in ("placeholder","output","get_attr"):
            continue
        if "out" in node.kwargs or "dtype" in node.kwargs or any(isinstance(a,torch.dtype) for a in node.args):
            raise ValueError("unsupported effect or dtype")
        if node.op=="call_function" and node.target in _FUNCTIONS:
            continue
        if node.op=="call_method" and node.target in _METHODS:
            continue
        if node.op=="call_module":
            op = gm.get_submodule(node.target)
            _check_module(op)
            if type(op) is nn.Linear:
                if len(node.args)!=1 or node.kwargs or not isinstance(node.args[0],fx.Node):
                    raise ValueError("expected Linear(tensor)")
                _check(op.weight.detach(),(op.out_features,op.in_features),op.weight.dtype)
                if op.bias is not None:
                    _check(op.bias.detach(),(op.out_features,),op.bias.dtype)
                families[node.args[0],op.out_features].append(node)
            if type(op) in _MODULES:
                if type(op) is GroupedAttention and (
                        len(node.args)!=4 or node.kwargs or
                        any(not isinstance(arg,fx.Node) for arg in node.args)):
                    raise ValueError("expected GroupedAttention(query, key, value, mask)")
                continue
        raise ValueError("unsupported FX operation",str(node.target))
    if any(not n.users for n in gm.graph.nodes if n.op not in ("output","placeholder")):
        raise ValueError("eliminate dead operations before lowering")
    if not families:
        raise ValueError("no projections")
    index = {n:i for i,n in enumerate(gm.graph.nodes)}
    groups = [v[i:i+8] for v in families.values() for i in range(0,len(v),8)]
    return sorted(groups,key=lambda g:index[g[0]])


class _Shapes(fx.Interpreter):
    def __init__(self,gm):
        super().__init__(gm)
        self.shapes = {}

    def run_node(self,n):
        result = super().run_node(n)
        if n.op!="output":
            if (not torch.is_tensor(result) or result.device.type!="cpu" or
                    result.dtype not in (torch.float32, torch.float16) or
                    result.layout!=torch.strided):
                raise ValueError("expected a CPU FP32 or FP16 tensor")
            self.shapes[n] = tuple(result.shape)
        return result


def activation_peak(nodes,groups,shapes,elem=4):
    """Bound activations, retaining any shared output until its last user."""
    pos = {n:i for i,n in enumerate(nodes)}
    for group in groups:
        for n in group:
            pos[n] = pos[group[0]]
    ends = {n:max([pos[n]]+[pos[u] for u in n.users]) for n in shapes}
    for group in groups:
        end = max(ends[n] for n in group)
        for n in group:
            ends[n] = end
    changes = [0]*(len(pos)+1)
    for n,dims in shapes.items():
        size = elem
        for dim in dims:
            size *= dim
        start,end = (0,len(pos)-1) if n.op=="placeholder" else (pos[n],ends[n])
        changes[start] += size
        changes[end+1] -= size
    peak = live = 0
    for delta in changes:
        live += delta
        peak = max(peak,live)
    return peak


def errors(y,ref32,ref64):
    def distance(x,r):
        if isinstance(x,(tuple,list,dict)):
            if isinstance(x,dict):
                if not isinstance(r,dict) or x.keys()!=r.keys():
                    raise ValueError("output keys changed")
                return distance(list(x.values()),[r[k] for k in x])
            if not isinstance(r,tuple if isinstance(x,tuple) else list) or len(x)!=len(r):
                raise ValueError("output structure changed")
            return max((distance(a,b) for a,b in zip(x,r)),default=0.)
        if (not torch.is_tensor(x) or x.dtype not in (torch.float32, torch.float16) or
                x.shape!=r.shape or not x.numel()):
            raise ValueError("invalid graph output")
        value = (x.double()-r.double()).abs().max().item()
        return value if isfinite(value) else float("inf")
    return [distance(y,r) for r in (ref32,ref64)]


def relative_errors(y,ref32,ref64):
    absolute = errors(y,ref32,ref64)
    scales = []
    def scale(r):
        if isinstance(r,(tuple,list)):
            return max((scale(item) for item in r), default=1.)
        if isinstance(r,dict):
            return scale(list(r.values()))
        return max(float(r.double().abs().max()), 1.)
    scales = [scale(ref32), scale(ref64)]
    return [err/den for err,den in zip(absolute,scales)]


@dataclass
class _Region:
    nodes: list
    m: int
    weights: torch.Tensor
    bias: torch.Tensor
    space: object

    @classmethod
    def read(cls,gm,group,shapes,analyze):
        layers = [gm.get_submodule(n.target) for n in group]
        dims = shapes[group[0].args[0]]
        if len(dims)!=2 or min(dims)<=0:
            raise ValueError("requires positive 2D inputs")
        weights = torch.stack([op.weight.detach() for op in layers])
        bias = torch.stack([op.bias.detach() if op.bias is not None else
                            weights.new_zeros(op.out_features) for op in layers])
        if not torch.isfinite(weights).all() or not torch.isfinite(bias).all():
            raise ValueError("nonfinite parameters")
        space = None
        if len(group)>1 and analyze:
            try:
                space = certificate(weights.float().numpy())
            except ArithmeticError:
                pass  # Direct computation remains legal.
        return cls(group,dims[0],weights,bias,space)

    def candidates(self,index,model,policy,plans,specs,*,skip_full=False):
        q,d,k = self.weights.shape
        full = (1<<q)-1
        for mask in range(1,full+1):
            if skip_full and mask==full:
                continue
            if policy in ("whole","rank","direct_whole") and mask!=full:
                continue
            ids = tuple(j for j in range(q) if mask>>j&1)
            sub = None
            if (policy not in ("independent","independent_bounded","direct_whole") and
                    len(ids)>1 and self.space is not None
                    and 0<self.space.width<q):
                sub = factor([self.space.decoder[j] for j in ids])
            for layout in alternatives(len(ids),sub):
                shape = describe(self.m,k,d,layout)
                prefix = f"{index}-{mask}-{shape.w}"
                plans[prefix] = (self,ids,layout,shape)
                specs.append((prefix,mask,list(vars(shape).values())))
                yield from options(prefix,mask,shape,model)
                if policy=="rank":
                    break


def _schedule(device, shape, mode, composed=True, item_bytes=4):
    if mode != "gemm":
        return shape.modes(device.tile, device.sme, device.workers)[mode]
    from .price import choose_head_schedule
    schedule = choose_head_schedule(
        shape.m, shape.k, shape.d, shape.w, shape.q, shape.terms,
        device.workers, composed=composed, sme=device.sme, tile=device.tile,
        item_bytes=item_bytes)
    if schedule is None:
        raise RuntimeError("graph schedule missing")
    return schedule


class _Call(nn.Module):
    def __init__(self,bank,arena,schedule):
        super().__init__()
        self.bank,self.arena,self.schedule = bank,arena,schedule

    def forward(self,x):
        return self.bank.run(x,self.arena,self.schedule)


def _fetch_attr(root, target):
    value = root
    for atom in target.split("."):
        value = getattr(value, atom)
    return value


def _store_attr(root, target, value):
    atoms = target.split(".")
    parent = root
    for atom in atoms[:-1]:
        if not hasattr(parent, atom):
            parent.add_module(atom, nn.Module())
        parent = getattr(parent, atom)
        if not isinstance(parent, nn.Module):
            raise ValueError("attribute parent is not a module")
    name = atoms[-1]
    if hasattr(parent, name):
        raise ValueError("module name collision")
    if isinstance(value, nn.Module):
        parent.add_module(name, value)
    elif torch.is_tensor(value):
        parent.register_buffer(name, value.detach().clone())
    else:
        setattr(parent, name, value)


def _lower(gm,device,plans,label,composed=True):
    graph,env,at,skip = fx.Graph(),{},{},set()
    holder = nn.Module()
    arena = torch.empty((label.arena+3)//4,dtype=torch.float32,device="cpu")
    pack_ns = 0
    attention = 0
    for i,key in enumerate(label.keys):
        prefix,mode = key.split(".")
        reg,ids,layout,shape = plans[prefix]
        schedule = _schedule(
            device, shape, mode, composed,
            2 if reg.weights.dtype == torch.float16 else 4)
        start = now()
        bank = Bank(device,reg.m,reg.weights,reg.bias,ids,layout)
        pack_ns += now()-start
        name = f"_folda_bank_{i}"
        if hasattr(gm,name):
            raise ValueError("module name collision")
        _store_attr(holder, name, _Call(bank,arena,schedule))
        at.setdefault(reg.nodes[0],[]).append((name,[reg.nodes[j] for j in ids]))
        skip.update(reg.nodes)
    for node in gm.graph.nodes:
        for name,outputs in at.get(node,()):
            z = graph.call_module(name,(env[node.args[0]],))
            for j,n in enumerate(outputs):
                env[n] = graph.call_function(operator.getitem,(z,j))
        if node not in skip:
            if node.op=="call_module":
                source = gm.get_submodule(node.target)
                if type(source) is GroupedAttention:
                    name = f"_folda_gqa_{attention}"
                    attention += 1
                    if hasattr(gm, name) or hasattr(holder, name):
                        raise ValueError("module name collision")
                    _store_attr(holder, name, NativeGroupedAttention(
                        source, device.lib, device.workers))
                    env[node] = graph.call_module(name, tuple(env[arg] for arg in node.args))
                    continue
                _store_attr(holder, node.target, copy.deepcopy(source))
            elif node.op=="get_attr":
                _store_attr(holder, node.target, _fetch_attr(gm, node.target))
            env[node] = graph.node_copy(node,lambda n:env[n])
    graph.lint()
    return fx.GraphModule(holder,graph).eval(),pack_ns


class GraphProgram:
    """A fixed-shape inference snapshot. One arena per instance."""
    def __init__(self,gm,device,inputs,stats):
        self._gm,self.device,self.stats = gm,device,stats
        self.shapes = [tuple(x.shape) for x in inputs]
        self.dtype = inputs[0].dtype
        self._lock = Lock()

    def __call__(self,*inputs):
        if len(inputs)!=len(self.shapes):
            raise ValueError("wrong input count")
        for x,shape in zip(inputs,self.shapes):
            _check(x,shape,self.dtype)
        with self._lock,torch.inference_mode():
            self.device.check()
            return self._gm(*inputs)


class CompileError(RuntimeError):
    def __init__(self,reason,stats):
        super().__init__(reason)
        self.stats = stats


@torch.inference_mode()
def compile_graph(gm,validation,device,model,*,calls,budget_bytes=None,policy="bounded",rel_tol=None):
    """No target timings. Numerical rejection retries direct native plans once."""
    start = now()
    if (policy not in ("bounded","predict","whole","rank","independent","independent_bounded") or
            type(calls)!=int or calls<1 or
            (budget_bytes is not None and (type(budget_bytes)!=int or budget_bytes<0))):
        raise ValueError("invalid objective")
    device.check()
    if model.get("gemm"):
        if model.get("workers") not in (None, device.workers):
            raise ValueError("GEMM worker budget does not match target")
        if model.get("tile") not in (None, device.tile):
            raise ValueError("GEMM tile does not match target")
        model = dict(model, calls=calls, composed=model.get("composed", True))
    else:
        validate_prices(model)
        if any(model.get(k)!=v for k,v in device.signature().items()):
            raise ValueError("calibration does not match target")
    inputs = validation if isinstance(validation,tuple) else (validation,)
    groups = _regions(gm)
    if len(inputs)!=sum(n.op=="placeholder" for n in gm.graph.nodes):
        raise ValueError("invalid validation input count")
    dtype = inputs[0].dtype
    if dtype not in (torch.float32, torch.float16) or any(x.dtype!=dtype for x in inputs):
        raise ValueError("validation inputs must share FP32 or FP16")
    tol = 5e-2 if dtype==torch.float16 else 1e-4
    model = dict(model, elem_bytes=2 if dtype==torch.float16 else 4)
    for x in inputs:
        _check(x,tuple(x.shape),dtype)
    tracer = _Shapes(gm)
    ref32 = tracer.run(*inputs)
    ref64 = copy.deepcopy(gm).to(torch.float64)(*(x.double() for x in inputs))
    peak = activation_peak(gm.graph.nodes,groups,tracer.shapes,model["elem_bytes"])
    before = now()
    direct = policy in ("independent","independent_bounded")
    regions = [_Region.read(gm,g,tracer.shapes,not direct) for g in groups]
    stats = dict(analysis_ref_ns=before-start,certificate_ns=now()-before,activation=peak,
                 policy=policy,calls=calls,budget=budget_bytes,attempts=[],
                 ranks=[r.space.width if r.space else None for r in regions])
    retry = "independent_bounded" if policy=="bounded" else "independent"
    for method in ([policy] if direct else [policy,retry]):
        before = now()
        plans,specs,table = {},[],[]
        proofs = []
        for i,r in enumerate(regions):
            q = len(r.nodes)
            # Cost dominance alone cannot prove feasibility with a budget.
            if method in ("bounded","independent_bounded") and q>1 and budget_bytes is None:
                independent = method=="independent_bounded"
                choices = list(r.candidates(i,model,"direct_whole" if independent else "whole",plans,specs))
                whole = min(c.cost(calls) for c in choices)
                _,d,k = r.weights.shape
                full = Shape(r.m,k,q,d,q,0,0)
                rank = q if independent else stats["ranks"][i]
                floor = split_floor(full,rank,model,calls)
                skip = proven(whole,floor)
                proofs.append(dict(region=i,whole=whole,floor=floor,pruned=skip))
                if not skip:
                    choices.extend(r.candidates(i,model,method,plans,specs,skip_full=True))
            else:
                choices = list(r.candidates(i,model,method,plans,specs))
            table.append((q,choices))
        search = now()
        limit = None if budget_bytes is None else budget_bytes-peak
        label = None if limit is not None and limit<0 else solve(table,calls,limit)
        after = now()
        step = dict(method=method,enumerate_ns=search-before,solve_ns=after-search,
                    candidates=sum(len(opts) for _,opts in table),specs=specs,proofs=proofs)
        stats["attempts"].append(step)
        if label is None:
            raise CompileError("no feasible validated native cover",stats)
        step.update(vars(label))
        composed = bool(model.get("composed", True)) if model.get("gemm") else True
        program,step["pack_ns"] = _lower(gm,device,plans,label,composed)
        validate = now()
        step["lower_ns"] = validate-after-step["pack_ns"]
        result = errors(program(*inputs),ref32,ref64)
        relative = relative_errors(program(*inputs),ref32,ref64)
        step.update(errors=result,relative_errors=relative,validate_ns=now()-validate)
        accepted = max(result)<tol or (rel_tol is not None and max(relative)<rel_tol)
        if accepted:
            stats.update(total_ns=now()-start,managed_bytes=peak+label.bank+label.arena)
            return GraphProgram(program,device,inputs,stats)
        del program
    raise CompileError("numerical validation failed",stats)
