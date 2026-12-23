"""Opt-in grouping of the prepared readouts from demand.compile_demands."""
from functools import lru_cache
import torch
from .demand import Statistics
from .demand_space import factor, partition


class ReadoutSearch:
    """Use either stored contracted rows or the pre-contraction mask evidence.

    Mask width is only an upper bound for the ideal product. Never use that
    evidence as a certificate of exact dependence of rounded packed rows.
    """
    def __init__(self, module, *, vector_plans=False, share=True, proof='product'):
        if type(module) is not Statistics or module.training:
            raise ValueError("requires a frozen Statistics module")
        self.module = module
        self.proof = proof
        self.vector_plans = vector_plans
        packed = module.packed
        self.count, columns = packed.shape
        self.width = columns-1
        self.full = tuple(range(self.count))
        if not share:
            # Standalone Independent deployment needs neither elimination nor
            # the decoder. Retain the identical partitioner and execution code.
            self.space = None
            return
        if proof == "product":
            self.space = factor(packed[:,:-1].tolist())
        elif proof == "masks" and hasattr(module, "mask_space"):
            self.space = module.mask_space
        else:
            raise ValueError("unknown or unavailable readout certificate")
        # Factoring a subset of these short rows is exact because the global
        # selected basis is linearly independent.
        self.subspace = lru_cache(None)(lambda ids: factor(
            [self.space.decoder[i] for i in ids]) if self.space.width else self._zero(ids))

    @staticmethod
    def _zero(ids):
        return factor([(0,) for _ in ids])

    def options(self, ids):
        yield "direct"
        rank = len(ids) if self.space is None else self.subspace(ids).width
        if rank < len(ids):
            yield "basis"
        if self.vector_plans and len(ids) > 1:
            yield "vectors"
            if 1 < rank < len(ids):
                yield "split"

    def macs(self, ids, kind):
        if kind in ("direct", "vectors"):
            return len(ids)*self.width
        return self.subspace(ids).width*(self.width+len(ids))

    def gemm(self, m, calls=1):
        """Price each readout group with the remaining GEMM maps."""
        from .price import choose_readout, price_linear
        if type(m) is not int or m < 1:
            raise ValueError("invalid row count")

        def cost(ids, kind):
            consumers = len(ids)
            if kind in ("direct", "vectors"):
                return price_linear(m, consumers, self.width, calls).total_ns
            rank = (consumers if self.space is None
                    else self.subspace(ids).width)
            return choose_readout(m, self.width, rank, consumers, calls).total_ns
        return cost

    def choose(self, cost):
        return partition(self.count, lambda ids: ((cost(ids,kind),kind) for kind in self.options(ids)))

    def schedules(self, ids=None):
        """Enumerate tiny witness graphs only, as an independent oracle."""
        ids = self.full if ids is None else ids
        if not ids:
            yield ()
            return
        for mask in range(1 << (len(ids)-1)):
            group = (ids[0],)+tuple(i for j,i in enumerate(ids[1:]) if mask & (1<<j))
            rest = tuple(i for i in ids if i not in group)
            for kind in self.options(group):
                for tail in self.schedules(rest):
                    yield ((group,kind),)+tail

    def build(self, schedule):
        if sorted(i for ids,_ in schedule for i in ids)!=list(self.full):
            raise ValueError("each readout must be produced exactly once")
        return Grouped(self, schedule).eval()


class Grouped(Statistics):
    def __init__(self, search, schedule):
        super().__init__(search.module.packed,search.module.keep,None)
        self.groups = []
        for j,(ids,kind) in enumerate(schedule):
            if not ids or kind not in search.options(ids):
                raise ValueError("unsupported readout group")
            rows = self.packed[list(ids)]
            encoding = rows[:,:-1]
            decode = None
            if kind in ("basis", "split"):
                space = search.subspace(ids)
                encoding = encoding[list(space.selected)]
                raw = [[float(v) for v in row] for row in space.decoder]
                decode = rows.new_tensor(raw).t().contiguous()
                if not torch.isfinite(decode).all():
                    raise ValueError("nonfinite decoder")
            self.register_buffer(f"encode{j}",encoding.contiguous())
            self.register_buffer(f"decode{j}",decode)
            self.register_buffer(f"bias{j}",rows[:,-1].contiguous())
            self.groups.append((tuple(ids), kind in ("vectors", "split")))

    def forward(self,x):
        self._check_input(x)
        z = x.double()
        out = [None]*len(self.keep)
        for j,ids in enumerate(self.groups):
            self.read(z,j,out)
        return tuple(out)

    def read(self,z,j,out):
        enc = getattr(self,f"encode{j}")
        dec = getattr(self,f"decode{j}")
        ids, vectors = self.groups[j]
        values = torch.stack([z.mv(row) for row in enc], 1) if vectors else z @ enc.t()
        if dec is not None:
            values = values @ dec
        values = (values + getattr(self,f"bias{j}")).float()
        for i, y in zip(ids,values.unbind(1)):
            y = y.contiguous()
            out[i] = y[:,None] if self.keep[i] else y
