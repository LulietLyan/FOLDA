"""Static readouts of a normalized sum of indexed vectors (inference only)."""
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class Projection:
    weight: torch.Tensor
    bias: torch.Tensor

    def then(self, reader):
        return Projection(self.weight @ reader.weight, self.bias @ reader.weight + reader.bias)


def compose(readers):
    """readers is a sequence of affine paths starting at the same normalized row."""
    paths = []
    for path in readers:
        node = None
        for edge in path:
            w, b = edge.weight, edge.bias
            if (w.dim() != 2 or b.shape != (w.shape[1],) or w.shape[0] == 0 or w.shape[1] == 0
                    or (node is not None and node.weight.size(1) != w.size(0))):
                raise ValueError("incompatible affine path")
            edge64 = Projection(w.double(), b.double())
            node = node.then(edge64) if node is not None else edge64
        if node is None or (paths and paths[0].weight.size(0) != node.weight.size(0)):
            raise ValueError("expected nonempty paths with a shared input dimension")
        paths.append(node)
    if not paths:
        raise ValueError("no readouts")
    return Projection(torch.cat([x.weight for x in paths], 1), torch.cat([x.bias for x in paths]))


@dataclass(frozen=True)
class Indexed:
    tables: tuple
    bias: torch.Tensor
    # The subset applies only to the first input. Missing IDs use a dense path.
    slots: torch.Tensor

    def read(self, indices, inv_std):
        if len(indices) != len(self.tables) or inv_std.shape != indices[0].shape + (1,):
            raise ValueError("incorrect index count or scale")
        rows = None
        for i, (table, ids) in enumerate(zip(self.tables, indices)):
            bound = self.slots.numel() if i == 0 else table.size(0)
            if (ids.dtype not in (torch.int32, torch.int64) or ids.device.type != "cpu"
                    or ids.shape != indices[0].shape or ((ids < 0) | (ids >= bound)).any()):
                raise ValueError("index outside domain")
            if i == 0:
                ids = self.slots[ids.long()].long()
                if (ids < 0).any():
                    raise KeyError("use dense path for missing entries")
            part = table[ids.long()]
            rows = part if rows is None else rows + part
        return rows * inv_std + self.bias


def factor(tables, gamma, beta, linear, *, frozen=False, reassociate=False, selected=None):
    """Move the centered map through a sum. Keep the joint inverse deviation online."""
    if not (frozen and reassociate):
        raise ValueError("requires immutable inference weights and explicit reassociation")
    if (len(tables) == 0 or gamma.ndim != 1 or gamma.shape != beta.shape
            or linear.weight.ndim != 2 or linear.weight.size(0) != gamma.numel()
            or linear.bias.shape != (linear.weight.size(1),)
            or any(t.dim() != 2 or t.size(1) != gamma.numel() or t.size(0) == 0 for t in tables)):
        raise ValueError("invalid dimensions")
    values = [*tables, gamma, beta, linear.weight, linear.bias]
    if any(v.requires_grad or v.device.type != "cpu" or v.dtype not in (torch.float, torch.double)
           or not torch.isfinite(v).all() for v in values):
        raise ValueError("requires detached finite CPU floats")
    size = tables[0].size(0)
    slots = torch.full((size,), -1, dtype=torch.int32)
    ids = torch.arange(size) if selected is None else torch.as_tensor(selected)
    if ids.device.type != "cpu" or (ids.numel() and ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected integer CPU indices")
    ids = ids.long()
    if ids.dim() != 1 or ids.numel() != ids.unique().numel() or ((ids < 0) | (ids >= size)).any():
        raise ValueError("invalid subset")
    slots[ids] = torch.arange(len(ids), dtype=torch.int32)
    w = linear.weight.double()
    m = gamma.double()[:, None] * w
    m = m - m.mean(0, keepdim=True)
    projected = tuple((x.double() @ m).float().contiguous() for x in
                      (tables[0] if selected is None else tables[0][ids], *tables[1:]))
    bias = (beta.double() @ w + linear.bias.double()).float()
    if not all(torch.isfinite(t).all() for t in (*projected, bias)):
        raise OverflowError("unrepresentable static coefficients")
    return Indexed(projected, bias, slots)
