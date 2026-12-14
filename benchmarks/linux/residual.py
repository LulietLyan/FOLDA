"""Eliminate private snapshot copies in read-only, straight-line FX inference graphs."""
import copy
import operator


def reuse_residual(gm):
    """Return a new graph. Require an out-of-place reader and no writes or escapes."""
    import torch
    from torch.fx import GraphModule
    from folda.torch_cpu import Projection

    if gm.training or torch.is_grad_enabled():
        raise ValueError("residual reuse requires inference mode")
    # Built-in tensor operators only. A forward hook can mutate an otherwise
    # read-only argument, or observe a snapshot through a side channel.
    if any(mod._forward_hooks or mod._forward_pre_hooks for mod in gm.modules()):
        return gm
    g=copy.deepcopy(gm.graph)
    changed=False
    for node in g.nodes:
        if node.op in ("placeholder","output","get_attr"):
            continue
        if node.kwargs.get("out") is not None:
            return gm
        if node.op=="call_function" and node.target in (operator.add,torch.logsumexp,torch.nn.functional.gelu):
            continue
        if node.op=="call_module" and type(gm.get_submodule(node.target)) is Projection:
            continue
        if node.op=="call_method" and node.target in ("clone","detach") and len(node.args)==1 and not node.kwargs:
            continue
        return gm
    for node in list(g.nodes):
        if node.op!="call_method" or node.target!="clone":
            continue
        src=node.args[0]
        if src.op!="placeholder" or len(node.users)!=1:
            continue
        end=next(iter(node.users))
        if end.op=="call_method" and end.target=="detach" and len(end.users)==1:
            end=next(iter(end.users))
        if end.op=="call_function" and end.target is operator.add:
            node.replace_all_uses_with(src)
            g.erase_node(node)
            changed=True
    if not changed:
        return gm
    g.lint()
    return GraphModule(gm,g).eval()
