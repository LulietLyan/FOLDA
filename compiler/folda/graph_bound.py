"""Safe split pruning under nonnegative calibrated feature prices."""
from math import isfinite,inf

try:
    from .graph_cost import Shape,predict
except ImportError:  # Standalone archive replay.
    from graph_cost import Shape,predict


def validate_prices(model):
    values = [model["pack"],*model["rates"].values()]
    if not model["rates"] or any(not isfinite(v) or v<0 for row in values for v in row):
        raise ValueError("nonnegative finite prices required")


def split_floor(shape,rank,model,calls):
    """Lower bound all partitions with at least two nonempty groups.

    A subset of h heads loses at most q-h rank. With fixed M,K and mode,
    every feature except the tail charge is monotone in width, heads and
    decoder work. Relax the tail charge and decoder work to zero. Ignore
    identities of heads and solve a min-plus recurrence over subset sizes.
    """
    q = shape.q
    costs = [0.]
    gemm = bool(model.get("gemm"))
    if gemm:
        from .price import price_heads
    else:
        tile = model["tile"]
    for h in range(1,q):
        width = max(1,(rank or 0)+h-q)
        if gemm:
            priced = price_heads(shape.m, shape.k, shape.d, width, h, 0, calls,
                                 worker_budget=model.get("workers"),
                                 composed=model.get("composed", True),
                                 tile=model.get("tile"))
            costs.append(priced.prepare_ns + calls * priced.forward_ns)
            continue
        low = Shape(shape.m,shape.k,h,shape.d,width,0,0)
        pack = predict(model["pack"],low.prep(tile))
        t = inf
        for name,args in low.modes(tile,model["sme"],model["workers"]).items():
            if name in model["rates"]:
                features = list(low.features(tile,args))
                features[5] = 0  # A wider aligned tile may remove a tail.
                t = min(t,predict(model["rates"][name],features))
        costs.append(pack+calls*t)
    dp = [0.]
    for count in range(1,q+1):
        dp.append(min((costs[h]+dp[count-h] for h in range(1,min(count+1,q))),default=inf))
    return dp[-1]


def proven(whole,floor):
    # Leave ties and marginal floating-point comparisons to the full DP.
    return isfinite(whole) and whole+1.e-10*max(1.,whole)<floor
