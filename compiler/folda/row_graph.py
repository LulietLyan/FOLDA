"""Tiled RMS projections and grouped attention lowering for the research runtime."""
from .intervals import cover
from .wave import Task, schedule


def _check_banks(plan, launch):
    """The native queue descriptors, unlike matrix temporaries, use two banks."""
    busy = set()
    for key, wait in plan.steps:
        if key[1] != launch:
            continue
        bank = key[0] % 2
        if wait:
            busy.remove(bank)
        elif bank in busy:
            raise ValueError("asynchronous descriptor would be overwritten")
        else:
            busy.add(bank)
    if busy:
        raise ValueError("unjoined descriptor")


def projections(m, k, branches, block, vector=False, ahead=0, lags=(), reuse=True, budget=None):
    """Produce the SME left operand once and expose every independent reader."""
    if (min(m, k, branches, block) <= 0 or m % 16 or block % 16 or k % 64
            or (lags and len(lags) != branches) or ahead not in (0, 1)):
        raise ValueError("unsupported projection geometry")
    tasks, delay = [], {}
    for i, a in enumerate(range(0, m, block)):
        pack = (i, -1)
        tasks.append(Task(pack, i, size=4 * min(block, m-a) * k, async_op=vector))
        for b in range(branches):
            tasks.append(Task((i, b), i, (pack,)))
            if lags:
                delay[i, b] = lags[b]
    plan = schedule(tasks, ahead, delay, reuse, budget)
    if vector:
        _check_banks(plan, -1)
    steps = []
    for (i, b), wait in plan.steps:
        first = i * block
        steps.append((-2 if wait else b, first, min(block, m-first),
                      plan.offsets[i, -1] // 4, i % 2))
    return plan, steps


def attention(spans, keys, block, stripe, ahead, budget=None, compact=False, advance=(),
              *, direct=False):
    """Direct row-major consumers need no temporary transpose buffer."""
    if stripe <= 0 or stripe % 16 or ahead not in (0, 1):
        raise ValueError("unsupported stripe or queue depth")
    tiles = cover(spans, keys, block)
    advance = set(advance)
    if not advance.issubset(range(2, len(tiles))):
        raise ValueError("invalid early score index")
    # Give each tile two ranks. Moving a score to the previous odd rank
    # makes it precede that map and the previous consumer, in score order.
    tasks = []
    for i, t in enumerate(tiles):
        score, prob = (i, 0, 0), (i, 1, 0)
        tasks.append(Task(score, 2*i - int(i in advance), size=4*t.area))
        tasks.append(Task(prob, 2*i+1, (score,), 4*t.area, async_op=True, inplace=True))
        for r in range(0, t.rows, stripe):
            padded = (min(stripe, t.rows-r)+15)//16*16
            size = 0 if direct else 4*padded*(t.hi-t.lo)
            tasks.append(Task((i, 3, r), 2*i+1, (prob,), size))
    plan = schedule(tasks, 2*ahead, budget=budget, compact=compact)
    _check_banks(plan, 1)
    steps, offsets = [], []
    for (i, op, r), wait in plan.steps:
        rows = tiles[i].rows
        steps.append((2 if wait else op, i, r, min(stripe, rows-r) if op == 3 else rows))
        raw = plan.offsets[i, 0, 0]//4
        offsets.append((raw, raw if direct else plan.offsets[i, op, r]//4))
    return plan, tiles, steps, offsets
