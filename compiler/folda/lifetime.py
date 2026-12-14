"""Slot allocation for equal-capacity temporaries on an ordered event stream."""
from dataclasses import dataclass
from heapq import heappop, heappush


@dataclass(frozen=True)
class Event:
    """A submit holds its inputs through the corresponding wait, inclusively."""
    reads: tuple = ()
    creates: tuple = ()
    updates: tuple = ()
    submit: str = ""
    wait: str = ""


def lifetimes(events):
    """Infer inclusive live ranges. An update requests exclusive ownership."""
    events = list(events)
    joins = {}
    active = {}
    for i, e in enumerate(events):
        if e.wait:
            if e.wait not in active or e.reads or e.creates or e.updates or e.submit:
                raise ValueError("invalid completion")
            joins[active.pop(e.wait)] = i
        if e.submit:
            if e.submit in active:
                raise ValueError("completion token still in use")
            active[e.submit] = i
    if active:
        raise ValueError("unfinished task")
    birth, last, ready = {}, {}, {}
    for i, e in enumerate(events):
        finish = joins.get(i, i)
        for v in e.reads:
            if v not in ready or ready[v] >= i:
                raise ValueError("read before producer completed")
            last[v] = max(last[v], finish)
        for v in e.updates:
            if v not in last or last[v] >= i:
                raise ValueError("update without exclusive access")
            ready[v] = last[v] = finish
        for v in e.creates:
            if v in birth:
                raise ValueError("duplicate definition")
            birth[v] = i
            ready[v] = last[v] = finish
    return {v:(birth[v], last[v]) for v in birth}


def assign(events, reuse=True):
    """Reuse the lowest free slot, never releasing an operand inside its last op."""
    return color(lifetimes(events), reuse=reuse)


def color(ranges, *, reuse=True, recent=False):
    """Assign equal-capacity slots to closed intervals.

    Both priorities open a slot only if all are live. For reuse, this
    attains the peak simultaneous count. Most recent release wins when
    recent=True, with ties broken by slot number.
    """
    busy, available, slots = [], [], {}
    count = 0
    for v, (start,end) in sorted(ranges.items(), key=lambda kv: kv[1][0]):
        if not 0 <= start <= end:
            raise ValueError("invalid interval")
        while busy and busy[0][0] < start:
            last,slot = heappop(busy)
            heappush(available,(-last if recent else 0, slot))
        if reuse and available:
            _,slot = heappop(available)
        else:
            slot = count
            count += 1
        slots[v] = slot
        heappush(busy,(end,slot))
    return slots
