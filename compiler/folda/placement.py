"""Move layout conversion along an ordered chain of score, map and value tasks."""
from .intervals import schedule
from .lifetime import Event, assign


def place(tiles, stripe=0, producer=False, early=False, byte_limit=0):
    """Emit (op, tile, first_row, rows) and slot assignments for a trusted backend.

    A producer transpose needs three score-sized slots. A consumer transpose
    reuses a single strip buffer. Only consumer placement allows two map jobs
    at once because an early producer would need a fourth live slot.
    """
    if stripe < 0 or stripe%16 or byte_limit < 0 or (stripe and byte_limit) or producer and (stripe or early or byte_limit):
        raise ValueError("unsupported placement or stripe")
    actions = list(schedule(tiles, True))
    if early:
        for j in range(len(actions)-1):
            if actions[j][0]=="join" and actions[j+1][0]=="softmax":
                actions[j],actions[j+1] = actions[j+1],actions[j]
    events = []
    for op,i,_ in actions:
        rows = tiles[i].rows
        size = stripe if stripe and op=="value" else rows
        if byte_limit and op=="value":
            width = tiles[i].hi-tiles[i].lo
            size = byte_limit//(64*width)*16
            if not size:
                raise ValueError("insufficient space for one 16-row panel")
        for first in range(0,rows,size):
            events.append((op,i,first,min(size,rows-first)))
    # Producer conversion creates a distinct representation. In-place
    # normalization holds its score buffer exclusively until completion.
    stream = []
    for op,i,_,_ in events:
        raw = (i,"raw")
        dst = (i,"packed") if producer else raw
        token = str(i)
        if op == "score":
            stream.append(Event(creates=(raw,)))
        elif op == "softmax":
            stream.append(Event(reads=(raw,), creates=(dst,), submit=token) if producer
                          else Event(updates=(raw,), submit=token))
        elif op == "join":
            stream.append(Event(wait=token))
        else:
            stream.append(Event(reads=(dst,)))
    allocation = assign(stream)
    slots = [(allocation[i,"raw"],allocation[i,"packed" if producer else "raw"])
             for i in range(len(tiles))]
    if max(allocation.values(),default=-1) >= (3 if producer else 2):
        raise ValueError("backend slot budget exceeded")
    validate(tiles,events,slots)
    return events,slots


def validate(tiles,events,slots):
    """Symbolically execute asynchronous lifetimes, including scratch owners."""
    live = {}
    pending = set()
    progress = {}
    for op,i,first,rows in events:
        src,dst = slots[i]
        if op=="score":
            if src in live or i in progress:
                raise ValueError("score aliases a live tile")
            live[src] = (i,"raw")
        elif op=="softmax":
            if (live.get(src)!=(i,"raw") or (src!=dst and dst in live)
                    or i%2 in pending):
                raise ValueError("normalization would race")
            pending.add(i%2)
            live[src] = live[dst] = (i,"pending")
        elif op=="join":
            if live.get(dst)!=(i,"pending"):
                raise ValueError("unmatched join")
            pending.remove(i%2)
            del live[src]
            live[dst] = (i,"ready")
        elif op=="value":
            if live.get(dst)!=(i,"ready") or first!=progress.get(i,0) or rows<=0:
                raise ValueError("use before join or skipped output")
            progress[i] = first+rows
            if progress[i]==tiles[i].rows:
                del live[dst]
        else:
            raise ValueError("invalid event")
    if pending or live or len(progress)!=len(tiles):
        raise ValueError("incomplete event stream")
