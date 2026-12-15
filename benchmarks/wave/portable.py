"""Trusted row plans for the single-worker BLAS experiment."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'compiler'))
from folda.intervals import visible
from folda.lifetime import color
from folda.row_graph import attention, projections
from folda.wave import row_frontier


SEEDS = (11503, 11717, 11953, 12143, 12379)
SHAPES = [(256, 2048, 64), (384, 4096, 128), (512, 8192, 64),
          (257, 4, 4096, 64, 0), (384, 4, 8192, 128, 0), (1024, 2, 3072, 64, 512)]
HOLDOUT_SEEDS = (12601, 12809, 13007, 13219, 13411)
HOLDOUT = [(48, 3072, 128), (288, 5120, 192), (576, 12288, 64),
           (11, 4, 4096, 128, 0), (704, 4, 6144, 64, 1536), (320, 8, 12288, 64, 0)]
FRONTIER_SEEDS = (13613, 13829, 14009, 14207, 14401)
FRONTIER = [(64, 4096, 64), (352, 6144, 128), (480, 8192, 192),
            (16, 8, 8192, 64, 0), (336, 8, 12288, 64, 0), (896, 4, 4096, 128, 1024)]
PULL_SEEDS = (14621, 14827, 15013, 15217, 15401)
PULL = [(64, 6144, 64), (416, 5120, 128), (544, 8192, 192),
        (32, 4, 8192, 64, 0), (400, 8, 12288, 64, 0), (976, 4, 4096, 128, 1024)]
STRIPE = 32
SLICED = ('split', 'prefix', 'split_wait', 'prefix_wait')
DEFERRED = ('pull', 'pull_wait')
ASSISTED = ('assist', 'barrier', 'split', 'prefix', 'pull')
SMOKE = [(80, 128, 64), (7, 3, 128, 64, 17), (391, 2, 512, 64, 93)]
WARM, ROUNDS, GRAIN = 3, 12, 8


def inputs(shape, seed):
    torch.manual_seed(seed + shape[0]*1000 + sum(shape))
    if len(shape) == 3:
        rows, width, columns = shape
        data = torch.randn(rows, width)
        gain = torch.rand(width) + 0.5
        weights = torch.randn(width, 3*columns) / math.sqrt(width)
        values = data.double()
        norm = values * torch.rsqrt(values.square().mean(1, keepdim=True)+1e-6) * gain.double()
        return (data, gain, weights), None, norm @ weights.double()
    tokens, group, keys, dim, window = shape
    query, key, value = [torch.randn(rows, dim) for rows in (tokens*group, keys, keys)]
    spans = visible(tokens, group, keys, window)
    bounds = torch.tensor(spans)
    positions = torch.arange(keys)[None, :]
    results = []
    transposed, values = key.double().T, value.double()
    for first in range(0, len(query), 128):
        lo, hi = bounds[first:first+128].T
        score = (query[first:first+128].double() @ transposed) / math.sqrt(dim)
        score.masked_fill_((positions < lo[:, None]) | (positions >= hi[:, None]), -math.inf)
        results.append(score.softmax(1) @ values)
    return (query, key, value), spans, torch.cat(results)


def immediate(steps, submit, join):
    waits = {step[1]: step for step in steps if step[0] == join}
    result = []
    for step in steps:
        if step[0] != join:
            result.append(step)
        if step[0] == submit:
            result.append(waits.pop(step[1]))
    assert not waits and len(result) == len(steps)
    return result


def sliced(steps, partial, projection_width=None, deferred=False):
    """Adapt contiguous full-tile reader groups to the shared prefix lowering."""
    result = []
    stream = iter(steps)
    for step in stream:
        if projection_width is not None:
            if step[0] != -2:
                result.append(step)
                continue
            _, base, rows, offset, bank = step
            readers = (0, 1, 2)
        else:
            if step[0] != 2:
                result.append(step)
                continue
            _, tile, start, rows, offset = step
            assert start == 0
            readers = (3,)
        for reader in readers:
            if next(stream, None) != (reader, *step[1:]):
                raise ValueError("expected consecutive full-tile readers")
        demands = [(reader, 0, rows) for reader in readers]
        for key, first, stop in row_frontier(rows, demands, rows if deferred else STRIPE, partial=partial):
            if projection_width is not None:
                result.append((-2 if key is None else key, base+first, stop-first,
                               offset+first*projection_width, bank))
            else:
                result.append((2 if key is None else key, tile, first, stop-first, offset))
    return result


def plans(shape, spans):
    rms = spans is None
    block = 64 if rms else 128
    methods = dict(serial=block, pair=block, assist=block, alternate=128 if rms else 48)
    if os.environ.get('FOLDA_FRONTIER') == 'pull':
        methods.update(dict.fromkeys(('split', 'prefix', *DEFERRED), block))
    elif os.environ.get('FOLDA_FRONTIER') == '1':
        methods.update(dict.fromkeys(SLICED, block))
    else:
        if os.environ.get('FOLDA_BARRIER') == '1':
            methods['barrier'] = block
        if not rms and len(spans) > 2*block:
            methods.update(low=block, recent=block, ring=block)
    result = {}
    for name, size in methods.items():
        start = now()
        serial = name == 'serial'
        if rms:
            rows, width, columns = shape
            branches = 1 if serial else 3
            plan, steps = projections(rows, width, branches, rows if serial else size,
                                      vector=not serial, ahead=int(not serial))
            args = (width, 3*columns//branches, branches, len(steps))
            tables = [steps]
            extent = plan.extent//4
        else:
            keys, dim = shape[2:4]
            advance = range(2, (len(spans)+size-1)//size, 4) if name in ('low','recent','ring') else ()
            plan, tiles, steps, _ = attention(spans, keys, size, size, int(not serial),
                                               advance=advance, direct=True)
            ranges = {index: plan.ranges[index, 0, 0] for index in range(len(tiles))}
            slots = color(ranges, recent=name == 'recent')
            if name == 'ring':
                slots = {index: index % 3 for index in ranges}
            capacity = max(tile.area for tile in tiles)
            extent = (max(slots.values())+1)*capacity
            released = {}
            for index, (first, last) in ranges.items():
                slot = slots[index]
                assert released.get(slot, -1) < first
                released[slot] = last
            args = (dim, len(steps))
            tables = [[(*step, slots[step[1]]*capacity) for step in steps],
                      [tuple(vars(tile).values()) for tile in tiles], spans]
        if name == 'barrier':
            tables[0] = immediate(tables[0], -1, -2) if rms else immediate(tables[0], 1, 2)
        if name in SLICED or name in DEFERRED:
            tables[0] = sliced(tables[0], name.startswith('prefix'), shape[1] if rms else None,
                               deferred=name in DEFERRED)
            args = (*args[:-1], len(tables[0]))
        assert 0 < extent < 2**31
        arrays = [torch.tensor(table, dtype=torch.int32) for table in tables]
        result[name] = (args, arrays, dict(plan_ns=now()-start, steps=tables[0],
                                         extent=extent, peak_bytes=plan.peak,
                                         tiles=[] if rms else tables[1]))
    assert result['pair'][2]['steps'] == result['assist'][2]['steps']
    return result


def test(lib, queue, shape, seed, smoke, set_threads):
    data, spans, truth = inputs(shape, seed)
    variants = plans(shape, spans)
    rms = spans is None
    extent = max(meta['extent'] for _, _, meta in variants.values())
    output, work, scales = [torch.empty(length+32) for length in (truth.numel(), extent, len(truth))]
    buffers = (output, work) if rms else (output, work, scales)
    assert max(tensor.numel() for tensor in (*buffers, *data)) < 2**31
    function = lib.project if rms else lib.attention
    calls = {name: (None if name == 'serial' else queue, int(name in ASSISTED),
                    STRIPE if name in DEFERRED else 0, *args,
                    *(tensor.data_ptr() for tensor in (*tables, *data, *buffers)))
             for name, (args, tables, _) in variants.items()}
    rng = random.Random(seed+sum(shape))
    calls['library'] = calls['serial']
    names = list(calls)
    record = dict(shape=shape, plans={name: entry[2] for name, entry in variants.items()},
                  error={}, rounds=[], arena_bytes=4*extent)
    record['plans']['library'] = record['plans']['serial']

    def run(check=False):
        rng.shuffle(names)
        times, taken, snapshots, cuts = {}, {}, {}, {}
        for name in names:
            if check:
                for buffer in buffers:
                    buffer.fill_(math.nan)
            args = calls[name]
            if name == 'library':
                set_threads(2)
            start = now()
            taken[name] = function(*args)
            times[name] = now()-start
            if name in DEFERRED:
                cuts[name] = lib.take_cuts(queue)
            if name == 'library':
                set_threads(1)
            assert 0 <= taken[name] <= len(truth) and (name in ASSISTED or not taken[name])
            if check:
                assert all(buffer[-32:].isnan().all() for buffer in buffers)
                assert work[record['plans'][name]['extent']:].isnan().all()
                result = output[:-32].view_as(truth)
                assert result.dtype == torch.float32 and result.shape == truth.shape
                assert result.isfinite().all()
                error = (result.double()-truth).abs().max().item()
                assert error < 1e-4, (shape, name, error)
                record['error'][name] = max(error, record['error'].get(name, 0))
                snapshots[name] = result.view(torch.int32).clone()
        if check:
            for name in names:
                if name not in ('serial', 'library', 'alternate') or (not rms and name == 'serial'):
                    assert torch.equal(snapshots[name], snapshots['pair']), (shape, name)
        return dict(ns=times, taken=taken['assist'], barrier_taken=taken.get('barrier', 0),
                    by_method=taken, cuts=cuts)

    record['first'] = run(True)
    record['rounds'] = [run() for _ in range(2 if smoke else WARM+ROUNDS)]
    record['last'] = run(True)
    record['bitwise'] = True
    return record


def measure(root, seed):
    if not __debug__:
        raise RuntimeError('validation requires assertions')
    torch.set_num_threads(1)
    windows = os.name == 'nt'
    if windows:
        import scipy_openblas32
        directory = Path(scipy_openblas32.get_lib_dir())
        handle = os.add_dll_directory(str(directory))
        blas = ct.CDLL(str(directory/'libscipy_openblas.dll'))
    apple = sys.platform == 'darwin'
    suffix = 'dll' if windows else 'dylib' if apple else 'so'
    lib = ct.CDLL(str(root/f'portable.{suffix}'))
    if apple:
        config, core = 'Accelerate', 'system'
        assert os.environ['VECLIB_MAXIMUM_THREADS'] == '2'
        lib.set_blas_mode.argtypes = [ct.c_int]

        def set_threads(count):
            if not lib.set_blas_mode(count):
                raise RuntimeError('Accelerate rejected threading mode')
    else:
        if not windows:
            blas = lib
        prefix = 'scipy_openblas_' if windows else 'openblas_'

        def query(key, result_type):
            function = getattr(blas, prefix+'get_'+key)
            function.restype = result_type
            result = function()
            return result.decode() if result_type == ct.c_char_p else result

        config = query('config', ct.c_char_p)
        core = query('corename', ct.c_char_p)
        assert 'OpenBLAS 0.3.34' in config, config
        setter = getattr(blas, prefix+'set_num_threads')
        setter.argtypes, setter.restype = [ct.c_int], None

        def set_threads(count):
            setter(count)
            assert query('num_threads', ct.c_int) == count

    pointer, integer = ct.c_void_p, ct.c_int
    lib.create_queue.argtypes, lib.create_queue.restype = [integer], pointer
    lib.destroy_queue.argtypes, lib.destroy_queue.restype = [pointer], None
    lib.take_cuts.argtypes = [pointer]
    lib.project.argtypes = [pointer]+[integer]*6+[pointer]*6
    lib.attention.argtypes = [pointer]+[integer]*4+[pointer]*9
    result = dict(seed=seed, pid=os.getpid(), torch=torch.__version__, config=config,
                  core=core, threads=1, library_limit=2,
                  cpus=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                  grain=GRAIN, tests=[])
    if not seed:
        shapes = SMOKE.copy()
    elif os.environ.get('FOLDA_FRONTIER') == 'pull':
        assert seed in PULL_SEEDS
        shapes = PULL.copy()
    elif os.environ.get('FOLDA_FRONTIER') == '1':
        assert seed in FRONTIER_SEEDS
        shapes = FRONTIER.copy()
    else:
        assert seed in (*SEEDS, *HOLDOUT_SEEDS)
        shapes = (HOLDOUT if seed in HOLDOUT_SEEDS else SHAPES).copy()
    random.Random(seed).shuffle(shapes)
    start = now()
    queue = lib.create_queue(GRAIN)
    result['queue_ns'] = now()-start
    set_threads(1)
    try:
        for shape in shapes:
            print(seed, shape, flush=True)
            result['tests'].append(test(lib, queue, shape, seed, not seed, set_threads))
            (root/'raw'/f'{seed}.json').write_text(json.dumps(result)+'\n', encoding='utf8')
    finally:
        lib.destroy_queue(queue)
        if windows:
            handle.close()


if __name__ == '__main__':
    measure(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
