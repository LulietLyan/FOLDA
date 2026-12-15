"""Verify the frozen portable screen before exporting any comparisons."""
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

from portable import (DEFERRED, FRONTIER, FRONTIER_SEEDS, GRAIN, HOLDOUT, HOLDOUT_SEEDS,
                      PULL, PULL_SEEDS, ROUNDS, SEEDS, SHAPES, SLICED, STRIPE, WARM, immediate)


def check_frontier(plans, shape):
    rms = len(shape) == 3
    join = -2 if rms else 2
    reference = plans['assist']
    for name in plans.keys() & set(SLICED + DEFERRED):
        assert plans[name]['extent'] == reference['extent']
        assert plans[name]['tiles'] == reference['tiles']
    split, prefix = plans['split']['steps'], plans['prefix']['steps']
    if 'pull' in plans:
        for name in DEFERRED:
            assert plans[name]['steps'] == reference['steps']
    else:
        assert split == plans['split_wait']['steps']
        assert prefix == plans['prefix_wait']['steps']
    assert [step for step in prefix if step[0] != join] == [step for step in split if step[0] != join]
    expected = []
    for step in reference['steps']:
        if step[0] != join:
            continue
        rows = step[2 if rms else 3]
        for first in range(0, rows, STRIPE):
            bound = step.copy()
            bound[2 if rms else 3] = min(first+STRIPE, rows)
            expected.append(bound)
    assert [step for step in prefix if step[0] == join] == expected
    assert [step for step in split if step[0] == join] == [
        step for step in reference['steps'] if step[0] == join]


def verify(root):
    for name in ('all.sha256', 'raw/source.sha256'):
        for line in (root/name).read_text().splitlines():
            digest, path = line.split(maxsplit=1)
            assert sha256((root/path).read_bytes()).hexdigest() == digest, path
    runs = []
    seeds, shapes = SEEDS, SHAPES
    if (root/'raw'/f'{HOLDOUT_SEEDS[0]}.json').exists():
        seeds, shapes = HOLDOUT_SEEDS, HOLDOUT
    if (root/'raw'/f'{FRONTIER_SEEDS[0]}.json').exists():
        seeds, shapes = FRONTIER_SEEDS, FRONTIER
    if (root/'raw'/f'{PULL_SEEDS[0]}.json').exists():
        seeds, shapes = PULL_SEEDS, PULL
    assert {int(path.stem) for path in (root/'raw').glob('*.json')} == {0, *seeds}
    devices = set()
    for seed in seeds:
        data = json.loads((root/'raw'/f'{seed}.json').read_text())
        assert data['seed'] == seed and data['grain'] == GRAIN
        assert data['threads'] == 1 and data['library_limit'] == 2
        assert data['cpus'] is None or len(data['cpus']) == 2
        devices.add((data['config'], data['core'], data['torch'], tuple(data['cpus'] or ())))
        tests = {tuple(test['shape']): test for test in data['tests']}
        assert len(data['tests']) == len(tests) and tests.keys() == set(shapes)
        runs.append(tests)
    assert len(devices) == 1
    print(data['config'], data['core'], data['cpus'])
    if data['config'] == 'Accelerate':
        load = (root/'raw/load.txt').read_text().splitlines()
        maximum = max(float(row.split()[2]) for row in load)
        print('load', maximum, 'interference' if maximum >= 100 else 'below threshold')
    return runs, shapes


def summarize(root):
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    runs, shapes = verify(root)
    rows = []
    frontier = shapes in (FRONTIER, PULL)
    deferred = shapes == PULL
    target = 'pull' if deferred else 'prefix' if frontier else 'assist'
    barrier = 'barrier' in runs[0][shapes[0]]['plans']
    assert shapes != HOLDOUT or barrier
    comparisons = {}
    for shape in shapes:
        tests = [run[shape] for run in runs]
        methods = ['pair', 'assist', 'alternate', 'serial', 'library']
        if barrier:
            methods.append('barrier')
        if deferred:
            methods.extend(('split', 'prefix', *DEFERRED))
        elif frontier:
            methods.extend(SLICED)
        elif len(shape) == 5 and shape[0]*shape[1] > 256:
            methods.extend(['low', 'recent', 'ring'])
        for test in tests:
            plans = test['plans']
            assert test['bitwise'] and set(methods) == plans.keys() == test['error'].keys()
            assert all(0 <= error < 1e-4 for error in test['error'].values())
            assert len(test['rounds']) == WARM+ROUNDS
            assert plans['pair']['steps'] == plans['assist']['steps']
            assert plans['pair']['extent'] == plans['assist']['extent']
            if frontier:
                check_frontier(plans, shape)
            if barrier:
                codes = (-1, -2) if len(shape) == 3 else (1, 2)
                assert plans['barrier']['steps'] == immediate(plans['pair']['steps'], *codes)
            if 'recent' in methods:
                traces = [plans[name] for name in ('low', 'recent', 'ring')]
                for plan in traces:
                    assert plan['extent'] == traces[0]['extent']
                    assert plan['tiles'] == traces[0]['tiles']
                    assert [step[:4] for step in plan['steps']] == [step[:4] for step in traces[0]['steps']]
            for trial in [test['first'], *test['rounds'], test['last']]:
                assert trial['ns'].keys() == plans.keys() and min(trial['ns'].values()) > 0
                if deferred:
                    maximum = len(plans['prefix']['steps'])-len(plans['split']['steps'])
                    assert trial['cuts'].keys() == set(DEFERRED)
                    assert all(0 <= count <= maximum for count in trial['cuts'].values())
        samples = {name: [median(trial['ns'][name] for trial in test['rounds'][WARM:])/1e6
                          for test in tests] for name in methods}
        for reference in ('pair', 'alternate', 'serial', 'library', 'barrier', 'assist', 'split', 'prefix'):
            if reference == target:
                continue
            if reference not in samples:
                continue
            if reference == 'barrier' and plans['barrier']['steps'] == plans['assist']['steps']:
                continue
            ratio = median(samples[reference])/median(samples[target])
            comparisons.setdefault(reference, []).append(ratio)
        claimed = median(trial['taken'] for test in tests for trial in test['rounds'][WARM:])
        delayed = median(trial.get('barrier_taken', 0) for test in tests for trial in test['rounds'][WARM:])
        print(shape, 'assist rows', claimed, ' '.join(f'{name} {median(values):.4f}'
                                                 for name, values in samples.items()))
        for name, values in samples.items():
            base = 'low' if name in ('recent', 'ring') else 'pair'
            if frontier:
                base = {'prefix': 'split', 'prefix_wait': 'split_wait', 'pull': 'assist'}.get(name, base)
            taken = {'assist': claimed, 'barrier': delayed}.get(name, 0)
            if name in SLICED + DEFERRED:
                taken = median(trial['by_method'][name] for test in tests
                               for trial in test['rounds'][WARM:])
            rows.append(dict(shape='x'.join(map(str, shape)), method=name, ms=median(values),
                             base=base, ratio=median(samples[base])/median(values),
                             wins=sum(value < ref for value, ref in zip(values, samples[base])),
                             claimed=taken,
                             plan_us=median(test['plans'][name]['plan_ns'] for test in tests)/1e3,
                             first_ms=median(test['first']['ns'][name] for test in tests)/1e6,
                             max_abs=max(test['error'][name] for test in tests),
                             process_ms='|'.join(map(str, values))))
            if deferred:
                cuts = [trial['cuts'].get(name, 0) for test in tests for trial in test['rounds'][WARM:]]
                rows[-1].update(median_cuts=median(cuts), calls_with_cuts=sum(count > 0 for count in cuts))
    main = ('prefix', 'prefix_wait') if frontier else ('assist', 'recent')
    for name in (DEFERRED if deferred else main):
        selected = [row for row in rows if row['method'] == name]
        print(name, 'speedup', geometric_mean(row['ratio'] for row in selected),
              'wins', [row['wins'] for row in selected])
    for reference, ratios in comparisons.items():
        print(target, 'vs', reference, 'shapes', len(ratios), 'speedup', geometric_mean(ratios))
    print('maximum absolute error', max(row['max_abs'] for row in rows))
    with (root/'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    for folder in sys.argv[1:]:
        summarize(Path(folder))
