"""Process-local tuning of one group of frozen readouts on a CPU."""
from random import Random
from statistics import median
from time import perf_counter_ns

import torch

from .demand_groups import ReadoutSearch


class ReadoutTuner:
    """Reuse only the execution mode. Each graph proves its own dependencies.

    Use one tuner per fixed CPU, library build and affinity. The measured scope
    is the entire readout group including the FP64 input conversion and decoding.
    """
    def __init__(self):
        self._modes = {}

    def select(self, search: ReadoutSearch, x):
        search.module._check_input(x)
        key = (*x.shape,search.count,search.space.width,torch.get_num_threads())
        options = tuple(search.options(search.full))
        if key in self._modes:
            mode = self._modes[key]
            if mode not in options:
                raise ValueError("cached mode cannot implement this group")
            return mode, {}
        programs = {kind:search.build(((search.full,kind),)) for kind in options}
        samples = {kind:[] for kind in options}
        rng = Random(19763)
        order = list(options)
        for _ in range(26):
            rng.shuffle(order)
            for kind in order:
                fn = programs[kind]
                start = perf_counter_ns()
                result = fn(x)
                samples[kind].append(perf_counter_ns()-start)
                del result
        mode = min(options,key=lambda k:median(samples[k][5:]))
        self._modes[key] = mode
        return mode,samples

    def build(self, search: ReadoutSearch, x):
        mode,_ = self.select(search,x)
        return search.build(((search.full,mode),))
