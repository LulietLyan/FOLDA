# Adapted from python/triton/compiler/compiler.py in triton-lang/triton-cpu.
# Copyright 2018-2020 Philippe Tillet, 2020-2022 OpenAI. MIT, see ../LICENSE.triton.
"""Offline compilation. No JIT cache, device detection or Python runtime on target."""
from .backend import CPUBackend, CPUTarget


def compile(src, target=CPUTarget(), options=None):
    backend = CPUBackend(target)
    options = backend.parse_options(dict(options or {}))
    stages = dict()
    backend.add_stages(stages, options)
    metadata = {"target": target.arch, "os": target.os, "stages": []}
    module = src
    for ext, compile_ir in stages.items():
        next_module = compile_ir(module, metadata)
        metadata["stages"].append(ext)
        module = next_module
    return module, metadata
