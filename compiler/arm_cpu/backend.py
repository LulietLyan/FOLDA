# Derived from triton-lang/triton-cpu, revision 8261cd0638ca4745bb14133ca586e3bce19654ef
# python/triton/backends/compiler.py and third_party/cpu/backend/compiler.py.
# Copyright 2018-2020 Philippe Tillet, 2020-2022 OpenAI. MIT, see ../LICENSE.triton.
"""CPU-only backend interface and stage registration, independent of libtriton."""
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
import hashlib
from .lowering import validate, schedule, emit_cpp


@dataclass(frozen=True)
class CPUTarget:
    arch: str = "aarch64"
    os: str = "macos"


class BaseBackend(metaclass=ABCMeta):
    def __init__(self, target: CPUTarget) -> None:
        self.target = target
        if not self.supports_target(target):
            raise ValueError(f"Unsupported target {target}")

    @staticmethod
    @abstractmethod
    def supports_target(target: CPUTarget):
        raise NotImplementedError

    @abstractmethod
    def parse_options(self, options: dict):
        raise NotImplementedError

    @abstractmethod
    def add_stages(self, stages: dict, options: object) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class CPUOptions:
    projection: str = "separate"
    library: str = "self"

    panel: bool = False
    loop: str = "columns"
    pad: int = 0
    handoff: str = "library"
    vector: str = "none"
    tasks: int = 1
    fuse_gate: bool = False

    def hash(self):
        hash_dict = dict(self.__dict__)
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class CPUBackend(BaseBackend):
    @staticmethod
    def supports_target(target: CPUTarget):
        return target.arch == "aarch64" and target.os == "macos"

    def parse_options(self, opts):
        args = {k: opts[k] for k in CPUOptions.__dataclass_fields__ if k in opts}
        if args.keys() != opts.keys():
            raise ValueError(f"Unknown options: {opts.keys()-args.keys()}")
        options = CPUOptions(**args)
        if type(options.tasks) is not int or options.tasks not in (1,2,4,8):
            raise ValueError("Expected 1, 2, 4 or 8 vector tasks")
        if type(options.fuse_gate) is not bool:
            raise ValueError("Expected boolean fuse_gate")
        if options.vector != "none":
            if options.vector not in ("blas", "stream", "tile"):
                raise ValueError("Unknown decode kernel")
            if (options.library not in ("self","accelerate") or options.projection != "separate"
                    or options.loop != "columns" or options.handoff != "library"
                    or type(options.pad) is not int or options.pad != 0
                    or type(options.panel) is not bool or (options.panel and options.vector!="tile")):
                raise ValueError("Incompatible decode schedule")
            if options.vector == "blas" and (options.tasks != 1 or options.fuse_gate):
                raise ValueError("System GEMV uses library scheduling")
            return options
        if options.tasks!=1 or options.fuse_gate:
            raise ValueError("Task options require a vector kernel")
        if options.library not in ('self','accelerate','mpgemm','maxmul'):
            raise ValueError("Unknown GEMM backend")
        if options.projection not in ('separate','joined','repack','sme32','sme64','paired'):
            raise ValueError("Unknown weight representation")
        native = options.projection in ("sme32", "sme64", "paired")
        if type(options.panel) is not bool or options.loop not in ("columns", "rows"):
            raise ValueError("Invalid panel or loop option")
        if not native and (options.panel or options.loop != "columns"):
            raise ValueError("Only SME kernels accept panel or loop options")
        if type(options.pad) is not int or options.pad < 0 or (options.pad and
                (options.projection not in ("joined","separate") or options.library!="accelerate")):
            raise ValueError("Only Accelerate accepts padded projection weights")
        if options.handoff not in ("library","repack","vertical","reverse"):
            raise ValueError("Unknown gate layout")
        if options.handoff!="library" and (
                not native or not options.panel or options.library not in ("self","accelerate")):
            raise ValueError("SME handoff needs panel weights and a supported backend")
        return options

    def add_stages(self, stages, options):
        stages["graph"] = lambda src, metadata: validate(src, metadata)
        if options.vector != "none":
            from .decode import schedule_vector, emit_vector
            stages["vector"] = lambda op, meta: schedule_vector(op, meta, options)
            stages["cpp"] = emit_vector
            return
        if options.projection in ("sme32", "sme64", "paired") or options.pad:
            from .projection import plan, emit
            stages["tiles"] = lambda op, meta: plan(op, meta, options)
            stages["cpp"] = emit
            return
        stages["schedule"] = lambda src, metadata: schedule(src, metadata, options)
        stages["cpp"] = lambda src, metadata: emit_cpp(src, metadata)
