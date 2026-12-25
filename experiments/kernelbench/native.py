"""Compile each distinct emitted program once, retaining the source and assembly."""
import ctypes as ct
import gzip
from pathlib import Path
import subprocess

def build(tag, source, signature):
    base = Path("raw")/tag
    cpp = base.with_suffix(".cpp")
    lib = base.with_suffix(".dylib")
    asm = base.with_suffix(".s")
    if not lib.exists():
        cpp.write_text('#define ACCELERATE_NEW_LAPACK\n#include <cstdlib>\n#include "folda/blocked.h"\nusing namespace folda;\n' + source)
        commands = [["clang++","-O3","-std=c++20","-mcpu=apple-m4","-mllvm",
                     "-prefetch-distance=0","-Wall","-Werror","-I.","-S",str(cpp),"-o",str(asm)],
                    ["clang++","-mcpu=apple-m4","-dynamiclib",str(asm),"-framework","Accelerate","-o",str(lib)]]
        base.with_suffix(".cmd").write_text("".join(" ".join(c)+"\n" for c in commands))
        for cmd in commands:
            subprocess.run(cmd, check=True)
        base.with_suffix(".s.gz").write_bytes(gzip.compress(asm.read_bytes()))
        asm.unlink()
    handle = ct.CDLL(str(lib.resolve()))
    for name,(nints,nptrs) in signature.items():
        fn = getattr(handle,name)
        fn.argtypes = [ct.c_int]*nints + [ct.c_void_p]*nptrs
        fn.restype = None
    return handle
