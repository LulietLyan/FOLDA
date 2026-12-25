"""Generate a single diagnostic llama binary with an invariant upstream backend."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/pipeline"))
from inject import install,table


def barriers(steps):
    """Join each submitted job immediately, leaving both GEMM order and tiles intact."""
    joins = {s[1]:s for s in steps if s[0]==2}
    result = []
    for s in steps:
        if s[0]!=2:
            result.append(s)
        if s[0]==1:
            result.append(joins.pop(s[1]))
    if joins or len(result)!=len(steps):
        raise ValueError("not a one-join-per-tile schedule")
    return result


def build(path):
    data = ROOT/"experiments/native/schedules.json"
    install(path,ROOT,data)
    src = path/"src"
    inc = src/"schedules.inc"
    blocked,selector = "",""
    for test in json.loads(data.read_text())["tests"]:
        if len(test["shape"])!=5:
            continue
        n = test["shape"][0]
        p = test["plans"]["joint"]
        steps = barriers(p["steps"])
        blocked += table(f"wait_{n}","Event",steps)
        blocked += (f'static Schedule blocked_{n}={{{n},{p["extent"]},{len(steps)},'
                    f'wait_{n},tiles_joint_{n},true}};\n')
        selector += f'if (n=={n} && !std::strcmp(mode,"blocked")) return &blocked_{n};\n'
    text = inc.read_text().replace("static Schedule *select_schedule",blocked+"static Schedule *select_schedule")
    inc.write_text(text.replace("return nullptr;",selector+"return nullptr;"))
    original = (src/"ggml.cpp").read_text()
    signature = original[original.index("ggml_tensor * folda_prefill("):].split("{",1)[0].strip()
    # Separate translation units keep the arithmetic and scheduling code unchanged.
    # Only the native unit has FOLDA_NATIVE. The rest of ggml always uses Apple BLAS.
    decls,branches = [],[]
    for name in ("library","scalar","native"):
        preamble = "#define FOLDA_NATIVE\n" if name=="native" else ""
        for symbol in ("folda_prefill","attention","project","create_queue","destroy_queue",
                       "take_cuts","set_blas_mode"):
            preamble += f"#define {symbol} audit_{name}_{symbol}\n"
        source = original.replace("#define FOLDA_VDSP\n","") if name=="scalar" else original
        (src/f"audit_{name}.cpp").write_text(preamble+source)
        entry = f"audit_{name}_folda_prefill"
        decls.append(signature.replace("folda_prefill",entry)+";")
        branches.append(f'if (!std::strcmp(kind,"{name}")) return {entry}(ctx,q,k,v,mask,scale);')
    (src/"ggml.cpp").write_text('#include "ggml.h"\n#include <cstring>\n#include <cstdlib>\n'+
        "\n".join(decls)+"\n"+signature+' {\nconst char* kind=std::getenv("FOLDA_AUDIT");\n'
        'if (!kind) std::abort();\n'+"\n".join(branches)+'\nstd::abort();\n}\n')
    with (src/"CMakeLists.txt").open("a") as f:
        f.write('''
target_sources(llama PRIVATE audit_library.cpp audit_scalar.cpp audit_native.cpp
    folda/gemm.cpp folda/gemm_sme.cpp)
set_source_files_properties(audit_library.cpp audit_scalar.cpp audit_native.cpp PROPERTIES
    COMPILE_OPTIONS "-ffp-contract=off;-fno-math-errno;-fno-fast-math")
set_source_files_properties(folda/gemm.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8-a+simd;-ffp-contract=off;-fno-fast-math")
set_source_files_properties(folda/gemm_sme.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sme;-ffp-contract=off;-fno-fast-math")
''')


if __name__=="__main__":
    build(Path(sys.argv[1]))
