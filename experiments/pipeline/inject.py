"""Generate frozen schedules and wire the opt-in experiment into a fresh source copy."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def table(name, kind, data):
    return f"static const {kind} {name}[]={{" + ",".join(
        "{" + ",".join(map(str, row)) + "}" for row in data) + "};\n"


def partitions(policy,n):
    """Reconstruct legal events from boundaries. Never inject external offsets."""
    if not policy or "partitions" not in policy:
        return {}
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"compiler/folda"))
    from row_range import Domain
    d = Domain(n,4,policy["tile"],policy["slot"])
    result = {}
    for label,cuts in policy["partitions"][str(n)].items():
        if label not in {prefix+kind+str(i) for prefix in ("","bank","old")
                         for kind in ("free","equal","pair") for i in (0,1)}:
            raise ValueError("unrecognized partition name")
        if not isinstance(cuts,list) or len(cuts)>d.rows or d.slot>=2**28:
            raise ValueError("invalid partition")
        pipeline = label.endswith("1")
        result[label] = (d.lower(cuts,pipeline),pipeline)
    return result


def emit(source,policy=None):
    if policy is not None:
        if (policy["source"]!=hashlib.sha256(source.read_bytes()).hexdigest() or
                policy["backend"]!="native" or policy["groups"]!=8 or policy["workers"]!=4):
            raise ValueError("incompatible Qwen3 deployment policy")
    code = ""
    match = ""
    tests = {t["shape"][0]:t for t in json.loads(source.read_text())["tests"] if len(t["shape"])==5}
    if policy and "partitions" in policy:
        if not policy["partitions"] or policy["choices"].keys()!=policy["partitions"].keys():
            raise ValueError("missing schedule")
        for key in policy["partitions"]:
            n = int(key)
            if str(n)!=key or not 2<=n<=512 or not policy["partitions"][key]:
                raise ValueError("unsupported single-batch prefix")
            tests.setdefault(n,None)
    for n,test in tests.items():
        active = policy is not None and ("partitions" not in policy or str(n) in policy["partitions"])
        generated = partitions(policy,n) if active else {}
        if active:
            choice = policy["choices"][str(n)]
            if choice not in (generated if generated else ("joint","wave","sync128")):
                raise ValueError("invalid automatic schedule")
            match += (f'#ifdef FOLDA_NATIVE\nif (n=={n} && !std::strcmp(mode,"auto")) '
                      f'return &{choice}_{n};\n#endif\n')
        modes = {key:(test["plans"][key],key!="sync128") for key in ("joint","wave","sync128")} if test else {}
        for mode,(p,pipeline) in {**modes,**generated}.items():
            name = f"{mode}_{n}"
            code += table("steps_"+name, "Event", p["steps"])
            code += table("tiles_"+name, "Tile", p["tiles"])
            flag = "true" if pipeline else "false"
            if mode.startswith("bank"):
                flag += ",true"
            code += (f"static Schedule {name}={{{n},{p['extent']},{len(p['steps'])},"
                     f"steps_{name},tiles_{name},{flag}}};\n")
            match += f'if (n=={n} && !std::strcmp(mode,"{mode}")) return &{name};\n'
    return code + "static Schedule *select_schedule(const char *mode,int n) {\n" + match + "return nullptr;\n}\n"


def install(folder, project, data, policy=None):
    src = folder / "src"
    graph = src / "llama-graph.cpp"
    original = graph.read_bytes()
    if hashlib.sha256(original).hexdigest() != "be7e242da2b32e509edf30254a60beb4c3efc98647cd5f1b3d37f9b83b1aa2a7":
        raise ValueError("requires unmodified llama.cpp 0da2b84")
    signature = "ggml_tensor * folda_prefill(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, float);"
    target = "ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);"
    replacement = """ggml_tensor * kqv = nullptr;
        if (model.arch == LLM_ARCH_QWEN3 && !bias && !sinks && !v_mla && !k_scale && !v_scale &&
            !hparams.attn_soft_cap && hparams.f_max_alibi_bias == 0.0f) {
            kqv = folda_prefill(ctx0,q,k,v,kq_mask,kq_scale);
        }
        if (!kqv) kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);"""
    text = original.decode()
    if text.count(target)!=1:
        raise ValueError("unexpected graph source")
    (src/"schedules.inc").write_text(emit(data,policy))
    for f in ("experiments/pipeline/ggml.cpp","experiments/pipeline/portable.cpp","compiler/folda/row_queue.h",
              "compiler/folda/gemm.h","compiler/folda/gemm.cpp","compiler/folda/gemm_sme.cpp"):
        dest = src / (Path("folda")/Path(f).name if f.startswith("compiler/") else Path(f).name)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(project/f, dest)
    graph.write_text(text.replace('#include "llama-graph.h"', '#include "llama-graph.h"\n'+signature).replace(target,replacement))
    with (src/"CMakeLists.txt").open("a") as out:
        out.write('\ntarget_sources(llama PRIVATE ggml.cpp)\n')
        out.write('set_source_files_properties(ggml.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-math-errno")\n')
        out.write('''if(FOLDA_NATIVE)
    target_compile_definitions(llama PRIVATE FOLDA_NATIVE)
    target_sources(llama PRIVATE folda/gemm.cpp folda/gemm_sme.cpp)
    set_source_files_properties(folda/gemm.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8-a+simd;-ffp-contract=off")
    set_source_files_properties(folda/gemm_sme.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sme;-ffp-contract=off")
elseif(APPLE)
    target_link_libraries(llama PRIVATE "-framework Accelerate")
else()
    target_include_directories(llama PRIVATE "${BLAS_INCLUDE_DIRS}")
    target_link_libraries(llama PRIVATE "${FOLDA_PRIVATE_BLAS}")
    target_link_options(llama PRIVATE "-Wl,--exclude-libs,libopenblas.a")
endif()
''')


if __name__=="__main__":
    if len(sys.argv) not in (3,4):
        raise SystemExit("expected llama-src schedules.json [native-policy.json]")
    policy = json.loads(Path(sys.argv[3]).read_bytes()) if len(sys.argv)==4 else None
    install(Path(sys.argv[1]),Path(__file__).resolve().parents[2],Path(sys.argv[2]),policy)
