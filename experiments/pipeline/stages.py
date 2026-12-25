"""Separate server processes by length, plus a synchronized teacher-forced decode."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT/"experiments/deployment"
WEIGHTS = "qwen3-4b-f32.gguf"
MODES = ("upstream", "joint", "sync128")


def run(base, output):
    base, output = base.resolve(), output.resolve()
    output.mkdir()
    rows = json.loads((base/"requests.json").read_text())
    env = dict(os.environ, OMP_NUM_THREADS="4", VECLIB_MAXIMUM_THREADS="4")
    env.pop("FOLDA_MODEL", None)
    env.pop("FOLDA_PIPELINE", None)
    env.pop("FOLDA_TRACE", None)
    subprocess.run(["shasum","-a","256","-c","model.sha256"],
                   cwd=(base/WEIGHTS).resolve().parent, check=True)
    header = base/"integration/llama-src/src/schedules.inc"
    print("schedule", hashlib.sha256(header.read_bytes()).hexdigest(),flush=True)
    for kind, folder in (("upstream",base), ("custom",base/"integration")):
        cmd = ["clang++","-O3","-std=c++17","-Illama-src/include","-Illama-src/ggml/include",
               str(DEPLOY/"profile.cpp"),"-Lbuild/bin","-lllama","-lggml-base",
               "-Wl,-rpath,"+str((folder/"build/bin").resolve()),"-o",str(output/kind)]
        print(cmd, flush=True)
        subprocess.run(cmd, cwd=folder, check=True)
    for n in (128, 512):
        requests = [r for r in rows if r["n"]==n and 0<=r["request"]<=4]
        assert sorted(r["request"] for r in requests) == list(range(5))
        for mode in (MODES if n==128 else reversed(MODES)):
            print("begin",n,mode,flush=True)
            run = output/f"{n}-{mode}"
            run.mkdir()
            (run/"profile").mkdir()
            source = base if mode=="upstream" else base/"integration"
            (run/"build").symlink_to(source/"build")
            for f in (WEIGHTS, f"{n}.ids"):
                (run/f).symlink_to(base/f)
            (run/"requests.json").write_text(json.dumps(requests))
            settings = env if mode=="upstream" else dict(env, FOLDA_PIPELINE=mode)
            subprocess.run([sys.executable,"-B",str(DEPLOY/"serve.py")],
                           cwd=run, env=settings, check=True)
            binary = output/("upstream" if mode=="upstream" else "custom")
            with (run/"trace.log").open("x") as log:
                subprocess.run([str(binary),"4",str(n),"2"],cwd=run,env=settings,
                               check=True,stdout=log,stderr=subprocess.STDOUT)
            subprocess.run(["sysctl","vm.swapusage"], check=True)
            subprocess.run(["vm_stat"], check=True)
    print("complete")


if __name__ == "__main__":
    run(*map(Path,sys.argv[1:]))
