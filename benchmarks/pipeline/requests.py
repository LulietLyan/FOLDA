"""Run in the pipeline work directory with the original and opt-in builds."""
from pathlib import Path
import json
import os
import subprocess
import sys

root = Path.cwd()
rows = json.loads((root/"requests.json").read_text())
modes = ["upstream", "joint", "wave", "sync128"]
out = root/"http"
out.mkdir()
for rep in range(2):
    chosen = [r for r in rows if r["request"] in (0,1+2*rep,2+2*rep)]
    assert len(chosen)==6
    for name in (modes if rep==0 else reversed(modes)):
        run = out/f"{rep}-{name}"
        run.mkdir()
        env = os.environ.copy()
        env.pop("FOLDA_PIPELINE",None)
        if name!="upstream":
            env["FOLDA_PIPELINE"]=name
        base = root if name=="upstream" else root/"integration"
        (run/"build").symlink_to(base/"build")
        (run/"qwen3-4b-f32.gguf").symlink_to(root/"qwen3-4b-f32.gguf")
        (run/"requests.json").write_text(json.dumps(chosen))
        print(run.name,flush=True)
        subprocess.run([sys.executable,"-B",str(root/"serve.py")],cwd=run,env=env,check=True)
        log = (run/"server/log").read_text()
        if name=="upstream":
            assert "FOLDA prefill" not in log
        else:
            for n in (128,512):
                assert log.count(f"FOLDA prefill n={n} ")>=3
        for r in map(json.loads,(run/"server/requests.jsonl").read_text().splitlines()):
            assert r["predicted"]==r["generated"]==16 and not r["truncated"]
            assert r["n"]==r["evaluated"] and not r["timings"]["cache_n"]
print("complete",flush=True)
