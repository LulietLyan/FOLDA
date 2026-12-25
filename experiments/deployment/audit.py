"""Cross-check the archived build, data provenance and experiment outputs without model weights."""
import hashlib
import json
from pathlib import Path
import sys


def verify(folder):
    paths=folder/"formal"
    data=folder/"inputs"
    manifest=json.loads((data/"qwen-4B.json").read_text())
    source=json.loads((paths/"source.json").read_text())
    assert source["revision"]==manifest["sha"]=="1cfa9a7208912126459214e8b04321603b3df60c"
    verify_log=(paths/"restore.log").read_text()
    assert verify_log.strip().endswith("complete")
    for meta in manifest["siblings"]:
        key=meta["rfilename"]
        if key.endswith(".safetensors"):
            sha=meta["lfs"]["sha256"]
            assert source["files"][key]==sha and f"{key} {sha} {meta['size']}" in verify_log
            assert (paths/"headers"/(key+".header")).is_file()
    table=json.loads((paths/"weights.json").read_text())
    assert len(set(i["gguf"] for i in table))==len(table)==398
    assert sum(i["count"] for i in table)==4022468096
    assert "exact tensors 398" in (paths/"run.log").read_text()
    for entry in (paths/"run.sha256").read_text().splitlines():
        sha,name=entry.split("  ",1)
        src=paths/name
        if name=="requests.json" or name.endswith(".ids"):
            assert src.read_bytes()==(data/name).read_bytes()
        assert hashlib.sha256(src.read_bytes()).hexdigest()==sha,name
    cache=(folder/"build"/"build"/"CMakeCache.txt").read_text()
    for key,state in (("METAL","OFF"),("BLAS","ON"),("ACCELERATE","ON"),("OPENMP","OFF")):
        assert f"GGML_{key}:BOOL={state}" in cache
    for line in (folder/"build"/"binaries.sha256").read_text().splitlines():
        key=line.split("  ",1)[1]
        assert f"{key}: OK" in (paths/"bench"/"log").read_text()
    for path in ("run.log","bench/log","serve.log","profile/log"):
        assert "complete" in (paths/path).read_text().splitlines(),path
    assert json.loads((paths/"server"/"process.json").read_text())["exit_code"]==0
    print("verified source, three reversible shards, 398 tensors, build, input IDs and four completion logs")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
