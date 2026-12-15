"""Parallel resumable fetch of official Qwen3 shards with pinned SHA256 and git blob checks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
import os
import subprocess
import sys
import time

PIN = "1cfa9a7208912126459214e8b04321603b3df60c"
MODEL = "Qwen/Qwen3-4B"
CHUNK = 32*1024**2


def mirror(name, host):
    if host=="modelscope":
        return f"https://modelscope.cn/models/{MODEL}/resolve/master/{name}"
    return f"https://{host}/{MODEL}/resolve/{PIN}/{name}"


def chunk(folder,meta,index,hosts):
    name,size = meta["rfilename"],meta["size"]
    lo = CHUNK*index
    hi = min(size,lo+CHUNK)-1
    out = folder/(name+f".part{index:04d}")
    if out.is_file() and out.stat().st_size==hi-lo+1:
        return
    for attempt in range(5):
        host = hosts[attempt%len(hosts)]
        cmd = ["curl","-fsSL","--connect-timeout","12","--max-time","200",
               "-o",str(out)+".tmp","--range",f"{lo}-{hi}",mirror(name,host)]
        if subprocess.run(cmd).returncode==0:
            temp = Path(str(out)+".tmp")
            if temp.stat().st_size==hi-lo+1:
                temp.replace(out)
                print(time.time(),name,index,host,flush=True)
                return
        time.sleep(1+attempt)
    raise IOError(f"range {name}/{index} unavailable")


def digest(path,meta):
    sha=hashlib.sha256()
    git=hashlib.sha1(f"blob {meta['size']}".encode()+bytes(1))
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024**2),b""):
            sha.update(block)
            if "lfs" not in meta:
                git.update(block)
    ok=sha.hexdigest()==meta["lfs"]["sha256"] if "lfs" in meta else git.hexdigest()==meta["blobId"]
    if not ok or path.stat().st_size!=meta["size"]:
        raise ValueError(f"invalid pinned artifact {path}")
    return sha.hexdigest()


def fetch(manifest, folder, hosts):
    if manifest["sha"]!=PIN:
        raise ValueError("unexpected revision")
    folder.mkdir(parents=True,exist_ok=True)
    files=[m for m in manifest["siblings"] if m["rfilename"].endswith((".json",".safetensors","merges.txt"))]
    assert all(Path(m["rfilename"]).name==m["rfilename"] for m in files)
    tasks=[]
    hashes={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for m in sorted(files,key=lambda m:m["size"]):
            if not (folder/m["rfilename"]).exists():
                for i in range((m["size"]+CHUNK-1)//CHUNK):
                    tasks.append(pool.submit(chunk,folder,m,i,hosts))
        for task in as_completed(tasks):
            task.result()
    for m in files:
        name=m["rfilename"]
        target=folder/name
        if not target.exists():
            temp=folder/(name+".tmp")
            with temp.open("wb") as dst:
                for i in range((m["size"]+CHUNK-1)//CHUNK):
                    part=folder/(name+f".part{i:04d}")
                    dst.write(part.read_bytes())
            hashes[name]=digest(temp,m)
            temp.rename(target)
            for i in range((m["size"]+CHUNK-1)//CHUNK):
                (folder/(name+f".part{i:04d}")).unlink()
        else:
            hashes[name]=digest(target,m)
        print("verified",name,hashes[name],flush=True)
    (folder/"source.json").write_text(json.dumps(dict(model=MODEL,revision=PIN,files=hashes),indent=2))
    print("complete")


if __name__=="__main__":
    fetch(json.loads(Path(sys.argv[1]).read_text(encoding="utf8")), Path(sys.argv[2]), sys.argv[3].split(","))
