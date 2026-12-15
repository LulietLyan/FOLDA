"""Single-slot local HTTP latency, one server per campaign. No client-side text work."""
import http.client
import json
import os
from pathlib import Path
import resource
import socket
import sys
import subprocess
import time

now = time.perf_counter_ns
HOST = "127.0.0.1"
TIMEOUT = int(os.environ.get("FOLDA_TIMEOUT", "120"))


def request(port,row):
    payload = json.dumps(dict(prompt=row["ids"],stream=True,n_predict=16,return_tokens=True,
                              cache_prompt=False,temperature=0,ignore_eos=True,seed=7619)).encode()
    client = http.client.HTTPConnection(HOST,port,timeout=TIMEOUT)
    start = now()
    client.request("POST","/completion",body=payload,headers={"Content-Type":"application/json"})
    response = client.getresponse()
    if response.status!=200:
        raise RuntimeError(response.read()[:500])
    events = []
    final = None
    for line in response:
        if not line.startswith(b"data:"):
            continue
        elapsed = now()-start
        item = json.loads(line[5:])
        if item.get("stop"):
            final = item
            break
        events.append([elapsed,item.get("tokens",[])])
    client.close()
    if not final or not events:
        raise RuntimeError("incomplete stream")
    tokens = [x for _,ids in events for x in ids]
    first = next(t for t,ids in events if ids)
    result = dict(n=row["n"],request=row["request"],events=events,ttft_ns=first,end_ns=elapsed,
                  timings=final["timings"],evaluated=final["tokens_evaluated"],
                  predicted=final["tokens_predicted"],truncated=final["truncated"],
                  generated=len(tokens),cache=final.get("tokens_cached"))
    print(row["n"],row["request"],result["timings"],len(tokens),flush=True)
    return result


def main():
    root = Path("server")
    root.mkdir()
    with socket.socket() as sock:
        sock.bind((HOST,0))
        port = sock.getsockname()[1]
    cmd = ["build/bin/llama-server","-m",os.environ.get("FOLDA_MODEL","qwen3-4b-f32.gguf"),"--host",HOST,"--port",str(port),
           "-ngl","0","-dev","none","-nkvo","--no-op-offload","-ctk","f32","-ctv","f32",
           "-fa","off","-t","4","-tb","4","-c","1024","-b","512","-ub","512",
           "-np","1","--no-cache-prompt","--cache-ram","0","-fit","off","--perf","--no-warmup"]
    if TIMEOUT!=120:
        cmd.extend(["--timeout",str(TIMEOUT)])
    (root/"command.json").write_text(json.dumps(cmd))
    start = now()
    with (root/"log").open("wb") as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=log,env={**os.environ,"VECLIB_MAXIMUM_THREADS":"4",
                                                            "OMP_NUM_THREADS":"4"})
        try:
            for _ in range(max(600,10*TIMEOUT) if TIMEOUT!=120 else 600):
                if proc.poll() is not None:
                    raise RuntimeError("server exited during startup")
                client = http.client.HTTPConnection(HOST,port,timeout=2)
                try:
                    client.request("GET","/health")
                    if client.getresponse().status==200:
                        break
                except OSError:
                    pass
                finally:
                    client.close()
                time.sleep(.1)
            else:
                raise TimeoutError("server health check")
            ready = now()-start
            rows = json.loads(Path("requests.json").read_text())
            with (root/"requests.jsonl").open("x") as out:
                for row in sorted(rows,key=lambda x:x["request"]!=0):
                    result = request(port,row)
                    print(json.dumps(result),file=out,flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    (root/"process.json").write_text(json.dumps(dict(ready_ns=ready,peak_rss_bytes=usage.ru_maxrss*(1024 if sys.platform.startswith("linux") else 1),
                                                    exit_code=proc.returncode)))
    print("complete")


if __name__=="__main__":
    main()
