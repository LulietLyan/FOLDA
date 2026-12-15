"""Validate and tabulate CPU-only Qwen3-4B baselines. Times from raw records."""
import argparse
import array
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


LENGTHS=(128,512)
VOCAB=151936
LAYERS=36
TOL=1.e-4


def check(ok,what):
    if not ok:
        raise ValueError(what)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(path,records):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def read_usage(path):
    result={}
    text=path.read_text()
    for label,name in [("maximum resident set size","max_rss_bytes"),("page faults","faults"),
                       ("swaps","swaps"),("instructions retired","instructions"),
                       ("cycles elapsed","cycles"),("peak memory footprint","footprint_bytes")]:
        hit=re.search(r"^\s*(\d+)\s+"+label+"\s*$",text,re.MULTILINE)
        result[name]=int(hit[1]) if hit else None
    check(result["max_rss_bytes"] is not None,path)
    return result


def bench_row(record,phase,threads,count,repeats):
    r=record
    check(r["n_gpu_layers"]==0 and not r["gpu_info"] and r["devices"]=="none"
          and r["no_kv_offload"] and r["no_op_offload"] and not r["flash_attn"],"CPU flags")
    check(r["type_k"]==r["type_v"]=="f32" and r["model_size"]==4*r["model_n_params"]==16089872384,
          "Qwen3-4B model and KV precision")
    check(r["n_threads"]==threads and r["n_batch"]==r["n_ubatch"]==512,"thread or batch mismatch")
    n=r["n_prompt"] if phase=="pp" else r["n_depth"]
    items=n if phase=="pp" else count
    check((r["n_prompt"],r["n_depth"],r["n_gen"])==((n,0,0) if phase=="pp" else (0,n,count)),"benchmark mode")
    check(len(r["samples_ns"])==repeats and all(isinstance(x,int) and x>0 for x in r["samples_ns"]),"samples")
    return n,[x/1.e6/items for x in r["samples_ns"]]


def benchmark(root):
    result=[]
    usage=[]
    for t in (1,4):
        for phase in ("pp","tg"):
            times={n:[] for n in LENGTHS}
            for repeat in (1,2):
                name=root/"bench"/f"{repeat}-{t}-{phase}"
                cases=rows(name.with_suffix(".jsonl"))
                seen=set()
                for r in cases:
                    n,samples=bench_row(r,phase,t,16,3)
                    check(n in times and n not in seen,"unexpected or duplicate length")
                    seen.add(n)
                    times[n].append(samples)
                check(seen==set(LENGTHS),"missing benchmark")
                usage.append(dict(phase=phase,threads=t,run=repeat,**read_usage(name.with_suffix(".log"))))
            for n,series in times.items():
                process=[median(x) for x in series]
                mean_time=median(process)
                result.append(dict(phase=phase,threads=t,n=n,ms_per_token=mean_time,tokens_per_second=1000/mean_time,
                                   first_ms=process[0],second_ms=process[1],
                                   min_ms=min(min(x) for x in series),max_ms=max(max(x) for x in series)))
    save(root/"benchmark.csv",result)
    save(root/"process.csv",usage)
    return result


def server(root):
    raw=rows(root/"server"/"requests.jsonl")
    expected={(n,i) for n in LENGTHS for i in range(9)}
    check(len(raw)==len(expected) and {(r["n"],r["request"]) for r in raw}==expected,"request coverage")
    for r in raw:
        timing=r["timings"]
        check(not r["truncated"] and r["n"]==r["evaluated"]==timing["prompt_n"] and timing["cache_n"]==0,
              "unexpected prompt reuse or length")
        check(r["predicted"]==timing["predicted_n"]==16,"generation length")
        stamps=[stamp for stamp,ids in r["events"] if ids]
        check(stamps and stamps==sorted(stamps) and stamps[0]==r["ttft_ns"] and stamps[-1]<=r["end_ns"],
              "invalid token stream")
    result=[]
    for n in LENGTHS:
        kept=[r for r in raw if r["n"]==n and r["request"]!=0]
        latency=[r["ttft_ns"]/1e6 for r in kept]
        ends=[r["end_ns"]/1e6 for r in kept]
        result.append(dict(n=n,requests=len(kept),first_ms=median(latency),max_first_ms=max(latency),
                           subsequent_ms=median((t-u)/15 for t,u in zip(ends,latency)),
                           request_ms=median(ends),max_request_ms=max(ends),
                           prompt_ms=median(r["timings"]["prompt_ms"] for r in kept),
                           incomplete_token_lists=sum(r["generated"]!=16 for r in kept)))
    save(root/"latency.csv",result)
    return result


def profile(root):
    by_layer=[]
    result=[]
    for n in LENGTHS:
        with (root/"profile"/f"4-{n}.csv").open() as f:
            records=list(csv.DictReader(f))
        check(len(records)==4*2*9,"trace record count")
        check(max(float(r["error"]) for r in records)==0,"logits changed in repeated or instrumented run")
        by_id={(int(r["repeat"]),int(r["probe"]),int(r["start"])):r for r in records}
        check(len(by_id)==len(records),"duplicate trace key")
        for phase,starts in (("pp",[0]),("tg",list(range(n,n+8)))):
            keys=[(rep,i) for rep in range(3) for i in starts]
            plain=[by_id[rep,0,i] for rep,i in keys]
            trace=[by_id[rep,1,i] for rep,i in keys]
            for r in plain+trace:
                check(int(r["count"])==(n if phase=="pp" else 1),"profile shape")
            labels=[f"{stage}{layer}" for layer in range(LAYERS) for stage in ("attn","ffn")]+["head"]
            check(all(0<sum(int(r[k]) for k in labels)<=int(r["ns"]) for r in trace),"timer interval mismatch")
            for layer in range(LAYERS):
                by_layer.append(dict(phase=phase,n=n,layer=layer,
                    attention_ms=median(int(r[f"attn{layer}"]) for r in trace)/1e6,
                    ffn_ms=median(int(r[f"ffn{layer}"]) for r in trace)/1e6))
            def fraction(label):
                return median(sum(int(r[k]) for k in labels if k.startswith(label))/int(r["ns"]) for r in trace)
            result.append(dict(phase=phase,n=n,samples=len(keys),
                plain_ms=median(int(r["ns"]) for r in plain)/1.e6,
                instrumented_ms=median(int(r["ns"]) for r in trace)/1.e6,
                overhead=median(int(y["ns"])/int(x["ns"])-1 for x,y in zip(plain,trace)),
                attention=fraction("attn"),ffn=fraction("ffn"),head=fraction("head"),
                other=1-fraction("")))
    save(root/"layers.csv",by_layer)
    save(root/"profile.csv",result)
    return result


def vector(path,code,count):
    check(sys.byteorder=="little","requires little endian")
    data=array.array(code)
    data.frombytes(path.read_bytes())
    check(len(data)==count and all(math.isfinite(x) for x in data),str(path))
    return data


def compare(a,b):
    check(len(a)==len(b)>0,"vector size")
    return max(abs(x-y) for x,y in zip(a,b))


def verify(root):
    result=[]
    for n in LENGTHS:
        f32=vector(root/"references"/f"{n}-upstream.bin","f",VOCAB*2)
        dense=vector(root/"references"/f"{n}-32.bin","f",VOCAB*2)
        f64=vector(root/"references"/f"{n}-64.bin","d",VOCAB*2)
        for i,offset in enumerate((0,8)):
            y=vector(root/"profile"/f"4-{n}-{offset}.bin","f",VOCAB)
            x,z,d=[v[i*VOCAB:(i+1)*VOCAB] for v in (f32,f64,dense)]
            a,b,gap=compare(x,y),compare(z,y),compare(x,z)
            argmax=lambda v:max(range(VOCAB),key=v.__getitem__)
            result.append(dict(n=n,step=offset,abs32=a,abs64=b,reference_gap=gap,
                               reference_conflict=gap>=2*TOL,strict=max(a,b)<TOL,
                               dense_vs_upstream=compare(d,x),dense_vs64=compare(d,z),
                               top1=argmax(y),top1_32=argmax(x),top1_64=argmax(z)))
    save(root/"validation.csv",result)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--steps",nargs="+",choices=["benchmark","server","profile","verify"])
    args=parser.parse_args()
    for stage in (args.steps or ["benchmark","server","profile","verify"]):
        for line in globals()[stage](args.root):
            print(stage,line)


if __name__=="__main__":
    main()
