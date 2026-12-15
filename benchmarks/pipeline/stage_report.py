"""Separate HTTP, synchronized decode, node observations and logit checkpoints."""
import csv
import hashlib
import math
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

from report import reference, save, read
from stages import MODES

DEST = Path(__file__).resolve().parents[2]/"results/pipeline"


def token_hash(tokens):
    data = json.dumps(tokens,separators=(",",":")).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def extract(root, formal):
    requests, nodes, timings, errors, prompts = [], [], [], [], []
    for n in (128,512):
        original = {}
        refs = [reference.vector(formal/"references"/f"{n}-{suffix}.bin",fmt,2*reference.VOCAB)
                for suffix,fmt in (("upstream","f"),("64","d"))]
        previous = {}
        for mode in MODES:
            folder = (root/str(n) if (root/str(n)).is_dir() else root)/f"{n}-{mode}"
            server = folder/"server"
            profile = folder/"profile"
            proc = json.loads((server/"process.json").read_text())
            log = (server/"log").read_text()
            active = mode!="upstream"
            command = json.loads((server/"command.json").read_text())
            for flag,value in {"-ngl":"0","-dev":"none","-ctk":"f32","-ctv":"f32","-fa":"off",
                               "-t":"4","-tb":"4","-c":"1024","-b":"512","-ub":"512","-np":"1",
                               "--cache-ram":"0"}.items():
                assert command[command.index(flag)+1]==value
            assert {"-nkvo","--no-op-offload","--no-cache-prompt"}<=set(command)
            assert proc["exit_code"]==0
            assert log.count(f"FOLDA prefill n={n} ") == 5*active
            inputs = {r["request"]:r["ids"] for r in json.loads((folder/"requests.json").read_text())}
            for r in reference.rows(server/"requests.jsonl"):
                req = r["request"]
                assert n==r["n"]==r["evaluated"]==r["timings"]["prompt_n"]
                assert r["generated"]==r["predicted"]==16 and not r["truncated"] and not r["timings"]["cache_n"]
                tokens = [x for _,ids in r["events"] for x in ids]
                assert len(tokens)==16 and len(inputs[req])==n
                if not active:
                    original[req] = inputs[req],tokens
                assert inputs[req]==original[req][0]
                requests.append(dict(length=n,mode=mode,request=req,prompt_ms=r["timings"]["prompt_ms"],
                                     first_ns=r["ttft_ns"],end_ns=r["end_ns"],same=tokens==original[req][1],
                                     prompt_sha256=token_hash(inputs[req]),output_sha256=token_hash(tokens),
                                     ready_ns=proc["ready_ns"],rss=proc["peak_rss_bytes"]))
            with (profile/f"4-{n}.graph").open() as f:
                graph = list(csv.reader(f))
            assert sum(r[1]=="CUSTOM" for r in graph)==36*active
            for i in range(36):
                for tag in ("Qcur","Kcur","Vcur","ffn_gate","ffn_up"):
                    assert sum(r[0]==f"{tag}-{i}" and r[1]=="MUL_MAT" for r in graph)==2
                hits = [r[1:4] for r in graph if r[0]==f"kqv-{i}"]
                assert hits==[["CUSTOM" if active else "MUL_MAT","128",str(n)],["MUL_MAT","128","1"]]
                nodes.append(dict(length=n,mode=mode,layer=i,prefill=hits[0][0],decode=hits[1][0],
                                  joint_readouts=0,linear_projections=5,decode_reason="one_token" if active else "upstream"))
            trace = read(profile/f"4-{n}.csv")
            paired = {(int(r["repeat"]),int(r["probe"]),int(r["start"])):r for r in trace}
            assert len(paired)==len(trace)==54
            for rep in (-1,0,1):
                for step,start in enumerate([0,*range(n,n+8)]):
                    a,b = (paired[rep,i,start] for i in (0,1))
                    assert int(a["count"])==int(b["count"])==(1 if step else n)
                    assert all(0<=float(r["error"])<1e-4 for r in (a,b))
                    if rep<0:
                        continue
                    def elapsed(tag):
                        return sum(int(b[f"{tag}{i}"]) for i in range(36))
                    rows = timings if step else prompts
                    rows.append(dict(length=n,mode=mode,repeat=rep,step=step,ns=a["ns"],probe_ns=b["ns"],
                                     attn_ns=elapsed("attn"),ffn_ns=elapsed("ffn"),head_ns=b["head"],
                                     repeat_error=max(float(r["error"]) for r in (a,b))))
            for j,step in enumerate((0,8)):
                y = reference.vector(profile/f"4-{n}-{step}.bin","f",reference.VOCAB)
                if not active:
                    previous[step] = y
                a,b = (reference.compare(y,ref[j*reference.VOCAB:(j+1)*reference.VOCAB]) for ref in refs)
                c = reference.compare(y,previous[step])
                gap = reference.compare(*(ref[j*reference.VOCAB:(j+1)*reference.VOCAB] for ref in refs))
                errors.append(dict(length=n,mode=mode,step=step,fp32=a,fp64=b,original=c,ref_gap=gap))
    for key,rows in [("requests",requests),("nodes",nodes),("decode",timings),("prefill",prompts),("errors",errors)]:
        save(DEST/f"stage-{key}.csv", rows)


def summarize(export):
    rows,nodes,decode,errors = [read(DEST/f"stage-{key}.csv") for key in ("requests","nodes","decode","errors")]
    assert list(map(len,(rows,nodes,decode,errors)))==[30,216,96,12]
    prompts = read(DEST/"stage-prefill.csv")
    assert len(prompts)==12
    result, profiles = [], []
    for n in (128,512):
        for mode in MODES:
            def group(data):
                return [r for r in data if r["length"]==str(n) and r["mode"]==mode]
            samples = group(rows)
            assert sorted(int(r["request"]) for r in samples)==[0,1,2,3,4]
            identity = {r["request"]:(r["prompt_sha256"],r["output_sha256"]) for r in samples}
            if mode=="upstream":
                original = identity
            for r in samples:
                prompt,output_hash = identity[r["request"]]
                assert len(prompt)==len(output_hash)==64 and prompt==original[r["request"]][0]
                assert r["same"]==str(output_hash==original[r["request"]][1])
            exact = all(r["same"]=="True" for r in samples)
            samples = [r for r in samples if r["request"]!="0"]
            def med(key):
                return median(float(r[key]) for r in samples)
            calls = group(nodes)
            assert sorted(int(r["layer"]) for r in calls)==list(range(36))
            assert all(r["decode"]=="MUL_MAT" and r["joint_readouts"]=="0" and r["linear_projections"]=="5" and
                       r["prefill"]==("MUL_MAT" if mode=="upstream" else "CUSTOM") for r in calls)
            steps = group(decode)
            assert sorted((int(r["repeat"]),int(r["step"])) for r in steps)==[
                (i,j) for i in (0,1) for j in range(1,9)]
            assert sorted(r["step"] for r in group(errors))==["0","8"]
            peak = max(float(r[k]) for r in group(errors) for k in ("fp32","fp64","original"))
            assert all(0<=float(r[k])<float("inf") for r in group(errors) for k in ("fp32","fp64","original"))
            assert all(0<=float(r["ref_gap"])<=float(r["fp32"])+float(r["fp64"]) for r in group(errors))
            prefill = group(prompts)
            assert sorted((r["repeat"],r["step"]) for r in prefill)==[("0","0"),("1","0")]
            for phase,measurements in (("prefill",prefill),("decode",steps)):
                for r in measurements:
                    assert int(r["ns"])>0 and 0<=float(r["repeat_error"])<1e-4
                    assert 0<sum(int(r[k+"_ns"]) for k in ("attn","ffn","head"))<=int(r["probe_ns"])
                def share(tag):
                    return median(int(r[tag+"_ns"])/int(r["probe_ns"]) for r in measurements)
                profiles.append(dict(length=n,mode=mode,phase=phase,samples=len(measurements),
                    plain_ms=median(int(r["ns"]) for r in measurements)/1e6,
                    probe_ms=median(int(r["probe_ns"]) for r in measurements)/1e6,
                    overhead=median(int(r["probe_ns"])/int(r["ns"])-1 for r in measurements),
                    attention=share("attn"),ffn=share("ffn"),head=share("head")))
            assert all(0<int(r["first_ns"])<int(r["end_ns"]) and 0<float(r["prompt_ms"])<math.inf
                       and int(r["rss"])>0 for r in samples)
            passed = exact and peak<1e-4
            if mode=="upstream":
                base,valid_base = med("end_ns"),passed
                control = {r["request"]:int(r["end_ns"]) for r in samples}
            paired = [control[r["request"]]/int(r["end_ns"]) for r in samples]
            qualified = passed and valid_base
            result.append(dict(length=n,method=mode,prompt_ms=med("prompt_ms"),prompt_tps=n*1000/med("prompt_ms"),
                first_ms=med("first_ns")/1e6,end_ms=med("end_ns")/1e6,
                end_min_ms=min(int(r["end_ns"]) for r in samples)/1e6,
                end_max_ms=max(int(r["end_ns"]) for r in samples)/1e6,
                decode_tps=1e9/median(int(r["ns"]) for r in steps),
                subsequent_tps=15e9/median(int(r["end_ns"])-int(r["first_ns"]) for r in samples),
                ready_ms=med("ready_ns")/1e6,peak_bytes=int(med("rss")),max_error=peak,
                custom=sum(r["prefill"]=="CUSTOM" for r in calls),same_tokens=exact,passed=passed,
                wins=sum(x>1 for x in paired) if qualified and mode!="upstream" else "",
                paired_geomean=geometric_mean(paired) if qualified else "",
                gain=base/med("end_ns") if qualified else ""))
    if export:
        save(DEST/"stages.csv",result)
        save(DEST/"stage-profile.csv",profiles)
    assert read(DEST/"stage-profile.csv")==[{k:str(v) for k,v in r.items()} for r in profiles]
    assert read(DEST/"stages.csv")==[{k:str(v) for k,v in r.items()} for r in result]
    return sum(r["passed"] for r in result),len(result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    args = sys.argv[1:]
    if args and args[0]=="--8b":
        DEST = DEST/"qwen8"
        args = args[1:]
    if args:
        DEST.mkdir(exist_ok=True)
        extract(*map(Path,args))
    passed,total = summarize(bool(args))
    print(f"Isolated service and synchronized decode tables verified. {passed}/{total} paths qualified.")
