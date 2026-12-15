"""Check a new pinned Level 2 run, including replays, against the previous campaign."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile


def verify(folder,source):
    snapshot=folder/"rerun"
    stage=snapshot/"folda-stage"
    bench=stage/"benchmarks"/"kernelbench"
    catalog=json.loads((bench/"catalog.json").read_text())
    assert catalog["revision"]=="423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
    suite=f"KernelBench-{catalog['revision']}"
    names={}
    with tarfile.open(source,"r:gz") as tar:
        for k,records in catalog["levels"].items():
            for r in records:
                content=tar.extractfile(f"{suite}/KernelBench/level{k}/"+r["file"]).read()
                assert hashlib.sha256(content).hexdigest()==r["sha256"],r["file"]
                if k=="2":
                    names[r["file"]]=r["sha256"]
        names["LICENSE"]=hashlib.sha256(tar.extractfile(suite+"/LICENSE").read()).hexdigest()
    for root in (snapshot/"level2"/"main",snapshot/"level2"/"conv"):
        for line in (root/"raw"/"source.sha256").read_text().splitlines():
            checksum,name=line.split("  ",1)
            if name.startswith("tasks/"):
                assert checksum==names[Path(name).name],name
                continue
            base=root if name=="stage" else (stage/"compiler" if "/" in name else bench)
            assert hashlib.sha256((base/name).read_bytes()).hexdigest()==checksum,name
    result=dict(revision=catalog["revision"],levels={k:len(v) for k,v in catalog["levels"].items()},
                tar_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (folder/"kernelbench-source.json").write_text(json.dumps(result,indent=2))
    print(result)


def main(folder):
    snapshot=folder/"rerun"
    bench=snapshot/"folda-stage"/"benchmarks"/"kernelbench"
    old=folder.parent/"kernelbench"
    prior={int(r["id"]):r for r in csv.DictReader((old/"summary.csv").open())}
    with tempfile.TemporaryDirectory() as dest:
        p=Path(dest)
        for name,num in (("main",111),("conv",126)):
            out=p/name/"raw"
            out.mkdir(parents=True)
            for path in (snapshot/"level2"/name/"raw").glob("2-*.json"):
                shutil.copy2(path,out)
            assert len(list(out.iterdir()))==num
        subprocess.run([sys.executable,str(bench/"summarize.py"),str(p)],check=True)
        rows=list(csv.DictReader((p/"summary.csv").open()))
        assert len(rows)==len(prior)==100
        for r in rows:
            old_row=prior[int(r["id"])]
            r["origin"]="new replay" if r["family"].startswith("Conv") else "new comparison"
            if r["origin"]=="new replay" and r["status"]=="replayed":
                assert r["route"]=="fallback" and not r["ratio"]
            r["prior_status"]=old_row["status"]
            r["prior_ratio"]=old_row["ratio"]
            r["validated_ratio"]=r["ratio"] if r["status"]=="ok" else ""
        with (folder/"level2.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        for source,target in [("groups","level2-groups"),("controls","native-controls"),("failures","level2-failures")]:
            shutil.copy2(p/(source+".csv"),folder/(target+".csv"))
        print("failed",[(r["id"],r["reason"]) for r in rows if r["status"]=="numerical_error"])
        print("valid, faster, faster each seed",sum(r["status"]=="ok" for r in rows),
              sum(float(r["validated_ratio"] or 0)>1 for r in rows),
              sum(r["status"]=="ok" and r["wins"]=="3" for r in rows))


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if len(sys.argv)>2:
        verify(folder,Path(sys.argv[2]))
    main(folder)
