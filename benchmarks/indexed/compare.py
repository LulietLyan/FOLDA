"""Summarize same-output replay by block, with the second identical control."""
import json
from pathlib import Path
from statistics import median
import sys

from summarize import save


def compare(root):
    rows = []
    for path in sorted((root/"pairedM4"/"raw").glob("*.json")):
        tag,seed,n = path.stem.split("_")
        records = json.loads(path.read_text())
        assert len(records)==144
        data = {(i,j,k):(p,t,p+t) for i,j,k,p,t in records}
        def block(k,f):
            return median(f(data[i,j,0],data[i,j,k]) for i in range(8) for j in range(6))
        for k,method in [(1,"direct"),(2,"full")]:
            rows.append(dict(tag=tag,n=int(n),seed=seed,method=method,
                             prefix_saved_us=block(k,lambda a,b:a[0]-b[0]),
                             tail_saved_us=block(k,lambda a,b:a[1]-b[1]),
                             total_saved_us=block(k,lambda a,b:a[2]-b[2]),
                             gain=block(k,lambda a,b:1-b[2]/a[2])))
    assert len(rows)==100
    save(root/"paired.csv",rows)
    for tag in ("tiny","mini"):
        for n in (32,64,128,256,512):
            xs = [r for r in rows if r["tag"]==tag and r["n"]==n]
            full = [r for r in xs if r["method"]=="full"]
            ctrl = [r["gain"]*100 for r in xs if r["method"]=="direct"]
            gains = [r["gain"]*100 for r in full]
            assert len(gains)==len(ctrl)==5
            print(tag,n,"prefix,tail,total (us)",*[round(median(r[k] for r in full),2)
                  for k in ("prefix_saved_us","tail_saved_us","total_saved_us")],
                  "gain %.3f [%.3f,%.3f], A/A %.3f [%.3f,%.3f]" %
                  (median(gains),min(gains),max(gains),median(ctrl),min(ctrl),max(ctrl)))


if __name__=="__main__":
    compare(Path(sys.argv[1]))
