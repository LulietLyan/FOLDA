"""Hash native artifacts and check row coverage, references and reported paired data."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(root):
    for stage in ("preview","mainM4","streamM4","pairedM4","layoutM4"):
        run = root/stage
        assert (run/"job.log").read_text().strip().endswith("complete")
        for line in (run/"records.sha256").read_text().splitlines():
            h,name = line.split()
            assert hashlib.sha256((run/name).read_bytes()).hexdigest()==h
        for name in ("data.sha256","fresh.sha256"):
            if (run/name).exists():
                for line in (run/name).read_text().splitlines():
                    h,file = line.split()
                    if file.endswith(".json"):
                        assert hashlib.sha256((root/"inputs"/file).read_bytes()).hexdigest()==h
                    else:
                        assert f"{file}: OK" in (run/"job.log").read_text()
    prefix,encoder = 0,0
    for tag in ("tiny","mini","albert"):
        for n in (32,64,128,256,512):
            batch = "streamM4" if n in (64,256) else "mainM4"
            audit = load(root/"layoutM4"/"raw"/f"{tag}_{n}.json")
            observed = {}
            for path in (root/batch/"raw").glob(f"{tag}_*_{n}.json"):
                row = load(path)
                if batch=="mainM4" and row["seed"]==2017:
                    continue
                for test in row["checks"]:
                    if test["method"]!="full":
                        continue
                    prefix += 1
                    assert max(sum(test["prefix"],[]))<1.e-4
                    if "encoder" in test:
                        encoder += 1
                        key = (row["seed"],test["request"])
                        assert key not in observed
                        observed[key]=test
            assert len(audit)==len(observed)
            for sample in audit:
                check = observed.pop((sample["seed"],sample["request"]))
                assert sample["layout_end"]==sample["layout_prefix"]==0
                assert sample["prefix"]==max(check["prefix"][0])
                assert sample["encoder"]==check["encoder"][0]
            assert not observed
    assert (prefix,encoder)==(2088,648)
    print("Native hashes, token IDs, M4 reference layout replay, full table:",prefix,encoder)


if __name__=="__main__":
    check(Path(sys.argv[1]))
