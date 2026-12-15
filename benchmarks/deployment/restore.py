"""Recover the official BF16 shard bytes from a verified FP32 GGUF, or test recovery."""
from contextlib import nullcontext
from pathlib import Path
import argparse
import hashlib
import json
import struct

import numpy as np
from weights import gguf


def main():
    args=argparse.ArgumentParser()
    args.add_argument("--headers",action="store_true",help="copy exact headers from the downloaded shards")
    args.add_argument("--write",action="store_true",help="restore missing shards into qwen/")
    opts=args.parse_args()
    headers=Path("headers")
    headers.mkdir(exist_ok=True)
    expected=json.loads(Path("qwen/source.json").read_text())["files"]
    weights=json.loads(Path("weights.json").read_text())
    reader=gguf.GGUFReader("qwen3-4b-f32.gguf")
    tensors={t.name:t.data.reshape(-1).view("<u4") for t in reader.tensors}
    names={item["original"]:item["gguf"] for item in weights}
    files=[name for name in expected if name.endswith(".safetensors")]
    if len(files)!=3 or any(Path(name).name!=name for name in files):
        raise ValueError("unexpected shard set")
    for name in sorted(files):
        header=headers/(name+".header")
        target=Path("qwen")/name
        if opts.headers:
            with target.open("rb") as src:
                size=src.read(8)
                pre=size+src.read(struct.unpack("<Q",size)[0])
            header.write_bytes(pre)
        pre=header.read_bytes()
        meta=json.loads(pre[8:])
        h=hashlib.sha256(pre)
        tmp=target.with_suffix(".restore.tmp")
        generate=opts.write and not target.exists()
        cursor=0
        with (tmp.open("xb") if generate else nullcontext()) as output:
            if generate:
                output.write(pre)
            fields=[(v["data_offsets"],k) for k,v in meta.items() if k!="__metadata__"]
            for (start,end),key in sorted(fields):
                source=tensors[names[key]]
                if cursor!=start or end-start!=len(source)*2:
                    raise ValueError(key)
                for offset in range(0,len(source),2**20):
                    data=(source[offset:offset+2**20]>>16).astype("<u2").tobytes()
                    h.update(data)
                    if generate:
                        output.write(data)
                cursor=end
        if h.hexdigest()!=expected[name]:
            raise ValueError("mismatch "+name)
        if generate:
            tmp.rename(target)
        print(name,h.hexdigest(),len(pre)+cursor,flush=True)
    print("complete")


if __name__=="__main__":
    main()
