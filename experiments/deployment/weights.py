"""Verify every BF16 -> FP32 value against the original unsigned bit pattern."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np

sys.path.insert(0,str(Path("llama-src/gguf-py").resolve()))
import gguf


def check():
    reader = gguf.GGUFReader("qwen3-4b-f32.gguf")
    mapping = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3,36)
    index = {entry.name:entry for entry in reader.tensors}
    assert len(reader.tensors)==len(index)==398
    verified = []
    for path in sorted(Path("qwen").glob("*.safetensors")):
        with path.open("rb") as inp:
            length,=struct.unpack("<Q",inp.read(8))
            header=json.loads(inp.read(length))
        for key,desc in header.items():
            if key=="__metadata__":
                continue
            dest=mapping.get_name(key,try_suffixes=(".weight",))
            tensor=index.pop(dest)
            assert tensor.tensor_type==gguf.GGMLQuantizationType.F32 and desc["dtype"]=="BF16"
            assert list(tensor.data.shape)==desc["shape"],key
            start,end=desc["data_offsets"]
            data=tensor.data.reshape(-1).view("<u4")
            assert end-start==len(data)*2
            source=np.memmap(path,mode="r",dtype="<u2",offset=8+length+start,shape=(len(data),))
            for offset in range(0,len(data),2**20):
                block=slice(offset,offset+2**20)
                if not np.array_equal(data[block],source[block].astype("<u4")<<16):
                    raise ValueError("inexact conversion: "+key)
            verified.append(dict(original=key,gguf=dest,shape=desc["shape"],count=len(data),
                                 sha256_bf16=hashlib.sha256(source).hexdigest()))
            del source
    assert not index and sum(x["count"] for x in verified)==4022468096
    Path("weights.json").write_text(json.dumps(verified,indent=2))
    print("exact tensors",len(verified))


if __name__=="__main__":
    check()
