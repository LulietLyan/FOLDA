"""Host-side exact GGUF mapping, transfer reconstruction and Qwen3-8B references."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

MANIFEST = Path(__file__).resolve().parents[2]/"results/demand_space/qwen8.json"


def fetch(folder):
    import qwen
    pins = json.loads(MANIFEST.read_text())
    qwen.MODEL = pins["model"]
    qwen.PIN = pins["weights_revision"]
    files = [dict(rfilename=name, size=pins["sizes"][name], lfs={"sha256":checksum})
             for name,checksum in pins["files"].items()]
    qwen.fetch(dict(sha=qwen.PIN,siblings=files),folder/"8b",["modelscope"])


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**22),b""):
            h.update(b)
    return h.hexdigest()


def shards(folder):
    table = {}
    for name, checksum in json.loads(MANIFEST.read_text())["files"].items():
        if not name.endswith(".safetensors"):
            continue
        path = folder/name
        assert digest(path)==checksum
        with path.open("rb") as src:
            length, = struct.unpack("<Q",src.read(8))
            header = json.loads(src.read(length))
        for key,meta in header.items():
            if key=="__metadata__":
                continue
            low, high = meta["data_offsets"]
            assert key not in table and meta["dtype"]=="BF16"
            assert high-low==2*np.prod(meta["shape"])
            table[key] = np.memmap(path, mode="c", dtype="<u2", shape=tuple(meta["shape"]),
                                   offset=8+length+low)
    assert len(table)==399 and sum(t.size for t in table.values())==8190735360
    return table


def write_map(folder):
    sys.path.insert(0,str(folder/"llama-src/gguf-py"))
    import gguf
    data = shards(folder/"8b")
    path = folder/"8b-f32.gguf"
    model = gguf.GGUFReader(str(path))
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3,36)
    rows = {t.name:t for t in model.tensors}
    mapping = {}
    for key,source in data.items():
        t = rows.pop(names.get_name(key,try_suffixes=(".weight",)))
        assert t.data.shape==source.shape and t.data.dtype==np.float32
        x,y = t.data.view("<u4").reshape(-1), source.reshape(-1)
        for i in range(0,len(y),2**21):
            s = slice(i,i+2**21)
            assert np.array_equal(x[s],y[s].astype("<u4")<<16), key
        mapping[key] = t.data_offset
    assert not rows
    with path.open("rb") as f:
        (folder/"prefix.bin").write_bytes(f.read(model.data_offset))
    meta = dict(offsets=mapping, size=path.stat().st_size, digest=digest(path))
    assert meta["digest"]==json.loads(MANIFEST.read_text())["gguf_sha256"]
    (folder/"layout.json").write_text(json.dumps(meta))
    print("Verified",len(mapping),sum(x.size for x in data.values()),meta["digest"])


def restore(folder):
    meta = json.loads((folder/"layout.json").read_text())
    # The download layout keeps shards under 8b/. Donau stages them beside layout.json.
    data = shards(folder/"8b" if (folder/"8b").is_dir() else folder)
    path = folder/"8b-f32.gguf"
    with path.open("xb") as f:
        f.write((folder/"prefix.bin").read_bytes())
        for key,offset in sorted(meta["offsets"].items(),key=lambda kv:kv[1]):
            assert f.tell()<=offset
            f.seek(offset)
            y = data.pop(key).reshape(-1)
            for i in range(0,len(y),2**21):
                (y[i:i+2**21].astype("<u4")<<16).tofile(f)
        f.truncate(meta["size"])
    assert not data and digest(path)==meta["digest"]==json.loads(MANIFEST.read_text())["gguf_sha256"]
    print("Reconstructed",meta["digest"])


def references(folder):
    import torch
    from reference import reference
    from transformers import AutoConfig,Qwen3ForCausalLM
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding
    torch.set_num_threads(4)
    weights = {key:torch.from_numpy(t).view(torch.bfloat16) for key,t in shards(folder/"8b").items()}
    cfg = AutoConfig.from_pretrained(str(folder/"8b"),local_files_only=True)
    cfg.dtype = torch.float32
    cfg._attn_implementation = "eager"
    assert not cfg.tie_word_embeddings
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    meta = json.loads((folder/"layout.json").read_text())
    assert digest(folder/"8b-f32.gguf")==meta["digest"]==json.loads(MANIFEST.read_text())["gguf_sha256"]
    state = {key:torch.from_numpy(np.memmap(folder/"8b-f32.gguf",mode="c",dtype="<f4",
             shape=tuple(t.shape),offset=meta["offsets"][key])) for key,t in weights.items()}
    model.load_state_dict(state,strict=True,assign=True)
    model.model.rotary_emb = Qwen3RotaryEmbedding(cfg,device="cpu")
    model.eval()
    dest = folder/"references"
    dest.mkdir(exist_ok=True)
    with torch.inference_mode():
        for n in (128,512):
            ids = torch.tensor(list(map(int,(folder/f"{n}.ids").read_text().split())))
            assert len(ids)==n+8
            result = model(input_ids=ids[None,:n],use_cache=True,logits_to_keep=1)
            first = result.logits[0,-1].clone()
            for pos in range(n,n+8):
                result = model(input_ids=ids[None,pos:pos+1],past_key_values=result.past_key_values,
                               use_cache=True,logits_to_keep=1)
            a = torch.stack([first,result.logits[0,-1]])
            b = reference(weights,ids,torch.float64)
            for tag,t in (("upstream",a),("64",b)):
                assert t.shape==(2,151936) and torch.isfinite(t).all()
                t.numpy().tofile(dest/f"{n}-{tag}.bin")
            print(n,"reference gaps",(a.double()-b).abs().amax(1).tolist(),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    {"fetch":fetch,"map":write_map,"restore":restore,"refs":references}[sys.argv[1]](Path(sys.argv[2]))
