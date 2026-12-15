"""Create disjoint WikiText-2 requests using the checkpoint's own tokenizer."""
from pathlib import Path
import json
import random
import hashlib
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def prepare(root, dest):
    dest.mkdir(parents=True,exist_ok=False)
    text_file = next((root/"trained"/"wiki").glob("*.parquet"))
    meta = json.loads((text_file.parent/"sources.json").read_text())[0]
    assert hashlib.sha256(text_file.read_bytes()).hexdigest()==meta["sha256"]
    vocab = root/"qwen-config"/"tokenizer.json"
    assert hashlib.sha256(vocab.read_bytes()).hexdigest()=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tok = Tokenizer.from_file(str(vocab))
    tok.no_padding()
    tok.no_truncation()
    text = "\n".join(x for x in pq.read_table(text_file)["text"].to_pylist() if x.strip())
    ids = tok.encode(text,add_special_tokens=False).ids
    take = 0
    records = []
    for n in (128,512,2048):
        # Each profile includes eight more text tokens, held fixed for both paths.
        (dest/f"{n}.ids").write_text(" ".join(str(i) for i in ids[take:take+n+8]))
        take += n+8
        for i in range(9 if n<2048 else 0):
            while True:
                piece = ids[take:take+n]
                assert len(piece)==n
                s = tok.decode(piece,skip_special_tokens=False)
                if "\ufffd" not in s and tok.encode(s,add_special_tokens=False).ids==piece:
                    break
                take += 1
            records.append(dict(n=n,request=i,ids=piece))
            take += n
    random.Random(7619).shuffle(records)
    # Keep token IDs only. Server measurements explicitly exclude text tokenization.
    (dest/"requests.json").write_text(json.dumps(records))
    (dest/"corpus.json").write_text(json.dumps(meta,indent=2))
    print("requests",len(records),"source tokens used including skipped boundaries",take)


if __name__=="__main__":
    prepare(Path("output"),Path("experiments/deployment/inputs"))
