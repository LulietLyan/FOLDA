"""Create disjoint WikiText-2 requests using the checkpoint's own tokenizer."""
from pathlib import Path
import json
import random
import hashlib
import subprocess
import pyarrow.parquet as pq
from tokenizers import Tokenizer


def prepare(root, dest):
    meta = {
        "url": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
               "b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "size": 732610,
        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    }
    text_file = root / "wikitext-test.parquet"
    root.mkdir(parents=True, exist_ok=True)
    data = text_file.read_bytes() if text_file.exists() else subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "240", meta["url"]])
    if len(data) != meta["size"] or hashlib.sha256(data).hexdigest() != meta["sha256"]:
        raise ValueError("unexpected WikiText-2 test data")
    if not text_file.exists():
        text_file.write_bytes(data)
    dest.mkdir(parents=True,exist_ok=False)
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
