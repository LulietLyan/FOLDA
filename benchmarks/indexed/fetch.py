"""Fetch public, pinned data files only. Verify LFS SHA-256 or Git blob IDs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


SOURCES = {
    "wiki": ("datasets/Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3",
             ["wikitext-2-raw-v1/test-00000-of-00001.parquet"]),
    "tiny": ("models/google/bert_uncased_L-2_H-128_A-2", "30b0a37ccaaa32f332884b96992754e246e48c5f",
             ["config.json", "vocab.txt", "model.safetensors"]),
    "albert": ("models/albert/albert-base-v2", "8e2f239c5f8a2c0f253781ca60135db913e5c80c",
               ["config.json", "tokenizer.json", "spiece.model", "model.safetensors"]),
    "mini": ("models/sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
             ["config.json", "vocab.txt", "tokenizer.json", "model.safetensors"]),
}


def get(url):
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "240", url])


def fetch(root, tag):
    slug, revision, names = SOURCES[tag]
    folder = root / tag
    folder.mkdir(exist_ok=True, parents=True)
    info = json.loads(get(f"https://huggingface.co/api/{slug}/revision/{revision}?blobs=true"))
    assert info["sha"] == revision
    files = {row["rfilename"]: row for row in info["siblings"]}
    rows = []
    for name in names:
        metadata = files[name]
        target = folder / Path(name).name
        path = slug.removeprefix("models/")
        address = f"https://huggingface.co/{path}/resolve/{revision}/{name}"
        data = target.read_bytes() if target.exists() else get(address)
        digest = hashlib.sha256(data).hexdigest()
        assert len(data) == metadata["size"]
        if "lfs" in metadata:
            assert digest == metadata["lfs"]["sha256"]
        else:
            header = f"blob {len(data)}".encode() + bytes(1)
            assert hashlib.sha1(header + data).hexdigest() == metadata["blobId"]
        if not target.exists():
            target.write_bytes(data)
        print(tag, name, len(data), digest, flush=True)
        rows.append(dict(url=address, size=len(data), sha256=digest))
    (folder / "sources.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    for tag in (sys.argv[2:] or SOURCES):
        fetch(Path(sys.argv[1]), tag)
