"""Separate, disjoint contiguous passages. Do not reuse the calibration vocabulary profile."""
import json
import pyarrow.parquet as pq
from transformers import BertTokenizerFast,AlbertTokenizerFast
from prepare import ROOT, META, SEEDS, LENGTHS

texts = [t for t in pq.read_table(next((ROOT/"wiki").glob("*.parquet")))["text"].to_pylist() if t.strip()]
for tag, cls in (("tiny",BertTokenizerFast),("mini",BertTokenizerFast),("albert",AlbertTokenizerFast)):
    tokenizer = cls.from_pretrained(ROOT/tag,local_files_only=True).backend_tokenizer
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokens = [v for row in tokenizer.encode_batch(texts,add_special_tokens=False) for v in row.ids]
    block = (len(tokens)+len(SEEDS)-1)//len(SEEDS)
    skip = sum((n-2)*8 for n in LENGTHS)
    source = json.loads((META/(tag+".ids.json")).read_text())
    result = {}
    for i,seed in enumerate(SEEDS):
        start = i*block
        for n in LENGTHS:
            old = source[f"{seed}_{n}"]
            assert sorted([r[1:-1] for r in old]) == sorted([tokens[start+j*(n-2):start+(j+1)*(n-2)] for j in range(8)])
            start += 8*(n-2)
        assert start==i*block+skip
        for n in (64,256):
            rows = [[old[0][0]]+tokens[start+j*(n-2):start+(j+1)*(n-2)]+[old[0][-1]] for j in range(48)]
            start += 48*(n-2)
            assert start <= min((i+1)*block,len(tokens)) and all(len(r)==n for r in rows)
            result[f"{seed}_{n}"] = rows
    (META/(tag+".fresh.json")).write_text(json.dumps(result))
    print(tag,block,skip,start,len(tokens))
