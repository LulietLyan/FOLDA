"""Cheap protocol checks. These do not load any models."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import summarize as report


class Protocol(unittest.TestCase):
    def test_flags(self):
        base=dict(n_gpu_layers=0,gpu_info="",devices="none",no_kv_offload=True,no_op_offload=1,flash_attn=0,
                  type_k="f32",type_v="f32",model_size=16089872384,model_n_params=4022468096,
                  n_threads=4,n_batch=512,n_ubatch=512,n_prompt=0,n_depth=128,n_gen=16,
                  samples_ns=[16000000,32000000,48000000])
        self.assertEqual(report.bench_row(base,"tg",4,16,3),(128,[1.,2.,3.]))
        for changes in ({"type_v":"f16"},{"flash_attn":1},{"n_prompt":128},{"samples_ns":[100]},
                        {"n_gpu_layers":5},{"n_threads":1},{"model_size":8044936192}):
            with self.assertRaises(ValueError):
                report.bench_row({**base,**changes},"tg",4,16,3)

    def test_no_warmups_or_cached_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/"server").mkdir()
            records=[]
            for n in (128,512):
                for i in range(9):
                    first=(1000 if i==0 else 100)*10**6
                    records.append(dict(n=n,request=i,truncated=False,evaluated=n,predicted=16,
                        timings=dict(predicted_n=16,prompt_n=n,cache_n=0,prompt_ms=100),
                        generated=16,events=[[first,[11]]],ttft_ns=first,end_ns=first+150*10**6))
            def run():
                (p/"server"/"requests.jsonl").write_text("\n".join(map(json.dumps,records)))
                return report.server(p)
            result=run()
            self.assertEqual(result[0]["max_first_ms"],100)
            self.assertEqual(result[1]["subsequent_ms"],10)
            records[2]["timings"]["cache_n"]=1
            with self.assertRaises(ValueError):
                run()
            records.pop(2)
            with self.assertRaises(ValueError):
                run()

    def test_restore_local_and_flat_layouts(self):
        from hashlib import sha256
        from unittest.mock import patch
        import scale

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            expected = b"gguf" + scale.np.array([1.,-2.],dtype="<f4").tobytes()
            digest = sha256(expected).hexdigest()
            meta = dict(offsets={"w":4},size=len(expected),digest=digest)
            (p/"pins").write_text(json.dumps(dict(gguf_sha256=digest)))
            for nested in (False,True):
                folder = p/str(nested)
                source = folder/"8b" if nested else folder
                source.mkdir(parents=True)
                (folder/"prefix.bin").write_bytes(b"gguf")
                (folder/"layout.json").write_text(json.dumps(meta))
                shards = {"w":scale.np.array([0x3f80,0xc000],dtype="<u2")}
                with patch.object(scale,"MANIFEST",p/"pins"), patch.object(
                        scale,"shards",return_value=shards) as load:
                    scale.restore(folder)
                    load.assert_called_once_with(source)
                    with self.assertRaises(FileExistsError):
                        scale.restore(folder)
                self.assertEqual((folder/"8b-f32.gguf").read_bytes(),expected)

    def test_strict_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"output"
            p.write_bytes(b"\x00"*4)
            self.assertEqual(list(report.vector(p,"f",1)),[0.])
            with self.assertRaises(ValueError):
                report.vector(p,"f",2)
            self.assertFalse(report.compare([0.],[1.e-4])<report.TOL)
            self.assertTrue(report.compare([0.],[9.999e-5])<report.TOL)


if __name__=="__main__":
    unittest.main()
