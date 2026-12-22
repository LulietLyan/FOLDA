import json
import tempfile
import unittest
from pathlib import Path
from folda.operators import Operator,generate,lower

class Operators(unittest.TestCase):
    def test_plans(self):
        self.assertIn('Plan::packed,true,true',lower(Operator('rms_linear','a','packed',fuse=True)))
        self.assertEqual(lower(Operator('gemm','a','self')), 'linear<Plan::self,false,false>')
        self.assertIn('attention<256,true,nullptr,false,0>', lower(
            Operator('causal','a','self',block=256,late=True)))
        self.assertIn('256,true,nullptr,false,2',lower(Operator(
            'causal','a','sme',block=256,late=True,partition='pairs')))
        with tempfile.TemporaryDirectory() as tmp:
            data=dict(operators=[dict(op='gemm',name='a',backend='raw')])
            generate(data,Path(tmp))
            self.assertEqual(json.loads((Path(tmp)/'metadata.json').read_text())[0]['backend'],'raw')
            data['operators']*=2
            with self.assertRaises(ValueError):generate(data,Path(tmp))

    def test_invalid(self):
        for op in (Operator("gemm","x","raw",fuse=True),
                   Operator("gemm","x","once",partition="pairs"),
                   Operator("rms_linear","x","accelerate",fuse=True),
                   Operator("causal","x","sme",block=3),
                   Operator("causal","x","packed"),
                   Operator("causal","1","sme"), Operator("unknown","x","sme")):
            with self.assertRaises(ValueError):lower(op)

    def test_partition(self):
        for start in (0,256,1024):
            for rows in (64,128,192,256):
                step=rows//8
                groups=[list(range(t*step,(t+1)*step))+
                        list(range(rows-(t+1)*step,rows-t*step)) for t in range(4)]
                self.assertEqual(sorted(sum(groups,[])),list(range(rows)))
                self.assertEqual(len({sum(start+r+1 for r in g) for g in groups}),1)

    def test_prefix_index(self):
        # Packed V uses the original sequence length as its group stride.
        for s in (192,384,768):
            for end in range(64,s+1,64):
                for j in (0,63,64,127):
                    for k in (0,end-1):
                        index=(j//64)*s*64+k*64+(j%64)
                        self.assertEqual(index,(j-j%64)*s+k*64+j%64)
                        self.assertLess(index,s*128)

if __name__=='__main__':
    unittest.main()
