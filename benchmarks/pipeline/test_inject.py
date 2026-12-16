from hashlib import sha256
from pathlib import Path
import unittest
from inject import emit


class FrozenSchedule(unittest.TestCase):
    def setUp(self):
        self.source = Path(__file__).resolve().parents[1]/"native"/"schedules.json"
        self.policy = dict(source=sha256(self.source.read_bytes()).hexdigest(),groups=8,workers=4,
                           backend="native",choices={"128":"wave","512":"sync128"})

    def test_emit(self):
        plain = emit(self.source)
        self.assertNotIn('"auto"',plain)
        selected = emit(self.source,self.policy)
        self.assertIn('!std::strcmp(mode,"auto")) return &wave_128;',selected)
        self.assertIn('!std::strcmp(mode,"auto")) return &sync128_512;',selected)
        self.assertIn('!std::strcmp(mode,"joint")) return &joint_512;',selected)

    def test_stale_or_unsupported(self):
        for change in (dict(groups=7),dict(source="different"),dict(workers=2),
                       dict(backend="blas"),dict(choices={"128":"auto"})):
            with self.assertRaises(ValueError):
                emit(self.source,dict(self.policy,**change))
