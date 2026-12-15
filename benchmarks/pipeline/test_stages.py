"""Check that invalid paths stay in the table without qualified speedups."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import stage_report as study


class StageTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        for path in study.DEST.glob("stage-*.csv"):
            shutil.copyfile(path,self.dest/path.name)
        change = patch.object(study,"DEST",self.dest)
        change.start()
        self.addCleanup(change.stop)

    def alter(self, name, mode, **updates):
        path = self.dest/f"stage-{name}.csv"
        records = study.read(path)
        next(r for r in records if r["mode"]==mode and r["length"]=="128").update(updates)
        study.save(path,records)

    def gains(self):
        study.summarize(True)
        rows = study.read(self.dest/"stages.csv")
        return {row["method"]:row["gain"] for row in rows if row["length"]=="128"}

    def test_strict_limit(self):
        self.alter("errors","joint",fp64="0.0001")
        gains = self.gains()
        self.assertEqual(gains["joint"],"")
        self.assertTrue(gains["sync128"])

    def test_invalid_control(self):
        self.alter("errors","upstream",fp32="0.00011")
        self.assertEqual(list(self.gains().values()),["","",""])

    def test_output_mismatch(self):
        self.alter("requests","sync128",output_sha256="0"*64,same="False")
        self.assertEqual(self.gains()["sync128"],"")

    def test_changed_prompt(self):
        self.alter("requests","joint",prompt_sha256="0"*64)
        with self.assertRaises(AssertionError):
            self.gains()


if __name__=="__main__":
    unittest.main()
