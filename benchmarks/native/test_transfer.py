"""Negative controls for the full-model evidence and numerical gate."""
import gzip
import json
import unittest

from transfer_report import DEST,verify_model


class TransferChecks(unittest.TestCase):
    def setUp(self):
        with gzip.open(DEST/"transfer.json.gz","rt") as f:
            self.data = json.load(f)["linux"]
        self.tables = {"model":[]}
        self.row = next(r for r in self.data["app"]["samples"] if r["mode"]=="auto" and r["rep"]=="0")

    def test_missing_layer(self):
        self.row["nodes"] = "35"
        with self.assertRaises(ValueError):
            verify_model("linux",self.data,self.tables)

    def test_strict_error_gate(self):
        self.row["error"] = "0.0001"
        verify_model("linux",self.data,self.tables)
        from transfer_report import HEADERS
        row = dict(zip(HEADERS["model"].split(","),self.tables["model"][0]))
        self.assertFalse(row["valid"])
        self.assertEqual(row["gain"],"")
        self.assertEqual(row["payback_upstream"],"")
        self.assertEqual(row["max_error"],1.e-4)

    def test_modified_schedule(self):
        self.data["app"]["policy"]["choices"]["157"] = "free0"
        with self.assertRaises(ValueError):
            verify_model("linux",self.data,self.tables)
