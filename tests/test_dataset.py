#!/usr/bin/env python3
"""NetSathi v2 dataset tests: schema, format, blacklist, stats consistency.

Runs fast: one full parse of train+val (60k rows) in setUpClass, shared by
all tests. Runnable with either:
    python3 -m unittest tests.test_dataset -v
    python3 -m pytest tests/test_dataset.py -q
    python3 tests/test_dataset.py
"""
import hashlib
import importlib.util
import json
import os
import re
import sys
import unittest
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

_spec = importlib.util.spec_from_file_location(
    "generate_dataset", os.path.join(DATA, "generate_dataset.py"))
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

EXPECTED_KEYS = {"id", "domain", "fault", "secondary_fault", "type",
                 "lang", "input", "output"}
TS_RE = re.compile(r"[A-Z][a-z]{2}/\d{2}/2026 \d{2}:\d{2}:\d{2}")
FORBIDDEN_MAKERS = ["OpenAI", "ChatGPT", "Anthropic", "Claude", "Google",
                    "Meta AI", "Qwen", "Llama", "Mistral"]


def load_jsonl(name):
    with open(os.path.join(DATA, name), encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class TestDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_jsonl("train.jsonl")
        cls.val = load_jsonl("val.jsonl")
        cls.sample = load_jsonl("sample.jsonl")
        cls.rows = cls.train + cls.val
        with open(os.path.join(DATA, "stats.json"), encoding="utf-8") as fh:
            cls.stats = json.load(fh)

    # -- sizes / split -----------------------------------------------------
    def test_sizes_and_split(self):
        s = self.stats
        self.assertEqual(s["total"], 60000)
        self.assertEqual(s["train"], len(self.train))
        self.assertEqual(s["val"], len(self.val))
        self.assertEqual(s["train"] + s["val"], s["total"])
        self.assertEqual((s["train"], s["val"]), (57000, 3000))
        self.assertEqual(len(self.sample), 200)
        self.assertEqual(s["sample"], 200)
        train_ids = {r["id"] for r in self.train}
        self.assertTrue(all(r["id"] in train_ids for r in self.sample))
        self.assertFalse(train_ids & {r["id"] for r in self.val})

    # -- schema ------------------------------------------------------------
    def test_schema_every_row(self):
        valid_faults = set(gen.FAULT_SLUGS) | {"none", "identity"}
        valid_types = {t for t, _ in gen.TYPE_WEIGHTS}
        for r in self.rows:
            self.assertEqual(set(r), EXPECTED_KEYS, r["id"])
            self.assertIn(r["lang"], ("en", "bn", "banglish"))
            self.assertIn(r["type"], valid_types)
            self.assertIn(r["fault"], valid_faults)
            self.assertIn(r["domain"],
                          ("mikrotik", "linux", "wifi", "general"))
            self.assertTrue(r["input"].strip() and r["output"].strip())
            if r["type"] == "chain":
                self.assertIn(r["secondary_fault"], gen.FAULT_SLUGS)
                self.assertNotEqual(r["secondary_fault"], r["fault"])
            else:
                self.assertIsNone(r["secondary_fault"], r["id"])

    def test_fault_classes(self):
        self.assertGreaterEqual(len(gen.FAULTS), 27)
        self.assertEqual(self.stats["fault_classes"], len(gen.FAULTS))
        for slug in ("bgp_peer_down", "ospf_adjacency", "vlan_mismatch",
                     "mtu_blackhole", "dns_cache_poisoning_suspect"):
            self.assertIn(slug, gen.FAULT_SLUGS)
            self.assertGreater(self.stats["per_fault"][slug], 0)
        # every fault class actually appears in the data
        present = {r["fault"] for r in self.rows}
        self.assertTrue(set(gen.FAULT_SLUGS) <= present)

    # -- output format -----------------------------------------------------
    def test_output_format_markers(self):
        for r in self.rows:
            if r["type"] == "identity":
                continue
            lines = r["output"].splitlines()
            self.assertEqual(lines[0], f"FAULT: {r['fault']}", r["id"])
            for marker in ("ROOT_CAUSE: ", "FIX:\n- ", "VERIFY: ",
                           "EXPLANATION: "):
                self.assertIn(marker, r["output"], (marker, r["id"]))

    def test_negative_examples(self):
        negs = [r for r in self.rows if r["type"] == "negative"]
        self.assertEqual(len(negs), self.stats["per_type"]["negative"])
        for r in negs:
            self.assertEqual(r["fault"], "none")
            self.assertTrue(r["output"].startswith("FAULT: none"))

    def test_chain_and_multiturn_shape(self):
        for r in self.rows:
            if r["type"] == "chain":
                self.assertIn("Chain:", r["output"])
            elif r["type"] == "multi_turn":
                self.assertIn("Operator:", r["input"])
                self.assertIn("NetSathi:", r["input"])
            elif r["type"] == "metrics":
                self.assertIn("threshold", r["input"].lower())
        logs = [r for r in self.rows if r["type"] == "log"]
        with_ts = sum(1 for r in logs if TS_RE.search(r["input"]))
        self.assertGreaterEqual(with_ts / len(logs), 0.90)
        multi_line = sum(1 for r in logs if "\n" in r["input"])
        self.assertGreaterEqual(multi_line / len(logs), 0.90)

    # -- identity ----------------------------------------------------------
    def test_identity_examples(self):
        ident = [r for r in self.rows if r["type"] == "identity"]
        self.assertEqual(len(ident), self.stats["per_type"]["identity"])
        self.assertTrue(400 <= len(ident) <= 600, len(ident))
        exact = 0
        for r in ident:
            self.assertEqual(r["fault"], "identity")
            self.assertTrue("NetSathi v2.0" in r["output"]
                            or "Shiboshree Roy" in r["output"], r["output"])
            for bad in FORBIDDEN_MAKERS:
                self.assertNotIn(bad, r["output"])
            if ("Name: NetSathi v2.0" in r["output"]
                    and "Develop and design: Shiboshree Roy" in r["output"]):
                exact += 1
        self.assertGreaterEqual(exact, 50)  # exact lines verbatim, often
        langs = Counter(r["lang"] for r in ident)
        self.assertEqual(set(langs), {"en", "bn", "banglish"})

    # -- safety blacklist --------------------------------------------------
    def test_no_destructive_commands(self):
        total = sum(len(gen.find_destructive(r["output"]))
                    for r in self.rows)
        self.assertEqual(total, 0)
        self.assertEqual(self.stats["destructive_commands"], 0)

    def test_blacklist_catches_and_allows(self):
        bad = ("FAULT: x\nFIX:\n- rm -rf /var/lib/mysql\n"
               "- /system reset-configuration\nVERIFY: mkfs.ext4 /dev/sda1")
        self.assertGreaterEqual(len(gen.find_destructive(bad)), 3)
        ok = ("FAULT: x\nFIX:\n- /ppp active remove [find name=\"rahim\"]\n"
              "- sudo systemctl restart nginx\nVERIFY: /system resource print")
        self.assertEqual(gen.find_destructive(ok), [])

    # -- uniqueness / stats consistency ------------------------------------
    def test_unique_inputs(self):
        hashes = {hashlib.sha256(r["input"].encode("utf-8")).hexdigest()
                  for r in self.rows}
        self.assertEqual(len(hashes), len(self.rows))
        self.assertEqual(self.stats["unique_inputs"], len(self.rows))

    def test_stats_consistency(self):
        s, rows = self.stats, self.rows
        for key, field in (("per_fault", "fault"), ("per_lang", "lang"),
                           ("per_domain", "domain"), ("per_type", "type")):
            self.assertEqual(s[key],
                             dict(sorted(Counter(r[field] for r in rows)
                                         .items())), key)
            self.assertEqual(sum(s[key].values()), s["total"], key)
        avg_in = round(sum(len(r["input"]) for r in rows) / len(rows), 2)
        avg_out = round(sum(len(r["output"]) for r in rows) / len(rows), 2)
        self.assertEqual(s["avg_input_chars"], avg_in)
        self.assertEqual(s["avg_output_chars"], avg_out)

    def test_language_and_type_mix(self):
        pct = self.stats["per_lang_pct"]
        self.assertTrue(45 <= pct["en"] <= 55, pct)
        self.assertTrue(15 <= pct["bn"] <= 25, pct)
        self.assertTrue(25 <= pct["banglish"] <= 35, pct)
        for typ in ("chain", "multi_turn", "negative", "log", "metrics",
                    "ambiguous"):
            self.assertGreater(self.stats["per_type"][typ], 1000, typ)

    # -- generator behaviour -----------------------------------------------
    def test_deterministic_with_seed(self):
        a = gen.generate(300, seed=7)
        b = gen.generate(300, seed=7)
        c = gen.generate(300, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual([r["input"] for r in a],
                            [r["input"] for r in c])

    def test_type_quotas_sum(self):
        for n in (100, 2000, 60000):
            self.assertEqual(sum(gen.type_quotas(n).values()), n)
        self.assertTrue(400 <= gen.type_quotas(60000)["identity"] <= 600)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
