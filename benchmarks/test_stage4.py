import unittest
from stage4 import OLD_LOAD, OLD_FORWARD, NEW_LOAD, NEW_FORWARD, lazy_source, proc_probe, replace_once
from pathlib import Path
class Stage4Test(unittest.TestCase):
    def test_patch_exactly_matches(self):
        source = "before\n" + OLD_LOAD + "\n" + OLD_FORWARD + "\nafter"
        self.assertEqual(lazy_source(source), "before\n" + NEW_LOAD + "\n" + NEW_FORWARD + "\nafter")
    def test_patch_fails_closed(self):
        for source in ("", OLD_LOAD+OLD_LOAD+OLD_FORWARD):
            with self.assertRaises(ValueError): lazy_source(source)
    def test_reject_duplicate(self):
        with self.assertRaises(ValueError): replace_once("aa","a","b")
    def test_process_probe_reads_hwm(self):
        source = proc_probe(Path(__file__).with_name("stage3_probe.c").read_text())
        self.assertIn('"/proc/self/status"', source)
        self.assertIn("load,hwm);", source)
        self.assertNotIn("load,usage.ru_maxrss);", source)
