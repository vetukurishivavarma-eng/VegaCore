import tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import server
class TestDashboard(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.orig=server.DB;server.DB=Path(self.tmp.name)/"test.sqlite"
    def tearDown(self):server.DB=self.orig;self.tmp.cleanup()
    def test_70b_no_real_inference(self):
        with patch.object(server,"run_tiny") as tiny,patch.object(server,"run_qwen") as qwen:
            result=server.run({"model":"70b","prompt":"test","tokens":16,"host_gib":8,"device_gib":8})
        tiny.assert_not_called();qwen.assert_not_called();self.assertFalse(result["actual_inference"]);self.assertFalse(result["scenario"]["full_resident_fits"]);self.assertEqual(len(server.history()),1)
    def test_persists_actual(self):
        with patch.object(server,"run_tiny",return_value={"status":"success","kind":"actual","rows":[]}):
            r=server.run({"model":"tiny","prompt":"Once upon a time","tokens":16})
        self.assertEqual(server.history()[0]["id"],r["id"]);self.assertEqual(server.history()[0]["prompt"],"Once upon a time")
    def test_reject_invalid_prompt_and_tokens(self):
        for x in ({"model":"unknown","prompt":"hi"},{"model":"tiny","prompt":""},{"model":"tiny","prompt":"x"*513},{"model":"tiny","prompt":"a","tokens":999}):
            with self.assertRaises(ValueError):server.run(x)
        self.assertEqual(server.history(),[])
    def test_guard(self):
        with patch.object(server,"available_bytes",return_value=1):
            with self.assertRaises(RuntimeError): server.guard(1)
    def test_failure_record(self):
        with patch.object(server,"run_qwen",side_effect=RuntimeError("missing assets")):
            result=server.run({"model":"qwen","prompt":"hello","tokens":16})
        self.assertEqual(result["status"],"blocked_or_failed");self.assertEqual(len(server.history()),1)
if __name__=="__main__":unittest.main()
