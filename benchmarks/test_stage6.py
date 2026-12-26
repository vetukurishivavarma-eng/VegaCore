import unittest, tempfile
from pathlib import Path
from stage6 import prompt,sha,score,TASKS,execute
class Stage6Tests(unittest.TestCase):
    def test_prompt(self):
        self.assertTrue(prompt('hi').endswith('<|im_start|>assistant\n'))
    def test_scoring(self):
        self.assertTrue(score('42',TASKS[0][2]))
        self.assertFalse(score('420',TASKS[0][2]))
        self.assertTrue(score('1, 2, 7, 9',TASKS[2][2]))
    def test_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_bytes(b'abc')
            self.assertEqual(sha(p),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
    def test_process_probe(self):
        r=execute(['python','-c','print("ok")'])
        self.assertEqual(r['stdout'].strip(),'ok')
        self.assertGreater(r['peak_rss_kib_wait4'],0)
if __name__=='__main__': unittest.main()
