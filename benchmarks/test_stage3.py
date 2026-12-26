import unittest
from stage3 import np, quantize, select, evaluate, SAMPLE_COUNT

class Stage3Test(unittest.TestCase):
    def test_group_scale(self):
        x=np.array([-127,0,127,0,0,0,0,0],np.float32)
        q,s=quantize(x,4)
        np.testing.assert_array_equal(q.reshape(-1)*np.repeat(s,4),x)
    def test_invalid_group(self):
        with self.assertRaises(ValueError): quantize(np.zeros(9),4)
    def test_fixed_sampling(self):
        text="<|endoftext|>".join(str(i)+" story " * 40 for i in range(100))
        a=select(text)
        self.assertEqual(a,select(text))
        self.assertEqual(len(a[0]),SAMPLE_COUNT)
        self.assertEqual(len(set(a[0])),SAMPLE_COUNT)
    def test_eval_identity(self):
        x=np.array([[0,1,2],[3,2,1]],np.float32)
        r=evaluate(x,x,np.array([2,0]))
        self.assertEqual(r["top1_agreement"],1)
        self.assertEqual(r["mean_kl"],0)
        self.assertEqual(r["fp32_ppl"],r["q8_ppl"])
