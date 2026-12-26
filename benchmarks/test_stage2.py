import unittest
from stage2 import Group4, np, nll, factory, Matrix

class Stage2Tests(unittest.TestCase):
    def test_signed_packed_group_exact(self):
        x=np.array([[-7,-3,0,7,70,30,0,-70,0]],np.float32)
        m=Group4(x,4)
        np.testing.assert_allclose(m.rows(0,1),x)
        self.assertEqual(m.data.shape,(1,6))
        self.assertEqual(m.nbytes,18)
    def test_dequant_matvec(self):
        rng=np.random.default_rng(123)
        x=rng.normal(size=(301,65)).astype(np.float32)
        m=Group4(x)
        v=rng.normal(size=65).astype(np.float32)
        np.testing.assert_allclose(m.matvec(v),m.rows(0,301)@v,rtol=1e-5,atol=1e-5)
    def test_zero_and_padding(self):
        m=Group4(np.zeros((5,33),np.float32))
        self.assertTrue(np.isfinite(m.scale).all())
        self.assertEqual(m.data.shape,(5,32))
        np.testing.assert_array_equal(m.rows(0,5),np.zeros((5,33)))
    def test_nll_uniform(self):
        np.testing.assert_allclose(nll(np.zeros((3,4)),np.array([0,1,3])),np.log(4))
    def test_mixed_factory(self):
        a=factory("mixed-g32")
        self.assertIsInstance(a(np.zeros((32000,2),np.float32),(32000,2)),Matrix)
        self.assertIsInstance(a(np.zeros((2,32),np.float32),(2,32)),Group4)
