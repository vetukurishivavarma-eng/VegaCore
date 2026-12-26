import unittest
import numpy as np
from real_model import Matrix, quality


class TestPacking(unittest.TestCase):
    def test_four_bit_packs_two_per_byte_and_preserves_odd_columns(self):
        x=np.array([[-7,-4,-1,0,1,4,7]],dtype=np.float32)
        m=Matrix(x,4)
        self.assertEqual(m.data.shape,(1,4))
        np.testing.assert_allclose(m.rows(0,1),x)
        self.assertEqual(m.nbytes,8)

    def test_signed_values(self):
        x=np.array([[-7,7],[-3,3],[0,0]],dtype=np.float32)
        for bits in (4,8):
            m=Matrix(x,bits)
            np.testing.assert_allclose(m.rows(0,3),x,atol=1e-6)
            np.testing.assert_allclose(m.matvec(np.ones(2,np.float32)),np.zeros(3),atol=1e-6)

    def test_block_boundaries(self):
        x=np.arange(300*5,dtype=np.float32).reshape(300,5)/1000
        m=Matrix(x,4)
        v=np.arange(5,dtype=np.float32)
        np.testing.assert_allclose(m.matvec(v),m.rows(0,300)@v,rtol=1e-6)

    def test_quality_identity(self):
        x=np.array([[1,0,2],[3,4,1]],np.float32)
        self.assertEqual(quality(x,x),dict(top1_agreement=1.0,mean_kl=0.0,logits_rmse=0.0))


if __name__=="__main__":
    unittest.main()
