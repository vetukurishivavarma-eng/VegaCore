import unittest
from stage5 import MODEL, GIB, model_bytes, touched_bytes, estimate, run

class TestStage5(unittest.TestCase):
    def test_parameter_count(self):
        self.assertEqual(MODEL.params, 70_553_706_496)
    def test_kv(self):
        self.assertEqual(MODEL.kv_bytes(4096), 1_342_177_280)
    def test_quant_metadata(self):
        self.assertGreater(model_bytes('Q4_group32'), MODEL.params/2)
        self.assertGreater(model_bytes('Q8_group32'), MODEL.params)
    def test_embedding_read(self):
        self.assertLess(touched_bytes('Q8_group32'),model_bytes('Q8_group32'))
    def test_eight_gib_not_resident(self):
        for fmt in ('FP16','Q8_group32','Q4_group32'):
            r=estimate(fmt,device_gib=8)
            self.assertFalse(r['full_resident_fits'])
            self.assertGreater(r['disk_bytes_per_token'],0)
    def test_eight_gib_link_limit(self):
        r=estimate('Q4_group32',device_gib=8)
        self.assertLess(r['tokens_per_second_ceiling'],.1)
        self.assertEqual(r['dominant_bound'],'link')
    def test_residency(self):
        self.assertTrue(estimate('Q4_group32',device_gib=48)['full_resident_fits'])
        self.assertTrue(estimate('Q8_group32',device_gib=80)['full_resident_fits'])
    def test_lazy_improves_capacity(self):
        a=estimate('Q8_group32',device_gib=8,lazy=False)
        b=estimate('Q8_group32',device_gib=8,lazy=True)
        self.assertEqual(a['fixed_bytes']-b['fixed_bytes'],4*MODEL.embedding)
        self.assertGreater(b['compute_cached_bytes'],a['compute_cached_bytes'])
    def test_capacity_and_accounting(self):
        for r in run()['scenarios']:
            if r['status']!='analytical_only': continue
            self.assertEqual(r['compute_cached_bytes']+r['host_cached_bytes']+r['disk_bytes_per_token'],touched_bytes(r['format']))
            self.assertLessEqual(r['compute_cached_bytes']+r['fixed_bytes'],(r['device_gib'] or 5)*GIB)
    def test_invalid(self):
        with self.assertRaises(ValueError): estimate('Q8_group32',link_gbps=0)

if __name__=='__main__': unittest.main()
