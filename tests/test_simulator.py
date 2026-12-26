import dataclasses
import unittest
from simulator import Workload, Device, simulate


class TestSimulation(unittest.TestCase):
    def test_16_bit_weights_10gb(self):
        self.assertEqual(simulate(Workload(), Device())["weights_gb"], 10)
    def test_4_bit_weights_2_5gb(self):
        w = dataclasses.replace(Workload(), weight_bits=4)
        self.assertEqual(simulate(w, Device())["weights_gb"], 2.5)
    def test_capacity_infeasible_no_time(self):
        r = simulate(Workload(), Device())
        self.assertFalse(r["fits"])
        self.assertIsNone(r["optimistic_time_floor_seconds"])
    def test_tiled_attention_reduces_memory(self):
        w = Workload()
        self.assertLess(simulate(w,Device(),attention="tiled")["peak_gb"],simulate(w,Device(),attention="dense")["peak_gb"])
    def test_streaming_usb_traffic_penalty(self):
        w = Workload()
        self.assertGreater(simulate(w,Device(),transfer="stream")["host_transfer_gb"],simulate(w,Device(),transfer="resident")["host_transfer_gb"])
    def test_lower_bound_not_larger_than_serial(self):
        r = simulate(dataclasses.replace(Workload(),weight_bits=4),Device())
        self.assertLessEqual(r["optimistic_time_floor_seconds"],r["serial_model_seconds"])
    def test_transfer_units_gb(self):
        r = simulate(Workload(), Device(usb_gbps=1))
        self.assertAlmostEqual(r["usb_seconds"],10.01)
    def test_bad_parameters(self):
        for args in ({"weight_bits":3},{"steps":0},{"hidden":3071}):
            with self.assertRaises(ValueError):
                Workload(**args)
        with self.assertRaises(ValueError):
            Device(compute_utilization=1.1)
    def test_bandwidth_increases_usb_time_when_reduced(self):
        w=Workload()
        self.assertGreater(simulate(w,Device(usb_gbps=.2))["usb_seconds"],simulate(w,Device(usb_gbps=.8))["usb_seconds"])


if __name__ == "__main__":
    unittest.main()
