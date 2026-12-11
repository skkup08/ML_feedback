import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from app.research22 import BASE, PROFILE, ResearchModel


class ResearchTests(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(BASE), 22)
        self.assertEqual(set(BASE), set(PROFILE["routes"]))
        self.assertEqual({k for k,v in PROFILE["routes"].items() if v!="original"},
                         {"mega_max_lat_pulldown","seated_cable_row",
                          "power_rack_squat","flat_bench_press"})

    def test_original_models(self):
        for name in BASE:
            m = ResearchModel(name,original=True)
            self.assertEqual(m.predict(np.zeros(m.shape))["status"],"UNCERTAIN")
            self.assertIn(m.predict(np.ones(m.shape))["status"],("GOOD","BAD","UNCERTAIN"))

    def test_never_fall_back(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                ResearchModel("power_rack_squat",d)
            (Path(d)/"squat.tflite").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"checksum"):
                ResearchModel("power_rack_squat",d)

    @unittest.skipUnless(os.getenv("MODEL_ASSETS"),"Set MODEL_ASSETS to run all external models")
    def test_external(self):
        d = os.environ["MODEL_ASSETS"]
        for name,route in PROFILE["routes"].items():
            if route == "original":
                continue
            m = ResearchModel(name,d)
            with self.assertRaises(ValueError):
                m.predict(np.ones(24))
            for value in (0,np.nan):
                self.assertEqual(m.predict(np.full(m.shape,value))["status"],"UNCERTAIN")
            if route != "flow":
                x = np.ones((33,4))
                x[:,0] = np.linspace(0.1,0.9,33)
                self.assertIn(m.predict(x.ravel())["label"],m.spec["labels"])
                x[11,3] = 0
                self.assertEqual(m.predict(x.ravel())["status"],"UNCERTAIN")
        motion = np.ones((60,8),np.float32)
        results = [ResearchModel(name,d).predict(motion)
                   for name in ("mega_max_lat_pulldown","seated_cable_row")]
        self.assertTrue(any(item.get("reason")=="exercise_mismatch" for item in results))


if __name__ == "__main__":
    unittest.main()
