"""Regression tests of solver mechanics and handoff guards, with no GPU."""
import sys
import unittest
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent / "code")]
from roll import config, gate, metrics, solve
from audit_bend import verify


class Forming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        c = config()
        h = solve(c)
        cls.document = dict(config=c, steps=h, summary=metrics(c, h))

    def test_loaded_then_free(self):
        h = self.document["steps"]
        s = self.document["summary"]
        gate(s)
        self.assertEqual(0, h[0]["plastic_pct"])
        self.assertGreater(s["peak_per_roller_N"], 0.)
        self.assertGreater(s["loaded_turn_deg"], s["free_turn_deg"])
        self.assertGreater(s["free_turn_deg"], 320.)
        self.assertGreater(s["plastic_dissipation_J"], 0.)
        self.assertGreater(s["residual_inner_gap_mm"], 0.)
        self.assertFalse(h[-1]["tool"])
        self.assertEqual(sum(h[-1]["roll_n"] + h[-1]["mandrel_n"]), 0.)
        self.assertLess(max(map(abs, h[-1]["moment"])), 1.e-4)
        self.assertTrue(np.all(np.diff([q["plastic_pct"] for q in h]) >= 0.))

    def test_independent_equilibrium_and_work(self):
        a = verify(self.document)
        self.assertTrue(a["verified"])
        self.assertLess(a["relative_work_difference"], .005)
        self.assertLess(a["max_segment_length_error_mm"], 1.e-8)

    def test_falsified_contact_and_shape(self):
        for field in ("load_n", "gap_mm", "plastic_pct"):
            with self.subTest(field=field):
                h = self.document["steps"].copy()
                h[251] = dict(h[251], **{field: h[251][field] + 1.})
                with self.assertRaises(ValueError):
                    verify(dict(self.document, steps=h))

    def test_nonfinite_or_outside_limits(self):
        for key, val in (("fitted_od_mm", float("nan")), ("min_roller_clearance_mm", 0.),
                         ("max_torque_residual_Nmm", 1.), ("max_penetration_mm", .3)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                gate(dict(self.document["summary"], **{key:val}))

    def rejected(self, c, **options):
        s = metrics(c, solve(c, **options))
        with self.assertRaises(ValueError):
            gate(s)
        return s

    def test_disabled_contact(self):
        c = config()
        s = self.rejected(c, disabled=True)
        self.assertEqual(s["peak_per_roller_N"], 0.)
        self.assertAlmostEqual(s["residual_gap_mm"], c["length"])

    def test_pure_elastic_return(self):
        c = config(sigma=1.e8)
        s = self.rejected(c)
        self.assertGreater(s["peak_per_roller_N"], 0.)
        self.assertEqual(s["yielded_pct"], 0.)
        self.assertAlmostEqual(s["residual_gap_mm"], c["length"])

    def test_short_travel(self):
        self.assertGreater(self.rejected(config(), end=125.)["residual_gap_mm"], 30.)

    def test_overclosure(self):
        s = self.rejected(config(n=100, R=51., r=12., K=3.e5),
                          steps=380, end=167., press=.008)
        self.assertLess(s["min_signed_corner_gap_mm"], 0.)
