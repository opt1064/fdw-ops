"""Batch scheduler and interlocks independent of Omniverse."""
import copy
import math
import unittest
from types import SimpleNamespace

from fdw_sim.visualization import multi_line as line


def order(verdict="PASS", part="TUBE_01"):
    return dict(part_id=part, valid=True, verdict=verdict, release_eligible=verdict == "PASS",
                rack={"REWORK": "REWELD", "PASS": "SHIPPING", "FAIL": "REJECT"}[verdict])


class TestBatch(unittest.TestCase):
    def test_distinct_reservations_and_no_release_override(self):
        self.assertEqual(line.slot_for(order("REWORK"), "TUBE_01", {}), "REWELD")
        self.assertEqual(line.slot_for(order("FAIL"), "TUBE_01", {}), "REJECT")
        self.assertEqual(line.slot_for(order(), "TUBE_01", {"SHIPPING": "TUBE_02"}), "SHIPPING2")
        with self.assertRaises(ValueError):
            line.slot_for(order(), "TUBE_01", {"SHIPPING": "x", "SHIPPING2": "y"})
        for patch in [dict(part_id="TUBE_02"), dict(valid=False), dict(rack="SHIPPING"),
                      dict(release_eligible=True)]:
            with self.assertRaises(ValueError):
                line.slot_for(dict(order("REWORK"), **patch), "TUBE_01", {})

    def test_no_new_stock_on_second_lap(self):
        feed = SimpleNamespace(durations=dict(INFEED_SETTLE=1.))
        route = SimpleNamespace(duration=32.)
        initial = line.processing(feed, route, 0, 1, 5)
        self.assertEqual(initial[0][0], "SUPPLY")
        self.assertEqual(line.processing(feed, route, 1, 1, 5), [("INDEX", "INDEX_BANK", 5)]+initial)
        self.assertEqual(line.processing(feed, route, 0, 2, 5), initial[1:])
        with self.assertRaises(ValueError):
            line.processing(feed, route, 0, 3, 5)

    def test_return_interlocks(self):
        r = dict(center_m=[0, 0, .1], cradle_m=[0, 0, .1], yaw_rad=math.pi/2, axis=[-1, 0, 0],
                 cradle_n=[1, 0, 0, 1], pads_n=[0, 0], infeed_n=[0]*4, target_n=[0]*4, source_n=[0]*4,
                 rack_n={"REWELD": [0]*4}, clamp_n=[0]*4, other_n=0)
        self.assertEqual(line.back_loaded(r), 0.)
        for changes in (dict(yaw_rad=0.), dict(cradle_n=[1, 0, 0, 0]), dict(pads_n=[0, .5]),
                        dict(center_m=[0, .009, .1]), dict(rack_n={"REWELD": [0, .3, 0, 0]})):
            with self.assertRaises(ValueError):
                line.back_loaded(dict(r, **changes))

    def test_completion_requires_one_repair_and_all_outputs(self):
        cycles = []
        for i, slot, defect in [(1, "REWELD", 11), (1, "SHIPPING", 0),
                                (2, "SHIPPING2", 0), (3, "REJECT", 36)]:
            part = f"TUBE_{i:02d}"
            verdict = "REWORK" if slot == "REWELD" else "FAIL" if slot == "REJECT" else "PASS"
            cycles.append(dict(attempt=2 if len(cycles) == 1 else 1, part_id=part,
                               decision=order(verdict, part), slot=slot, scan=dict(gap_deg=defect),
                               supply=dict(status="PASSED_SIMULATED_SUPPLY"),
                               welding=dict(synthetic_gap_deg=defect, repair=len(cycles) == 1)))
        cycles[0]["rework_pickup"] = {"ok": True}
        report = dict(cycles=cycles, dt_sec=1/120, sequence=[dict(begin=0, end=10)],
                      occupancy={c["slot"]: c["part_id"] for c in cycles[1:]})
        self.assertEqual(line.finish(report, 10)["reworks"], 1)
        invalid = copy.deepcopy(report)
        invalid["cycles"][1]["part_id"] = "TUBE_03"
        with self.assertRaises(ValueError):
            line.finish(invalid, 10)
        with self.assertRaises(ValueError):
            line.finish(report, 11)
        with self.assertRaises(ValueError):
            line.finish(dict(report, occupancy={"REWELD": "TUBE_01"}), 10)
