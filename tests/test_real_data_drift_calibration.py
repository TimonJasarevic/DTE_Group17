import csv
import tempfile
import unittest
from pathlib import Path

from src.calibrate_transition_drift import extract_clean_dwells, make_report, check_replay_duration


class TestRealDataDriftCalibration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "tiny.csv"

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, rows):
        with self.path.open("w", newline="") as file:
            out = csv.writer(file)
            out.writerow(["timestamp", "Motor_current", "DV_eletric", "COMP", "LPS", "Oil_level", "TP3"])
            out.writerows(rows)

    def row(self, time, mode, lps=0):
        amps, valve, comp = {"off": (0.01, 0, 1), "unloaded": (3.8, 0, 1), "loaded": (5.9, 1, 0)}[mode]
        return [time, amps, valve, comp, lps, 0, 9.0]

    def test_completed_dwells_chunk_invariant(self):
        # Within each month: off(2) -> unloaded(3) -> loaded(4) -> off(2).
        rows = []
        from datetime import datetime, timedelta
        for start in [datetime(2022, 1, 3), datetime(2022, 2, 3)]:
            modes = ["off"]*2 + ["unloaded"]*3 + ["loaded"]*4 + ["off"]*2
            rows += [self.row((start+timedelta(seconds=i)).isoformat(sep=" "), mode) for i, mode in enumerate(modes)]
        self.save(rows)
        one, _ = extract_clean_dwells(self.path, chunksize=4)
        two, _ = extract_clean_dwells(self.path, chunksize=200)
        self.assertEqual(one, two)
        self.assertEqual(one["baseline"]["unloaded"], [3])
        self.assertEqual(one["baseline"]["loaded"], [4])
        self.assertEqual(one["baseline"]["off"], [])
        self.assertEqual(one["calibration"]["unloaded"], [3])

    def test_gap_and_warning_censor_episodes(self):
        from datetime import datetime, timedelta
        start = datetime(2022, 1, 3)
        modes = ["off"]*2 + ["unloaded"]*3 + ["loaded"]*4 + ["off"]*3
        rows = [self.row((start+timedelta(seconds=i)).isoformat(sep=" "), mode) for i, mode in enumerate(modes)]
        rows[3][-3] = 1  # LPS=1 interrupts unloaded; no complete unloaded dwell
        rows += [self.row((start+timedelta(minutes=30, seconds=i)).isoformat(sep=" "), mode)
                 for i, mode in enumerate(["loaded"]*10 + ["off"]*2)]
        self.save(rows)
        dwells, quality = extract_clean_dwells(self.path, chunksize=5)
        self.assertEqual(dwells["baseline"]["unloaded"], [])
        self.assertEqual(dwells["baseline"]["loaded"], [4])
        self.assertGreater(quality["baseline"]["censored_runs"], 0)

    def test_frozen_threshold_check(self):
        report = make_report({p: {mode: [10]*30 for mode in ["off", "unloaded", "loaded"]}
                              for p in ("baseline", "calibration")}, {}, min_samples=20)
        self.assertEqual(report["modes"]["loaded"]["drift_long_dwell_threshold_s"], 30)
        self.assertFalse(check_replay_duration(report, "loaded", 30)["alert"])
        self.assertTrue(check_replay_duration(report, "loaded", 31)["alert"])
        self.assertEqual(check_replay_duration(report, "unknown", 100)["status"], "not_supported")

    def test_no_threshold_when_not_enough_examples(self):
        report = make_report({p: {mode: [10, 11] for mode in ["off", "unloaded", "loaded"]}
                              for p in ("baseline", "calibration")}, {}, min_samples=5)
        self.assertIsNone(report["modes"]["loaded"]["drift_long_dwell_threshold_s"])
        self.assertFalse(report["method"]["evaluation_data_used"])


if __name__ == "__main__":
    unittest.main()

