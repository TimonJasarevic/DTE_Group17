import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from src.evaluate_heldout import evaluate, load_thresholds


class TestHeldoutEvaluation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.thresholds = {'off': 2.0, 'unloaded': 2.0, 'loaded': None, 'loaded_command': 2.0}

    def write(self, records):
        path = self.root / 'small.csv'
        pd.DataFrame(records).to_csv(path, index=False)
        return path

    @staticmethod
    def row(t, current, valve, lps=0, tp3=9.0, comp=None):
        return {'timestamp': f'2022-02-21 00:00:{t:02d}', 'Motor_current': current,
                'DV_eletric': valve, 'COMP': 1-valve if comp is None else comp,
                'LPS': lps, 'Oil_level': 0, 'TP3': tp3}

    def test_completed_alerts_and_chunk_invariance(self):
        # complete off run 1..3 and complete loaded-command run 4..6
        records = [self.row(0, 4, 0), self.row(1, 0, 0), self.row(2, 0, 0),
                   self.row(3, 0, 0), self.row(4, 6, 1, 1, 6),
                   self.row(5, 6, 1, 1, 6), self.row(6, 6, 1, 0, 9),
                   self.row(7, 4, 0)]
        path = self.write(records)
        a, alerts_a = evaluate(path, self.thresholds, chunksize=2)
        b, alerts_b = evaluate(path, self.thresholds, chunksize=20)
        self.assertEqual(a, b)
        self.assertEqual(alerts_a, alerts_b)
        self.assertEqual(a['alert_counts']['off'], 1)
        self.assertEqual(a['alert_counts']['loaded_command'], 1)
        self.assertEqual(a['alert_counts']['loaded'], 0)
        cmd_alert = next(x for x in alerts_a if x['metric'] == 'loaded_command')
        self.assertEqual(cmd_alert['lps_active_readings'], 2)
        self.assertEqual(cmd_alert['duration_s'], 3)

    def test_gap_censors_and_never_joins(self):
        path = self.write([self.row(0, 4, 0), self.row(1, 0, 0),
                           self.row(2, 0, 0), self.row(10, 0, 0),
                           self.row(11, 0, 0), self.row(12, 4, 0)])
        report, alerts = evaluate(path, self.thresholds, chunksize=2)
        self.assertEqual(report['alert_counts']['off'], 0)
        self.assertEqual(report['mode_episodes'].get('off_completed', 0), 0)
        self.assertEqual(report['mode_episodes'].get('time_gaps'), 1)
        self.assertFalse(alerts)

    def test_pre_replay_ignored_and_uncalibrated(self):
        records = [self.row(0, 4, 0), self.row(1, 6, 1), self.row(2, 6, 1),
                   self.row(3, 6, 1), self.row(4, 4, 0)]
        path = self.write(records)
        report, _ = evaluate(path, self.thresholds, chunksize=3)
        self.assertEqual(report['mode_episodes']['loaded_uncalibrated_completed'], 1)
        self.assertEqual(report['alert_counts']['loaded'], 0)
        frame = pd.read_csv(path)
        frame.loc[0, 'timestamp'] = '2022-02-20 23:59:59'
        frame.to_csv(path, index=False)
        changed, _ = evaluate(path, self.thresholds, chunksize=2)
        self.assertEqual(changed['quality']['rows'], 4)

    def test_frozen_json_loaded_and_no_loaded_guess(self):
        drift = self.root / 'drift.json'
        cmd = self.root / 'command.json'
        drift.write_text(json.dumps({'method': {'evaluation_data_used': False},
            'modes': {'off': {'status': 'provisional_calibrated', 'drift_long_dwell_threshold_s': 1816.16},
                      'unloaded': {'status': 'provisional_calibrated', 'drift_long_dwell_threshold_s': 1251},
                      'loaded': {'status': 'insufficient_clean_dwells', 'drift_long_dwell_threshold_s': None}}}))
        cmd.write_text(json.dumps({'evaluation_data_used': False, 'status': 'provisional_calibrated',
                                   'long_command_threshold_s': 327}))
        values = load_thresholds(drift, cmd)
        self.assertEqual(values['loaded_command'], 327)
        self.assertIsNone(values['loaded'])
        cmd.write_text(json.dumps({'evaluation_data_used': True, 'status': 'provisional_calibrated',
                                   'long_command_threshold_s': 327}))
        with self.assertRaises(ValueError):
            load_thresholds(drift, cmd)


if __name__ == '__main__':
    unittest.main()
