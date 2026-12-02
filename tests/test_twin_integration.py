"""Integration contract tests; no MQTT broker or real CSV required."""
import unittest
from datetime import datetime
from pathlib import Path
from sys import path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
path.insert(0, str(ROOT))

from src import contract
from src.twin_adapter import TwinProcessor, FrozenDwellMonitor, normalize_snapshot


def snapshot(ts='2022-03-01T00:00:00', seq=20, **updates):
    vals = {name: 0.0 for name in contract.CHANNELS}
    vals.update({'TP3': 9.0, 'Motor_current': 4.0, 'COMP': 1, 'DV_eletric': 0, 'MPG': 1, 'Towers': 0})
    vals.update(updates)
    return {'ts': ts, 'seq': seq, 'pub': 1.0, 'values': vals}


class TestStudent1ToStudent2(unittest.TestCase):
    def test_exact_16_contract_and_aliases(self):
        ts, seq, values = normalize_snapshot(snapshot())
        self.assertEqual(len(values), 16)
        self.assertEqual(values['Motor_Current'], 4)
        self.assertEqual(values['TP34'], 9)
        self.assertIn('DV_electric', values)
        self.assertEqual(ts.utcoffset().total_seconds(), 0)
        self.assertEqual(seq, 20)

    def test_reject_incomplete_and_invalid(self):
        message = snapshot()
        message['values'].pop('TP3')
        with self.assertRaises(ValueError):
            normalize_snapshot(message)
        message = snapshot()
        message['values']['LPS'] = None
        with self.assertRaises(ValueError):
            normalize_snapshot(message)

    def test_real_clock_and_known_state(self):
        engine = TwinProcessor()
        first = engine.process(snapshot())
        self.assertEqual(first['mode'], 'unloaded')
        self.assertEqual(first['source'], contract.SNAPSHOT_TOPIC)
        second = engine.process(snapshot('2022-03-01T00:00:01', 21,
                                         Motor_current=5.9, DV_eletric=1, COMP=0, MPG=0, LPS=1))
        self.assertEqual(second['mode'], 'loaded')
        self.assertIn('low_pressure_signal', second['warnings'])
        self.assertEqual(engine.fidelity.checked, 2)
        self.assertIsNone(engine.process(snapshot('2022-03-01T00:00:01', 21)))

    def test_drift_frozen_gap_reset(self):
        drift = FrozenDwellMonitor(
            {'modes': {'off': {'drift_long_dwell_threshold_s': 5},
                       'loaded': {'drift_long_dwell_threshold_s': None}}},
            {'long_command_threshold_s': 3}, max_gap_s=10)
        drift.update(datetime.fromisoformat('2022-01-01T00:00:00+00:00'), 'off', 0)
        self.assertIn('LONG_OFF_DWELL', drift.update(datetime.fromisoformat('2022-01-01T00:00:06+00:00'), 'off', 0)['alerts'])
        after = drift.update(datetime.fromisoformat('2022-01-01T00:20:00+00:00'), 'off', 0)
        self.assertTrue(after['reset_after_gap'])
        self.assertEqual(after['mode_duration_s'], 0)
        self.assertFalse(after['alerts'])
        self.assertFalse(after['loaded_physical_duration_calibrated'])

    def test_loaded_command_independent_of_physical_loaded(self):
        engine = TwinProcessor(command_config={'long_command_threshold_s': 2})
        for i in range(5):
            res = engine.process(snapshot(f'2022-03-01T00:00:0{i}', 40+i,
                                          Motor_current=4.8, DV_eletric=1, COMP=0, MPG=0))
        self.assertEqual(res['mode'], 'unknown')
        self.assertIn('LONG_LOADED_COMMAND', res['drift']['alerts'])
        self.assertIsNone(res['drift']['mode_threshold_s'])

    def test_gap_resets_even_same_command(self):
        engine = TwinProcessor(command_config={'long_command_threshold_s': 3})
        engine.process(snapshot(seq=1, DV_eletric=1, COMP=0))
        result = engine.process(snapshot('2022-03-01T00:10:00', 2, DV_eletric=1, COMP=0))
        self.assertEqual(result['drift']['loaded_command_duration_s'], 0)
        self.assertTrue(result['drift']['reset_after_gap'])


if __name__ == '__main__':
    unittest.main()
