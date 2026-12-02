"""Synthetic regression tests for time-aware diagnostic observations."""
import unittest
from datetime import datetime, timedelta, timezone

from src.state_model import APUStateEngine, HealthStatus
from src.knowledge_graph import APUKnowledgeGraph, EX
from src.apu_visualization import render_apu_html

T = datetime(2022, 1, 10, 6, 30, 42, tzinfo=timezone.utc)


class TestTimedDiagnostics(unittest.TestCase):
    def setUp(self):
        self.e = APUStateEngine()

    def snap(self, seconds, amps, valve=1, comp=0, lps=1):
        return self.e.apply_snapshot(T + timedelta(seconds=seconds), {
            'Motor_Current': amps, 'DV_electric': valve,
            'COMP': comp, 'LPS': lps, 'Oil_Level': 0,
        })

    def test_short_medium_long_and_recovery(self):
        self.assertIn('POSSIBLE_OPERATING_TRANSITION', self.snap(0, 5).diagnostics)
        for second in range(1, 11):
            self.snap(second, 5)
        self.assertIn('EXTENDED_LOADED_STATE_UNCERTAINTY', self.snap(11, 5).diagnostics)
        for second in range(12, 61):
            self.snap(second, 5)
        later = self.snap(61, 5)
        self.assertIn('LOW_CURRENT_UNDER_LOAD', later.diagnostics)
        self.assertEqual(later.uncertain_loaded_duration_s, 61)
        self.assertEqual(later.health, HealthStatus.WARNING)
        self.assertEqual(self.snap(62, 5.9).diagnostics, ())

    def test_zero_motor_and_control_conflict(self):
        self.assertIn('POSSIBLE_OPERATING_TRANSITION', self.snap(0, 0).diagnostics)
        for second in range(1, 61):
            self.snap(second, 0)
        self.assertIn('MOTOR_NOT_DRAWING_CURRENT', self.snap(61, 0).diagnostics)
        self.assertIn('CONTROL_SIGNAL_CONFLICT', self.snap(62, 0, comp=1).diagnostics)

    def test_reset_after_gap_and_category_change(self):
        self.snap(0, 5)
        # 20-second gap is beyond max_age, so this is a fresh episode.
        renewed = self.snap(20, 5)
        self.assertEqual(renewed.uncertain_loaded_duration_s, 0)
        self.assertIn('POSSIBLE_OPERATING_TRANSITION', renewed.diagnostics)
        self.assertEqual(self.snap(21, 0).uncertain_loaded_duration_s, 0)

    def test_rdf_and_html(self):
        self.snap(0, 5)
        for second in range(1, 61):
            self.snap(second, 5)
        state = self.snap(61, 5)
        rdf = APUKnowledgeGraph().update(state)
        self.assertIn((EX.APU_1, EX.hasDiagnosticObservation,
                       EX.diagnostic_LOW_CURRENT_UNDER_LOAD), rdf)
        self.assertIn('LOW_CURRENT_UNDER_LOAD', render_apu_html(state))


if __name__ == '__main__':
    unittest.main()
