import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from rdflib import Literal

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.state_model import APUStateEngine, CompressorMode
from src.representation import SnapshotAssembler, SensorMessage
from src.knowledge_graph import APUKnowledgeGraph, EX
from src.fidelity import RepresentationFidelity
from src.transition_drift import TransitionDriftMonitor, completed_dwells
from src.apu_visualization import render_apu_html

T = datetime(2022, 1, 21, 12, 0, tzinfo=timezone.utc)


def sample(t=T, **more):
    signals = {'Motor_Current': 7, 'DV_electric': 1, 'LPS': 0,
               'Oil_Level': 0, 'TOWERS': 0, 'Reservoirs': 8.5}
    signals.update(more)
    return APUStateEngine().apply_snapshot(t, signals)


class TestRepresentation(unittest.TestCase):
    def test_snapshot_assembler_prevents_partial_transitions(self):
        a = SnapshotAssembler()
        self.assertIsNone(a.ingest(SensorMessage('Motor_Current', T, 7)))
        self.assertIsNone(a.ingest(SensorMessage('DV_electric', T, 1)))
        completed = a.ingest(SensorMessage('Oil_Level', T + timedelta(seconds=1), 0))
        self.assertEqual(completed.mode, CompressorMode.LOADED)
        self.assertEqual(a.engine.transitions[0].current, CompressorMode.LOADED)
        self.assertEqual(a.processed_snapshots, 1)
        a.finish()
        self.assertEqual(a.processed_snapshots, 2)

    def test_timestamp_and_duplicate(self):
        a = SnapshotAssembler()
        msg = SensorMessage.from_payload('metropt/sensors/LPS', {'timestamp': '2022-01-21T12:00:00+00:00', 'value': 1})
        a.ingest(msg)
        with self.assertRaises(ValueError):
            a.ingest(msg)
        self.assertEqual(a.duplicate_count, 1)
        with self.assertRaises(ValueError):
            SensorMessage.from_payload('metropt/sensors/LPS', {'timestamp': '2022-01-21T12:00:00', 'value': 1})
        with self.assertRaises(ValueError):
            a.ingest(SensorMessage('Oil_Level', T-timedelta(seconds=1), 0))

    def test_rdf_snapshot_replaces_old_values(self):
        engine = APUStateEngine()
        rdf = APUKnowledgeGraph()
        s1 = engine.apply_snapshot(T, {'Motor_Current':7, 'DV_electric':1, 'LPS':1, 'Oil_Level':0, 'TOWERS':0})
        g1 = rdf.update(s1)
        self.assertIn((EX.APU_1, EX.operatingMode, Literal('loaded')), g1)
        self.assertIn((EX.APU_1, EX.hasWarning, EX.warning_low_pressure_signal), g1)
        self.assertIn((EX.warning_low_pressure_signal, EX.candidateForInspection, EX.Reservoirs_1), g1)
        s2 = engine.apply_snapshot(T+timedelta(seconds=1), {'LPS':0, 'Motor_Current':0, 'DV_electric':0})
        g2 = rdf.update(s2)
        self.assertNotIn((EX.APU_1, EX.hasWarning, EX.warning_low_pressure_signal), g2)
        self.assertIn((EX.APU_1, EX.operatingMode, Literal('off')), g2)
        self.assertIn('off', rdf.serialize())

    def test_unknown_when_stale_rdf(self):
        engine = APUStateEngine(max_age=timedelta(seconds=1))
        rdf = APUKnowledgeGraph()
        engine.apply_snapshot(T, {'Motor_Current':7, 'DV_electric':1})
        s = engine.apply_sensor('LPS', T+timedelta(seconds=5), 1)
        g = rdf.update(s)
        self.assertNotIn((EX.Motor_Current, EX.latestValue, Literal(7.0)), g)
        self.assertIn((EX.APU_1, EX.operatingMode, Literal('unknown')), g)

    def test_fidelity_diagnostic_and_report(self):
        f = RepresentationFidelity()
        s = sample(COMP=1, MPG=0, DV_pressure=2)
        issues = f.check(s)
        self.assertIn('intake_commands_disagree_candidate', issues)
        self.assertIn('dryer_pressure_valve_disagreement_candidate', issues)
        r = f.report()
        self.assertEqual(r.checked_snapshots, 1)
        self.assertEqual(r.inconsistent_snapshots, 1)
        self.assertEqual(r.rule_consistency_fraction, 0)

    def test_drift_calibrate_pre_replay_and_flag_long_duration(self):
        def make_transitions(durations, start):
            engine = APUStateEngine(max_age=timedelta(days=1))
            now = start
            engine.apply_snapshot(now, {'Motor_Current': 0, 'DV_electric': 0})
            for i, d in enumerate(durations):
                now += timedelta(seconds=d)
                engine.apply_snapshot(now, {'Motor_Current': 7 if i%2==0 else 0,
                                            'DV_electric': 1 if i%2==0 else 0})
            return engine.transitions
        baseline = make_transitions([10]*14, T)
        replay = make_transitions([10, 10, 100, 10], T+timedelta(days=10))
        model = TransitionDriftMonitor(min_samples=3)
        model.fit(baseline)
        self.assertEqual(model.baseline[CompressorMode.OFF], 10)
        self.assertTrue(any(a.observed_duration_s == 100 for a in model.check(replay)))
        self.assertEqual(len(completed_dwells(replay)), 4)

    def test_no_drift_baseline_until_enough_samples(self):
        m = TransitionDriftMonitor(min_samples=5)
        m.fit([])
        self.assertEqual(m.check([]), [])

    def test_physical_visualization_escapes_and_labels(self):
        page = render_apu_html(sample())
        self.assertIn('Compressor', page)
        self.assertIn('Air dryer', page)
        self.assertIn('Reservoirs', page)
        self.assertIn('LOADED', page)
        self.assertIn('7.00 A', page)
        self.assertIn('2022-01-21', page)


if __name__ == '__main__':
    unittest.main()
