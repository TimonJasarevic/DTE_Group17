import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from state_model import APUStateEngine, CompressorMode, HealthStatus

T = datetime(2022, 1, 1, 12, 0, tzinfo=timezone.utc)

class TestAPUStateEngine(unittest.TestCase):
    def test_initial_unknown(self):
        state = APUStateEngine().current_state()
        self.assertEqual(state.mode, CompressorMode.UNKNOWN)
        self.assertEqual(state.health, HealthStatus.UNKNOWN)

    def test_off_unloaded_loaded_transitions(self):
        engine = APUStateEngine()
        self.assertEqual(engine.apply_snapshot(T, {"Motor_Current": 0.1, "DV_electric": 0}).mode, CompressorMode.OFF)
        self.assertEqual(engine.apply_snapshot(T + timedelta(seconds=1), {"Motor_Current": 4.0, "DV_electric": 0}).mode, CompressorMode.UNLOADED)
        self.assertEqual(engine.apply_snapshot(T + timedelta(seconds=2), {"Motor_Current": 7.0, "DV_electric": 1}).mode, CompressorMode.LOADED)
        self.assertEqual(len(engine.transitions), 3)

    def test_warning_not_equal_compressor_mode(self):
        engine = APUStateEngine()
        state = engine.apply_snapshot(T, {"Motor_Current": 7, "DV_electric": 1, "LPS": 1, "Oil_Level": 0})
        self.assertEqual(state.mode, CompressorMode.LOADED)
        self.assertEqual(state.health, HealthStatus.WARNING)
        self.assertEqual(state.warnings, ("low_pressure_signal",))

    def test_no_warning_requires_both_signals(self):
        engine = APUStateEngine()
        self.assertEqual(engine.apply_sensor("LPS", T, 0).health, HealthStatus.UNKNOWN)
        self.assertEqual(engine.apply_sensor("Oil_Level", T, 0).health, HealthStatus.NO_ACTIVE_WARNINGS)

    def test_tower(self):
        engine = APUStateEngine()
        self.assertEqual(engine.apply_sensor("TOWERS", T, 0).active_dryer_tower, 1)
        self.assertEqual(engine.apply_sensor("TOWERS", T, 1).active_dryer_tower, 2)

    def test_stale_and_incoherent(self):
        engine = APUStateEngine(max_age=timedelta(seconds=5), coherence_window=timedelta(seconds=1))
        engine.apply_sensor("Motor_Current", T, 7)
        self.assertEqual(engine.apply_sensor("DV_electric", T + timedelta(seconds=3), 1).mode, CompressorMode.UNKNOWN)
        state = engine.apply_sensor("TOWERS", T + timedelta(seconds=6), 0)
        self.assertIn("Motor_Current", state.stale_sensors)
        self.assertIsNone(state.measurements["Motor_Current"])

    def test_invalid_sensor_and_time(self):
        engine = APUStateEngine()
        with self.assertRaises(ValueError):
            engine.apply_sensor("Motor_Current", datetime(2022, 1, 1), 7)
        with self.assertRaises(ValueError):
            engine.apply_sensor("gpsLat", T, 41.1)
        with self.assertRaises(ValueError):
            engine.apply_sensor("LPS", T, 2)
        engine.apply_sensor("Motor_Current", T, 0)
        with self.assertRaises(ValueError):
            engine.apply_sensor("Motor_Current", T - timedelta(seconds=1), 0)

    def test_startup_not_misclassified(self):
        engine = APUStateEngine()
        state = engine.apply_snapshot(T, {"Motor_Current": 9, "DV_electric": 1})
        self.assertEqual(state.mode, CompressorMode.UNKNOWN)

if __name__ == "__main__":
    unittest.main()
