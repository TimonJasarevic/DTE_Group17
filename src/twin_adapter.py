"""Student 1 replay snapshot -> Student 2 APU representation, independent of MQTT.

The dataset carries timezone-naive timestamps. Apply a *declared* fixed offset for
internal datetime arithmetic; this is NOT evidence of the original recording zone.
No calibration is fitted or changed while replaying.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from math import isfinite
from typing import Any, Mapping

try:
    from . import contract as c
    from .state_model import APUStateEngine
    from .knowledge_graph import APUKnowledgeGraph
    from .fidelity import RepresentationFidelity
except ImportError:  # docker script execution `python src/twin_consumer.py`
    import contract as c
    from state_model import APUStateEngine
    from knowledge_graph import APUKnowledgeGraph
    from fidelity import RepresentationFidelity

# Student 1 raw field names -> Student 2 ontology / model field names.
RAW_TO_MODEL = {
    'TP2': 'TP24', 'TP3': 'TP34', 'H1': 'H14',
    'Oil_temperature': 'Oil_Temperature', 'Motor_current': 'Motor_Current',
    'DV_eletric': 'DV_electric', 'Towers': 'TOWERS', 'Oil_level': 'Oil_Level',
}
ALL_FIELDS = frozenset(c.CHANNELS)


def parse_replay_time(value: str, offset: str = '+00:00') -> datetime:
    """Treat source times as offset-labelled *for ordering only* (no conversion)."""
    if not isinstance(value, str):
        raise ValueError('Replay timestamp must be ISO datetime string')
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is not None:
        return dt
    if len(offset) != 6 or offset[0] not in '+-' or offset[3] != ':':
        raise ValueError('Offset must be of the form +HH:MM or -HH:MM')
    sign = 1 if offset[0] == '+' else -1
    h, m = int(offset[1:3]), int(offset[4:6])
    if h > 23 or m > 59:
        raise ValueError('Invalid offset')
    return dt.replace(tzinfo=timezone(sign * timedelta(hours=h, minutes=m)))


def normalize_snapshot(payload: Mapping[str, Any], offset: str = '+00:00') -> tuple[datetime, int, dict[str, float]]:
    """Strictly validate the *complete* snapshot topic, not per-sensor messages."""
    if not isinstance(payload, Mapping):
        raise ValueError('Snapshot must be JSON object')
    seq = payload.get('seq')
    if type(seq) is not int or seq < 0:
        raise ValueError('Snapshot needs nonnegative integer seq')
    timestamp = parse_replay_time(payload.get('ts'), offset)
    values = payload.get('values')
    if not isinstance(values, dict) or set(values) != ALL_FIELDS:
        raise ValueError('Snapshot must contain exactly the 16 contract channels')
    normalized = {}
    for raw, val in values.items():
        if isinstance(val, bool) or not isinstance(val, (float, int)) or not isfinite(val):
            raise ValueError(f'Invalid sensor value: {raw}')
        normalized[RAW_TO_MODEL.get(raw, raw)] = float(val)
    return timestamp, seq, normalized


class FrozenDwellMonitor:
    """Online elapsed-duration checker using *frozen* pre-replay limits."""
    def __init__(self, mode_config: dict | None = None, command_config: dict | None = None, max_gap_s: float = 10.0):
        self.mode_limits = {}
        for name, info in (mode_config or {}).get('modes', {}).items():
            limit = info.get('drift_long_dwell_threshold_s')
            if limit is not None:
                self.mode_limits[name] = float(limit)
        raw_limit = (command_config or {}).get('long_command_threshold_s')
        self.command_limit = float(raw_limit) if raw_limit is not None else None
        self.max_gap_s = max_gap_s
        self.last_time = None
        self.mode = None
        self.mode_start = None
        self.command = None
        self.command_start = None

    def update(self, ts: datetime, mode: str, dv: float) -> dict:
        gap = self.last_time is not None and (ts - self.last_time).total_seconds() > self.max_gap_s
        if self.last_time is not None and ts <= self.last_time:
            raise ValueError('Drift monitor requires strictly increasing timestamps')
        if gap or mode != self.mode:
            self.mode_start = ts
            self.mode = mode
        cmd = bool(dv == 1)
        if gap or cmd != self.command:
            self.command_start = ts
            self.command = cmd
        self.last_time = ts
        mode_seconds = (ts - self.mode_start).total_seconds()
        command_seconds = (ts - self.command_start).total_seconds() if cmd else 0.0
        mode_limit = self.mode_limits.get(mode)
        # Loaded physical-state duration stays explicitly uncalibrated.
        events = []
        if mode_limit is not None and mode_seconds > mode_limit:
            events.append('LONG_' + mode.upper() + '_DWELL')
        if cmd and self.command_limit is not None and command_seconds > self.command_limit:
            events.append('LONG_LOADED_COMMAND')
        return {'mode_duration_s': mode_seconds, 'loaded_command_duration_s': command_seconds,
                'mode_threshold_s': mode_limit, 'loaded_command_threshold_s': self.command_limit,
                'alerts': events, 'reset_after_gap': gap,
                'loaded_physical_duration_calibrated': 'loaded' in self.mode_limits}


class TwinProcessor:
    """Process a coherent snapshot in one call; JSON-safe result ready for MQTT."""
    def __init__(self, offset: str = '+00:00', mode_config=None, command_config=None):
        self.offset = offset
        self.engine = APUStateEngine()
        self.fidelity = RepresentationFidelity()
        self.drift = FrozenDwellMonitor(mode_config, command_config)
        self.last_seq = None
        self.last_ts = None
        self.last_result = None
        self.latest_ml = None

    def process(self, payload: Mapping[str, Any]) -> dict | None:
        ts, seq, values = normalize_snapshot(payload, self.offset)
        if self.last_seq is not None:
            if seq <= self.last_seq:
                return None  # duplicate or late packet, no bogus extra transition
            if ts <= self.last_ts:
                raise ValueError('Sequence/time mismatch')
        state = self.engine.apply_snapshot(ts, values)
        issues = self.fidelity.check(state)
        drift = self.drift.update(ts, state.mode.value, values['DV_electric'])
        result = {
            'ts': payload['ts'], 'seq': seq, 'source': 'metropt/apu/snapshot',
            'mode': state.mode.value, 'health': state.health.value,
            'warnings': list(state.warnings), 'diagnostics': list(state.diagnostics),
            'diagnostic_duration_s': state.uncertain_loaded_duration_s,
            'active_dryer_tower': state.active_dryer_tower,
            'measurements': state.measurements,
            'stale_sensors': list(state.stale_sensors),
            'fidelity_issues': list(issues), 'fidelity_checked_snapshots': self.fidelity.checked,
            'drift': drift,
            'calibration': 'frozen pre-replay, provisional',
            'note': 'Digital shadow state, not verified equipment fault diagnosis',
        }
        self.last_seq, self.last_ts, self.last_result = seq, ts, result
        result['ml'] = self._ml_state()
        return result

    def process_ml(self, payload):
        """Keep one timestamped prediction; do not attach it as a new sensor reading."""
        timestamp = parse_replay_time(payload['timestamp'], self.offset)
        seq = payload['seq']
        if type(seq) is not int or seq < 0:
            raise ValueError('ML result needs nonnegative integer seq')
        if self.last_result is None or seq > self.last_seq or timestamp > self.last_ts:
            return None
        if (seq == self.last_seq) != (timestamp == self.last_ts):
            raise ValueError('ML sequence/time mismatch')
        if self.latest_ml is not None:
            if seq <= self.latest_ml['seq']:
                return None
            if timestamp <= parse_replay_time(self.latest_ml['timestamp'], self.offset):
                raise ValueError('ML sequence/time mismatch')
        self.latest_ml = payload
        self.last_result = dict(self.last_result, ml=self._ml_state())
        return self.last_result

    def _ml_state(self):
        if self.latest_ml is None:
            return None
        matches = (self.latest_ml['seq'] == self.last_seq and
                   parse_replay_time(self.latest_ml['timestamp'], self.offset) == self.last_ts)
        return dict(self.latest_ml, matches_snapshot=matches)
