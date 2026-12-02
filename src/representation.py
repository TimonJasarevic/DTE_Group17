"""Student 2: MQTT-independent, replay-time coherent APU representation.

The caller provides individual decoded sensor messages (Student 1 owns MQTT).
A new dataset timestamp closes the preceding timestamp's snapshot; this
prevents same-timestamp MQTT delivery order from manufacturing transitions.
"""
from __future__ import annotations

from datetime import datetime
from dataclasses import dataclass
from typing import Any, Mapping

try:
    from .state_model import APUStateEngine, APUState, SENSORS
except ImportError:
    from state_model import APUStateEngine, APUState, SENSORS


def parse_timestamp(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    else:
        raise ValueError('timestamp must be ISO 8601 string or datetime')
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError('Absolute offset-aware timestamp required; localize the CSV in the replay service')
    return dt


@dataclass(frozen=True)
class SensorMessage:
    sensor: str
    timestamp: datetime
    value: float

    @classmethod
    def from_payload(cls, topic: str, payload: Mapping[str, Any], topic_prefix: str = 'metropt/sensors/') -> 'SensorMessage':
        """Expected topic `metropt/sensors/Motor_Current`, payload {timestamp,value}.

        Also accepts payload['sensor'] only if it matches the topic. Student 1 may
        map their MQTT topic/payload format into SensorMessage directly.
        """
        if not topic.startswith(topic_prefix):
            raise ValueError('Unexpected MQTT topic')
        sensor = topic[len(topic_prefix):]
        if sensor not in SENSORS:
            raise ValueError(f'Unexpected sensor {sensor}')
        if 'sensor' in payload and payload['sensor'] != sensor:
            raise ValueError('Topic/payload sensor mismatch')
        return cls(sensor, parse_timestamp(payload['timestamp']), payload['value'])


class SnapshotAssembler:
    """Groups individual chronological messages by exact dataset timestamp.

    Call `finish()` at end of replay, and after time-range cutoffs. A one-timestamp
    delay is intentional: it avoids intra-timestamp partial/incoherent updates.
    No wall-clock delays or broker semantics are imposed here.
    """
    def __init__(self, engine: APUStateEngine | None = None):
        self.engine = engine if engine is not None else APUStateEngine()
        self.pending_timestamp: datetime | None = None
        self.pending: dict[str, float] = {}
        self.duplicate_count = 0
        self.processed_snapshots = 0

    def ingest(self, message: SensorMessage) -> APUState | None:
        timestamp = parse_timestamp(message.timestamp)
        if message.sensor not in SENSORS:
            raise ValueError(f'Unknown sensor: {message.sensor}')
        if self.pending_timestamp is None:
            self.pending_timestamp = timestamp
        if timestamp < self.pending_timestamp:
            raise ValueError('Late/out-of-order message: replay must deliver chronological timestamps')
        completed = None
        if timestamp > self.pending_timestamp:
            completed = self._commit()
            self.pending_timestamp = timestamp
        if message.sensor in self.pending:
            self.duplicate_count += 1
            raise ValueError('Duplicate sensor in the same timestamp; resolve duplicate policy upstream')
        self.pending[message.sensor] = message.value
        return completed

    def finish(self) -> APUState | None:
        if self.pending_timestamp is None:
            return None
        completed = self._commit()
        self.pending_timestamp = None
        return completed

    def _commit(self) -> APUState:
        assert self.pending_timestamp is not None
        result = self.engine.apply_snapshot(self.pending_timestamp, self.pending)
        self.pending = {}
        self.processed_snapshots += 1
        return result
