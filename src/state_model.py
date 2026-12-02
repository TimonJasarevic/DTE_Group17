"""Student 2: explainable APU state model for the 2022 MetroPT dataset.

This is a deterministic state estimator, NOT a predictive maintenance model.
Input names match the 2022 MetroPT CSV and existing RDF ontology.

The `apply_snapshot` API is recommended when receiving several same-timestamp
messages from MQTT: group them before evaluating transitions to avoid transient
states caused solely by the arrival order of individual messages.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from math import isfinite
from typing import Mapping


SENSORS = frozenset({
    "TP24", "TP34", "H14", "DV_pressure", "Reservoirs",
    "Oil_Temperature", "Flowmeter", "Motor_Current", "COMP",
    "DV_electric", "TOWERS", "MPG", "LPS", "Pressure_switch",
    "Oil_Level", "Caudal_impulses",
})
DIGITAL_SENSORS = frozenset({
    "COMP", "DV_electric", "TOWERS", "MPG", "LPS",
    "Pressure_switch", "Oil_Level", "Caudal_impulses",
})


class CompressorMode(str, Enum):
    UNKNOWN = "unknown"
    OFF = "off"
    UNLOADED = "unloaded"
    LOADED = "loaded"


class HealthStatus(str, Enum):
    UNKNOWN = "unknown"
    NO_ACTIVE_WARNINGS = "no_active_warnings"
    WARNING = "warning"


@dataclass(frozen=True)
class Reading:
    timestamp: datetime
    value: float


@dataclass(frozen=True)
class Transition:
    timestamp: datetime
    previous: CompressorMode
    current: CompressorMode


@dataclass(frozen=True)
class APUState:
    timestamp: datetime | None
    mode: CompressorMode
    health: HealthStatus
    warnings: tuple[str, ...]
    active_dryer_tower: int | None
    measurements: dict[str, float | None]
    measurement_timestamps: dict[str, datetime | None]
    stale_sensors: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    uncertain_loaded_duration_s: float = 0.0


@dataclass
class APUStateEngine:
    """Derive interpretable states from chronological sensor updates.

    Parameters are conservative engineering heuristics, not manufacturer specs.
    `max_age` and `coherence_window` should be evaluated on actual replay data.
    """

    max_age: timedelta = timedelta(seconds=10)
    coherence_window: timedelta = timedelta(seconds=2)
    off_current_max: float = 1.5
    unloaded_current_max: float = 5.5
    _readings: dict[str, Reading] = field(default_factory=dict, init=False)
    _time: datetime | None = field(default=None, init=False)
    _mode: CompressorMode = field(default=CompressorMode.UNKNOWN, init=False)
    _loaded_low_start: datetime | None = field(default=None, init=False)
    _loaded_low_category: str | None = field(default=None, init=False)
    _last_snapshot_time: datetime | None = field(default=None, init=False)
    transitions: list[Transition] = field(default_factory=list, init=False)

    def apply_sensor(self, sensor: str, timestamp: datetime, value: float) -> APUState:
        """Consume one reading. The caller should buffer simultaneous records."""
        return self.apply_snapshot(timestamp, {sensor: value})

    def apply_snapshot(self, timestamp: datetime, values: Mapping[str, float]) -> APUState:
        """Apply distinct sensor readings recorded at one absolute timestamp."""
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("An offset-aware absolute timestamp is required")
        if self._time is not None and timestamp < self._time:
            raise ValueError("Out-of-order timestamp: replay must be chronological")
        if not values:
            raise ValueError("Snapshot must contain at least one sensor")
        unknown = set(values) - SENSORS
        if unknown:
            raise ValueError(f"Unknown sensor(s): {sorted(unknown)}")
        for sensor, value in values.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f"Invalid numeric value for {sensor}: {value!r}")
            if sensor in DIGITAL_SENSORS and value not in (0, 1):
                raise ValueError(f"Digital sensor {sensor} must be 0 or 1")
        # Reset episode timers across missing recording periods. Never count
        # an offline interval as continuous observed operation.
        if (self._last_snapshot_time is not None
                and timestamp - self._last_snapshot_time > self.max_age):
            self._loaded_low_start = None
            self._loaded_low_category = None
        self._last_snapshot_time = timestamp
        for sensor, value in values.items():
            self._readings[sensor] = Reading(timestamp, float(value))
        self._time = timestamp
        self._update_loaded_diagnostic()
        state = self.current_state()
        if state.mode != self._mode:
            self.transitions.append(Transition(timestamp, self._mode, state.mode))
            self._mode = state.mode
        return state

    def _fresh(self, sensor: str) -> Reading | None:
        reading = self._readings.get(sensor)
        if reading is None or self._time is None:
            return None
        if self._time - reading.timestamp > self.max_age:
            return None
        return reading

    def _infer_mode(self) -> CompressorMode:
        motor = self._fresh("Motor_Current")
        valve = self._fresh("DV_electric")
        # Avoid mixing remote-time samples as if measured simultaneously.
        if motor is None or valve is None:
            return CompressorMode.UNKNOWN
        if abs(motor.timestamp - valve.timestamp) > self.coherence_window:
            return CompressorMode.UNKNOWN
        amps = motor.value
        if amps < self.off_current_max and valve.value == 0:
            return CompressorMode.OFF
        if self.off_current_max <= amps < self.unloaded_current_max and valve.value == 0:
            return CompressorMode.UNLOADED
        if self.unloaded_current_max <= amps < 8.5 and valve.value == 1:
            return CompressorMode.LOADED
        # E.g. ~9 A during startup, or contradictory current/valve readings.
        return CompressorMode.UNKNOWN

    def _update_loaded_diagnostic(self) -> None:
        """Track observed low-current periods while the loaded command is active.

        Thresholds are provisional descriptive rules; these are not confirmed
        faults. A fresh motor and command reading are both required.
        """
        motor = self._fresh("Motor_Current")
        valve = self._fresh("DV_electric")
        category = None
        if (motor is not None and valve is not None
                and abs(motor.timestamp - valve.timestamp) <= self.coherence_window
                and valve.value == 1 and motor.value < self.unloaded_current_max):
            category = ("MOTOR_NOT_DRAWING_CURRENT" if
                        abs(motor.value) < self.off_current_max else
                        "LOW_CURRENT_UNDER_LOAD")
        if category != self._loaded_low_category:
            self._loaded_low_start = self._time if category else None
            self._loaded_low_category = category

    def _diagnostic_info(self) -> tuple[tuple[str, ...], float]:
        diagnostics = []
        elapsed = 0.0
        if self._loaded_low_category and self._loaded_low_start and self._time:
            elapsed = max(0.0, (self._time - self._loaded_low_start).total_seconds())
            if elapsed > 60:
                diagnostics.append(self._loaded_low_category)
            elif elapsed > 10:
                diagnostics.append("EXTENDED_LOADED_STATE_UNCERTAINTY")
            else:
                diagnostics.append("POSSIBLE_OPERATING_TRANSITION")
        comp = self._fresh("COMP")
        valve = self._fresh("DV_electric")
        if (comp and valve and
                abs(comp.timestamp - valve.timestamp) <= self.coherence_window
                and comp.value != 1 - valve.value):
            diagnostics.append("CONTROL_SIGNAL_CONFLICT")
        return tuple(diagnostics), elapsed

    def current_state(self) -> APUState:
        readings = {
            name: self._fresh(name) for name in sorted(SENSORS)
        }
        warnings = []
        low_pressure = readings["LPS"]
        low_oil = readings["Oil_Level"]
        if low_pressure is not None and low_pressure.value == 1:
            warnings.append("low_pressure_signal")
        if low_oil is not None and low_oil.value == 1:
            warnings.append("low_oil_level_signal")
        if warnings:
            health = HealthStatus.WARNING
        elif low_pressure is not None and low_oil is not None:
            health = HealthStatus.NO_ACTIVE_WARNINGS
        else:
            health = HealthStatus.UNKNOWN
        tower = readings["TOWERS"]
        diagnostics, elapsed = self._diagnostic_info()
        return APUState(
            timestamp=self._time,
            mode=self._infer_mode(),
            health=health,
            warnings=tuple(warnings),
            active_dryer_tower=(int(tower.value) + 1 if tower else None),
            measurements={k: (v.value if v else None) for k, v in readings.items()},
            measurement_timestamps={k: (v.timestamp if v else None) for k, v in readings.items()},
            stale_sensors=tuple(k for k, v in readings.items() if v is None),
            diagnostics=diagnostics,
            uncertain_loaded_duration_s=elapsed,
        )
