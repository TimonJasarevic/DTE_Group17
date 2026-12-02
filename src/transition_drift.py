"""Student 2: replay-time state-duration drift, calibrated strictly before replay.

Use a healthy, chronological calibration period and do not update baselines online.
UNKNOWN segments are excluded because they reflect missing/inconsistent evidence.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import timedelta
from statistics import median

try:
    from .state_model import CompressorMode, Transition
except ImportError:
    from state_model import CompressorMode, Transition


@dataclass(frozen=True)
class StateDwell:
    mode: CompressorMode
    duration_s: float


def completed_dwells(transitions: list[Transition], max_gap: timedelta | None = None) -> list[StateDwell]:
    """Only a transition from a known mode closes a dwell (right-censored last omitted)."""
    completed: list[StateDwell] = []
    for first, last in zip(transitions, transitions[1:]):
        if first.current != last.previous or first.current == CompressorMode.UNKNOWN:
            continue
        delta = last.timestamp - first.timestamp
        if delta.total_seconds() < 0 or (max_gap and delta > max_gap):
            continue
        completed.append(StateDwell(first.current, delta.total_seconds()))
    return completed


@dataclass(frozen=True)
class DriftAlert:
    mode: CompressorMode
    observed_duration_s: float
    baseline_median_s: float
    ratio: float
    reason: str


@dataclass
class TransitionDriftMonitor:
    """Simple explainable long-dwell detector (not a statistical drift proof).

    Baseline must be fitted on an earlier healthy/calibration period.
    A minimum number of complete dwell episodes per mode prevents overclaiming.
    """
    ratio_limit: float = 3.0
    min_samples: int = 5
    baseline: dict[CompressorMode, float] = field(default_factory=dict)
    sample_counts: dict[CompressorMode, int] = field(default_factory=dict)

    def fit(self, historical_transitions: list[Transition]) -> None:
        grouped: dict[CompressorMode, list[float]] = {}
        for dwell in completed_dwells(historical_transitions):
            if dwell.duration_s > 0:
                grouped.setdefault(dwell.mode, []).append(dwell.duration_s)
        self.baseline = {mode: median(samples) for mode, samples in grouped.items() if len(samples) >= self.min_samples}
        self.sample_counts = {mode: len(samples) for mode, samples in grouped.items()}

    def check(self, replay_transitions: list[Transition]) -> list[DriftAlert]:
        alerts = []
        for dwell in completed_dwells(replay_transitions):
            base = self.baseline.get(dwell.mode)
            if base is not None and base > 0 and dwell.duration_s > base * self.ratio_limit:
                alerts.append(DriftAlert(dwell.mode, dwell.duration_s, base, dwell.duration_s / base, 'long_dwell'))
        return alerts
