"""Student 2: testable representation consistency checks (not ground truth)."""
from __future__ import annotations
from dataclasses import dataclass, field

try:
    from .state_model import APUState, CompressorMode
except ImportError:
    from state_model import APUState, CompressorMode


@dataclass(frozen=True)
class FidelityReport:
    checked_snapshots: int
    known_mode_snapshots: int
    inconsistent_snapshots: int
    issues: dict[str, int]
    # This is rules-vs-readings consistency, NOT measured accuracy vs APU labels.
    @property
    def rule_consistency_fraction(self) -> float | None:
        if not self.checked_snapshots:
            return None
        return 1 - self.inconsistent_snapshots / self.checked_snapshots


@dataclass
class RepresentationFidelity:
    checked: int = 0
    known: int = 0
    inconsistent: int = 0
    counts: dict[str, int] = field(default_factory=dict)

    def check(self, state: APUState) -> tuple[str, ...]:
        """Check physical signal cross-consistency; do not call this verified accuracy."""
        self.checked += 1
        if state.mode != CompressorMode.UNKNOWN:
            self.known += 1
        m = state.measurements
        issues: list[str] = []
        if state.mode == CompressorMode.LOADED and m.get('DV_electric') != 1:
            issues.append('loaded_without_outlet_command')
        if state.mode == CompressorMode.OFF and m.get('Motor_Current') is not None and m['Motor_Current'] >= 1.5:
            issues.append('off_with_high_motor_current')
        if m.get('DV_pressure') is not None and m.get('DV_electric') is not None:
            # Diagnostic only, not a proof: pressure can lag commands.
            if m['DV_electric'] == 1 and m['DV_pressure'] > 1:
                issues.append('dryer_pressure_valve_disagreement_candidate')
        if m.get('COMP') is not None and m.get('MPG') is not None and m['COMP'] != m['MPG']:
            issues.append('intake_commands_disagree_candidate')
        if issues:
            self.inconsistent += 1
        for issue in issues:
            self.counts[issue] = self.counts.get(issue, 0) + 1
        return tuple(issues)

    def report(self) -> FidelityReport:
        return FidelityReport(self.checked, self.known, self.inconsistent, dict(self.counts))
