"""Student 2: dynamic RDF representation layered over the existing static ontology.

All readings/operating states describe the latest *replayed* time, not live reality.
No claim is made that warning signals identify confirmed root causes.
"""
from __future__ import annotations
from pathlib import Path
from rdflib import Graph, Namespace, Literal, RDF, XSD

try:
    from .state_model import APUState, SENSORS
except ImportError:
    from state_model import APUState, SENSORS

EX = Namespace('https://example.org/metropt/')
BASE_ONTOLOGY = Path(__file__).resolve().parents[1] / 'data' / 'apu.ttl'

# Indicated inspection targets only; NOT confirmed failure causes.
WARNING_CANDIDATES = {
    'low_pressure_signal': ('APU_1', 'Reservoirs_1', 'PneumaticPanel_1'),
    'low_oil_level_signal': ('Compressor_1',),
}

class APUKnowledgeGraph:
    def __init__(self, ontology_path: str | Path = BASE_ONTOLOGY):
        self.base = Graph()
        self.base.parse(str(ontology_path), format='turtle')
        self.dynamic = Graph()
        self.dynamic.bind('metro', EX)
        self._check_field_mappings()

    def _check_field_mappings(self):
        available = {str(col) for col in self.base.objects(None, EX.csvColumn)}
        missing = SENSORS - available
        if missing:
            raise ValueError(f'Ontology missing active sensors: {sorted(missing)}')

    def update(self, state: APUState) -> Graph:
        """Replace all previous dynamic triples to prevent stale measurement leakage."""
        g = Graph()
        g.bind('metro', EX)
        a = EX.APU_1
        g.add((a, EX.operatingMode, Literal(state.mode.value)))
        g.add((a, EX.healthStatus, Literal(state.health.value)))
        if state.timestamp is not None:
            g.add((a, EX.stateTimestamp, Literal(state.timestamp.isoformat(), datatype=XSD.dateTime)))
        for name in sorted(SENSORS):
            subject = EX[name]
            value = state.measurements[name]
            timestamp = state.measurement_timestamps[name]
            if value is None or timestamp is None:
                g.add((subject, EX.measurementAvailable, Literal(False, datatype=XSD.boolean)))
                continue
            g.add((subject, EX.measurementAvailable, Literal(True, datatype=XSD.boolean)))
            g.add((subject, EX.latestValue, Literal(value, datatype=XSD.double)))
            g.add((subject, EX.latestTimestamp, Literal(timestamp.isoformat(), datatype=XSD.dateTime)))
        if state.active_dryer_tower is not None:
            g.add((EX.AirDryer_1, EX.activeTower, Literal(state.active_dryer_tower, datatype=XSD.integer)))
        for diagnostic in state.diagnostics:
            node = EX[f'diagnostic_{diagnostic}']
            g.add((node, RDF.type, EX.DiagnosticObservation))
            g.add((node, EX.diagnosticCode, Literal(diagnostic)))
            g.add((a, EX.hasDiagnosticObservation, node))
        g.add((a, EX.uncertainLoadedDurationSeconds,
               Literal(state.uncertain_loaded_duration_s, datatype=XSD.double)))
        for warning in state.warnings:
            event = EX[f'warning_{warning}']
            g.add((event, RDF.type, EX.Warning))
            g.add((event, EX.warningCode, Literal(warning)))
            g.add((a, EX.hasWarning, event))
            for candidate in WARNING_CANDIDATES.get(warning, ()):
                g.add((event, EX.candidateForInspection, EX[candidate]))
        self.dynamic = g
        return self.graph()

    def graph(self) -> Graph:
        result = Graph()
        result.bind('metro', EX)
        for triple in self.base:
            result.add(triple)
        for triple in self.dynamic:
            result.add(triple)
        return result

    def serialize(self, format: str = 'turtle') -> str:
        return self.graph().serialize(format=format)
