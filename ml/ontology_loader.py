"""Read the repository's MetroPT schema, preserving CSV feature names."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Mapping, Sequence

from rdflib import Graph, Namespace, RDF

METRO = Namespace('https://example.org/metropt/')
COLUMN_ALIASES = (
    ('TP24', 'TP2'), ('TP34', 'TP3'), ('H14', 'H1'),
    ('Oil_Temperature', 'Oil_temperature'), ('Motor_Current', 'Motor_current'),
    ('DV_electric', 'DV_eletric'), ('TOWERS', 'Towers'), ('Oil_Level', 'Oil_level'),
)


@dataclass
class Topology:
    """Direct component mappings, hierarchy and ontology identity."""

    components: Mapping[str, tuple[str, ...]]
    hierarchy: Mapping[str, tuple[str, ...]]
    gps_columns: tuple[str, ...]
    ontology_sha256: str


class OntologyLoader:
    """Load and validate an ontology against a dataset header without guessing."""

    @staticmethod
    def load(path: str | Path, columns: Sequence[str]) -> Topology:
        content = Path(path).read_bytes()
        return _extract(content, columns)


def _name(term) -> str:
    return str(term).rsplit('/', 1)[-1]


def _extract(content: bytes, columns: Sequence[str]) -> Topology:
    graph = Graph().parse(data=content.decode('utf-8'), format='turtle')
    components = set(graph.subjects(RDF.type, METRO.Component)) | set(graph.subjects(RDF.type, METRO.APU))
    if not components:
        raise ValueError('Ontology has no MetroPT Component or APU entities')
    assets = components | set(graph.subjects(METRO.hasPart)) | set(graph.objects(None, METRO.hasPart))
    fields = set(graph.objects(None, METRO.hasField))
    for kind in (METRO.AnalogSignal, METRO.DigitalSignal, METRO.GPSField):
        fields.update(graph.subjects(RDF.type, kind))
    sensor_columns = {}
    occupied = {}
    for field in sorted(fields, key=str):
        declared = list(graph.objects(field, METRO.csvColumn))
        if len(declared) != 1:
            problem = 'Ambiguous' if len(declared) > 1 else 'Missing or invalid'
            raise ValueError(f'{problem} csvColumn for sensor {field}: {declared}')
        declared_name = str(declared[0])
        alternatives = next((group for group in COLUMN_ALIASES if declared_name in group), (declared_name,))
        matches = [column for column in columns if column in alternatives]
        if not matches:
            raise ValueError(f'Missing CSV mapping for sensor {field}: csvColumn={declared_name!r}, documented names={alternatives}')
        if len(matches) > 1:
            raise ValueError(f'Ambiguous CSV mapping for sensor {field}: {matches}')
        column = matches[0]
        if column in occupied:
            raise ValueError(f'Ambiguous CSV column {column!r}: sensors {occupied[column]} and {field}')
        occupied[column] = field
        sensor_columns[str(field)] = column
    direct = {}
    for component in sorted(components, key=str):
        selected = {sensor_columns[str(field)] for field in graph.objects(component, METRO.hasField)}
        direct[_name(component)] = tuple(column for column in columns if column in selected)
    hierarchy = {
        _name(asset): tuple(sorted(_name(child) for child in graph.objects(asset, METRO.hasPart)))
        for asset in sorted(assets, key=str)
    }
    gps = {sensor_columns[str(field)] for field in graph.subjects(RDF.type, METRO.GPSField)}
    return Topology(
        components=direct, hierarchy=hierarchy,
        gps_columns=tuple(column for column in columns if column in gps),
        ontology_sha256=sha256(content).hexdigest(),
    )
