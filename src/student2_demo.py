"""Runnable demonstration of Student 2 components, without MQTT or CSV dependencies.

Usage from repository root: python -m src.student2_demo
Writes demo artifacts under output/student2/ (ignored by Git if desired).
All demo readings are ILLUSTRATIVE, NOT the MetroPT data.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .apu_visualization import render_apu_html
from .fidelity import RepresentationFidelity
from .knowledge_graph import APUKnowledgeGraph
from .representation import SensorMessage, SnapshotAssembler


def main():
    out = Path('output/student2')
    out.mkdir(parents=True, exist_ok=True)
    t = datetime(2022, 1, 21, 12, 0, tzinfo=timezone.utc)
    assembler = SnapshotAssembler()
    rdf = APUKnowledgeGraph()
    fidelity = RepresentationFidelity()
    snapshots = [
        {'Motor_Current': 0.1, 'DV_electric': 0, 'LPS': 0, 'Oil_Level': 0, 'TOWERS': 0},
        {'Motor_Current': 4.0, 'DV_electric': 0, 'LPS': 0, 'Oil_Level': 0, 'TOWERS': 0},
        {'Motor_Current': 7.0, 'DV_electric': 1, 'LPS': 0, 'Oil_Level': 0, 'TOWERS': 1},
        {'Motor_Current': 7.0, 'DV_electric': 1, 'LPS': 1, 'Oil_Level': 0, 'TOWERS': 1},
    ]
    last = None
    for i, sample in enumerate(snapshots):
        timestamp = t + timedelta(seconds=i)
        for sensor, value in sample.items():
            completed = assembler.ingest(SensorMessage(sensor, timestamp, value))
            if completed is not None:
                last = completed
                rdf.update(last)
                fidelity.check(last)
    completed = assembler.finish()
    if completed is not None:
        last = completed
        rdf.update(last)
        fidelity.check(last)
    assert last is not None
    (out / 'apu_schematic.html').write_text(render_apu_html(last), encoding='utf-8')
    (out / 'apu_state.ttl').write_text(rdf.serialize(), encoding='utf-8')
    print(f'Last state: mode={last.mode.value} health={last.health.value} warnings={last.warnings}')
    print(f'Computed transitions: {len(assembler.engine.transitions)}')
    print(f'Representation consistency summary: {fidelity.report()}')
    print(f'Artifacts: {out / "apu_schematic.html"}, {out / "apu_state.ttl"}')
    print('NOTE: all demo sensor values are synthetic examples, not real MetroPT measurements.')


if __name__ == '__main__':
    main()
