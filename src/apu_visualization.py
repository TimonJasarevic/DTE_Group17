"""Student 2: embeddable physical APU schematic as a standalone HTML/SVG string.

Student 1 owns hosting/Streamlit. Their dashboard can embed `render_apu_html(state)`.
No JS/CDN/server dependencies, and all values are escaped before HTML rendering.
The schematic is conceptual, not an engineering wiring or piping diagram.
"""
from __future__ import annotations
from html import escape

try:
    from .state_model import APUState
except ImportError:
    from state_model import APUState


def render_apu_html(state: APUState, ml: dict | None = None, *, show_ml_details: bool = True) -> str:
    def text(value: object) -> str:
        return escape(str(value))

    mode = state.mode.value.replace('_', ' ').upper()
    health = state.health.value.replace('_', ' ').upper()
    warning_set = set(state.warnings)
    compressor_color = '#e9a23b' if 'low_oil_level_signal' in warning_set else ('#1ba784' if mode in ('LOADED','UNLOADED') else '#8b9bb3')
    reservoir_color = '#e9a23b' if 'low_pressure_signal' in warning_set else '#569dd6'
    def number(sensor: str, suffix: str) -> str:
        value = state.measurements.get(sensor)
        return '—' if value is None else f'{value:.2f} {suffix}'
    tower = 'Unknown' if state.active_dryer_tower is None else str(state.active_dryer_tower)
    diagnostic_text = ', '.join(state.diagnostics) if state.diagnostics else 'None'
    warning_text = ', '.join(state.warnings) if state.warnings else 'No active monitored warnings'
    time = state.timestamp.isoformat() if state.timestamp else 'No replay data yet'
    ml_html = '<h3>ML predictions</h3><p>Awaiting model results</p>'
    if ml is not None:
        consensus = ml['consensus']
        summary = ('Warming up' if not consensus['ready'] else
                   'Anomaly detected' if consensus['final_anomaly'] else 'No consensus anomaly')
        matching = ('Matches current sensor snapshot' if ml['matches_snapshot'] else
                    'Prediction is for a different sensor snapshot')
        rows = []
        for name, row in ml['models'].items():
            label = 'Warming up' if not row['ready'] else 'Anomaly' if row['is_anomaly'] else 'Normal'
            rows.append(f'<div class="pill">{text(name)}: {text(label)}</div>')
        ml_html = (f"<h3>Latest ML prediction · {text(ml['timestamp'])}</h3><p>{text(matching)}</p>"
                   f"<p>{text(summary)} · agreement: {text(consensus['severity'])}</p>"
                   f'<div class="stats">{"".join(rows)}</div>')
    def panel_style(model, default='#77a7ca'):
        contributing = (ml is not None and ml['consensus']['ready'] and
                    ml['consensus']['severity'] in ('Medium', 'Critical') and
                    ml['models'].get(model, {}).get('rolling_is_anomaly'))
        if contributing:
            dashed = '' if ml.get('matches_snapshot') else ';stroke-dasharray:6 4'
            color, fill = ('#f85149', '#45232a') if ml['consensus']['severity'] == 'Critical' else ('#db6d28', '#443021')
            return f'stroke:{color};fill:{fill};stroke-width:3{dashed}'
        return f'stroke:{default}'

    system_sensors = [('TP24', 'bar'), ('H14', 'bar'), ('COMP', ''), ('DV_electric', ''),
                      ('MPG', ''), ('Pressure_switch', ''), ('Oil_Level', ''), ('Caudal_impulses', '')]
    system_readings = ''.join(
        f'<text class="reading" x="{125 + (i % 4) * 210}" y="{50 + (i // 4) * 23}">{text(sensor)}: {text(number(sensor, unit))}</text>'
        for i, (sensor, unit) in enumerate(system_sensors))
    if not show_ml_details:
        ml_html = ''
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><style>
      body{{margin:0;background:#0f172a;color:#ecf3fa;font:15px system-ui,Arial,sans-serif}}
      .wrap{{padding:22px;max-width:920px;margin:auto}}
      .sub{{color:#a7bbcf;font-size:13px}} .stats{{display:flex;flex-wrap:wrap;gap:12px;margin:12px 0}}
      .pill{{background:#1b2d42;border:1px solid #33506a;padding:9px 13px;border-radius:8px}}
      svg{{max-width:100%;height:auto}} .box{{fill:#183049;stroke:#77a7ca;stroke-width:2}}
      .label{{fill:#e9f4ff;font-size:18px;font-weight:650;text-anchor:middle}}
      .reading{{fill:#b8d0df;font-size:14px;text-anchor:middle}}
      .pipe{{stroke:#87c5e0;stroke-width:8;fill:none;stroke-linecap:round}}
    </style></head><body><main class="wrap">
    <h2>MetroPT · APU component view</h2><div class="sub">Historical replay time: {text(time)} — conceptual schematic, not to scale</div>
    <div class="stats"><div class="pill">Compressor: <b>{text(mode)}</b></div><div class="pill">Monitored warnings: <b>{text(health)}</b></div><div class="pill">Dryer tower: <b>{text(tower)}</b></div></div>
    <svg viewBox="0 0 890 410" role="img" aria-label="Independent System panel above compressor, air dryer, pneumatic panel, and reservoirs">
      <rect id="system-panel" x="20" y="5" width="855" height="100" rx="15" class="box" style="{panel_style('system')}"/>
      <text class="label" x="445" y="28">System</text>
      {system_readings}
      <g transform="translate(0 100)">
      <path class="pipe" d="M190 135 H270 M460 135 H510 M680 135 H710"/>
      <rect x="20" y="60" width="170" height="155" rx="15" class="box" style="{panel_style('compressor', compressor_color)}"/>
      <rect x="270" y="60" width="190" height="155" rx="15" class="box" style="{panel_style('air_dryer')}"/>
      <rect x="510" y="60" width="170" height="155" rx="15" class="box" style="{panel_style('pneumatic_panel')}"/>
      <rect x="710" y="60" width="165" height="155" rx="15" class="box" style="stroke:{reservoir_color}"/>
      <text class="label" x="105" y="106">Compressor</text>
      <text class="reading" x="105" y="144">Current: {text(number('Motor_Current','A'))}</text>
      <text class="reading" x="105" y="173">Oil: {text(number('Oil_Temperature','°C'))}</text>
      <text class="label" x="365" y="106">Air dryer</text>
      <text class="reading" x="365" y="144">Tower {text(tower)}</text>
      <text class="reading" x="365" y="173">DV: {text(number('DV_pressure','bar'))}</text>
      <text class="label" x="595" y="106">Pneumatic</text>
      <text class="reading" x="595" y="144">TP34: {text(number('TP34','bar'))}</text>
      <text class="reading" x="595" y="173">Flow: {text(number('Flowmeter','m³/h'))}</text>
      <text class="label" x="792" y="106">Reservoirs</text>
      <text class="reading" x="792" y="144">{text(number('Reservoirs','bar'))}</text>
      <text class="reading" x="792" y="173">LPS: {text(number('LPS',''))}</text>
      <text x="20" y="274" fill="#ffd08a" font-size="15">Warnings: {text(warning_text)}</text>
      </g>
    </svg><p class="sub">Diagnostics: {text(diagnostic_text)} (observed duration: {state.uncertain_loaded_duration_s:.0f} seconds). Provisional observations, not fault diagnoses.</p><p class="sub">Blue lines indicate conceptual compressed-air flow. Grey indicates off or unknown; green indicates an operating compressor; amber means an active monitored warning.</p>
    {ml_html}
    </main></body></html>'''
