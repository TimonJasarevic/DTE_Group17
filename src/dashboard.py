"""Live dashboard for the MetroPT APU digital shadow (built with Streamlit).

What it shows (one screen, organised as a story):
  - top bar:   data time, replay status, and a tag when we're inside a reported failure
  - left:      TWIN VERDICT  - what is the state now? (ML verdict, warnings, mode + component view)
  - middle:    ANOMALY DETECTION - when did we notice? (ML scores over time)
  - right:     EVENT LOG - what happened, in order
  - below:     SENSORS - the raw evidence, and TRUST - fidelity and drift
Colours: red/orange/green always mean status; chart lines use calm colours only.

How it works: a background MQTT client collects incoming messages into a
LiveData object. The page itself just redraws from that object once per second.
The dashboard only READS from MQTT; it never changes anything in the twin.

Layout: everything fits on one 1920x1080 screen, so you can see the whole twin at a glance
(on a smaller screen/projector, zoom the browser out: Cmd/Ctrl and minus).

Run it:   uv run streamlit run src/dashboard.py     -> opens http://localhost:8501
Docker:   docker compose up dashboard
Colours:  .streamlit/config.toml
"""
import json
import os
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import plotly.graph_objects as go
import streamlit as st

import contract as c

# Role 2's component drawing. If their files aren't there, the dashboard still works.
try:
    from apu_visualization import render_apu_html
    from state_model import APUState, CompressorMode, HealthStatus
    HAVE_COMPONENT_VIEW = True
except ImportError:
    HAVE_COMPONENT_VIEW = False

CHART_HISTORY = 1800  # how many data seconds the charts show (1800 = last 30 minutes)
EVENT_LOG_SIZE = 100  # how many events we remember

# The ML flags a model when its anomaly score goes above 0.2
# (same as DECISION_THRESHOLD = -0.2 in ml/config.py, because anomaly_score = -decision_score).
ML_ALERT_LINE = 0.2

# Status colours (green = ok, yellow/orange = warning, red = alert); same meaning as Role 3's SEVERITY_COLORS.
GREEN, YELLOW, ORANGE, RED, GREY, BLUE = "#3fb950", "#d29922", "#db6d28", "#f85149", "#8b949e", "#58a6ff"
MUTED = "#7d8da3"  # secondary text
SEVERITY_COLOURS = {"Normal": GREEN, "Weak": YELLOW, "Medium": ORANGE, "Critical": RED}
# Chart lines use calm colours only, so red/orange/green always mean "status" on this page.
LINE_COLOURS = ["#6aa9ff", "#4fd1c5", "#b794f4", "#a0aec0", "#90cdf4"]
# ML models: the system model (looks at everything) strongest, air dryer (never flags) muted.
MODEL_COLOURS = {"system": "#b794f4", "compressor": "#6aa9ff", "pneumatic_panel": "#4fd1c5", "air_dryer": "#64748b"}
TOP_PANEL_HEIGHT = 480  # the three top panels get the same height, so they line up


class LiveData:
    """Collects the latest MQTT messages. Filled by the MQTT thread, read by the page."""

    def __init__(self):
        # The MQTT thread writes while the page reads, so we use a lock to take turns.
        self.lock = threading.Lock()
        self.connected = False
        self.clear()

        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                  client_id=f"metropt-dashboard-{os.getpid()}")
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message
        self.client.connect_async(c.MQTT_HOST, c.MQTT_PORT)  # keeps retrying if the broker isn't up yet
        self.client.loop_start()

    def clear(self):
        """Forget everything (used when a new replay starts)."""
        self.rows = []          # (timestamp, values) of recent snapshots, for the sensor charts
        self.ml_rows = []       # (timestamp, ML result) of recent ML results, for the ML chart
        self.events = []        # (timestamp, text, colour) newest first, for the event log
        self.clock = None       # latest replay clock message
        self.twin = None        # latest twin state (Role 2)
        self.ml = None          # latest ML result (Role 3, one per snapshot)
        self.drift = None       # latest data-drift result
        self.last_gap = None    # latest compressed gap
        # temporal fidelity counters (same idea as fidelity_check.py, but live)
        self.received = 0
        self.missing = 0
        self.duplicates = 0
        self.last_seq = None
        self.scheduling_errors_ms = []
        self.lags_ms = []

    def on_connect(self, client, userdata, flags, reason_code, properties):
        self.connected = True
        client.subscribe([(c.SNAPSHOT_TOPIC, 0), (c.CLOCK_TOPIC, 1), (c.GAP_TOPIC, 1),
                          (c.TWIN_STATE_TOPIC, 0), (c.ML_ANOMALY_TOPIC, 0), (c.DATA_DRIFT_TOPIC, 0)])

    def on_message(self, client, userdata, message):
        # If anything goes wrong with ONE message, skip it and keep going. Otherwise the
        # error would stop the MQTT thread, and the whole dashboard would freeze.
        try:
            self.handle_message(message)
        except Exception as error:
            print(f"Dashboard skipped a message on {message.topic}: {error!r}", flush=True)

    def handle_message(self, message):
        arrived = time.time()
        payload = json.loads(message.payload)
        with self.lock:
            if message.topic == c.SNAPSHOT_TOPIC:
                self.add_snapshot(payload, arrived)
            elif message.topic == c.CLOCK_TOPIC:
                self.update_clock(payload, message.retain)
            elif message.topic == c.GAP_TOPIC:
                self.last_gap = payload
                self.log(payload["to"], f"Long stop {payload['from'][11:16]}–{payload['to'][11:16]} "
                                        f"shortened to {payload['compressed_to_s']:g} s", GREY)
            elif message.topic == c.TWIN_STATE_TOPIC:
                self.update_twin(payload)
            elif message.topic == c.ML_ANOMALY_TOPIC:
                self.update_ml(payload)
            elif message.topic == c.DATA_DRIFT_TOPIC:
                self.update_drift(payload)

    # ---- one method per kind of message ----

    def add_snapshot(self, payload, arrived):
        seq = payload["seq"]
        if self.last_seq is not None:
            if seq <= self.last_seq:
                self.duplicates += 1  # already seen (or older): don't count it twice
                return
            self.missing += seq - self.last_seq - 1  # a jump in seq = rows that never arrived
        self.last_seq = seq
        self.received += 1
        if "due" in payload:  # only timed rows (not warmup) count for timing
            self.scheduling_errors_ms.append((payload["pub"] - payload["due"]) * 1000)
            self.lags_ms.append((arrived - payload["pub"]) * 1000)
        self.rows.append((payload["ts"], payload["values"]))
        if len(self.rows) > CHART_HISTORY:
            self.rows.pop(0)

    def update_clock(self, payload, retained):
        old_status = self.clock["status"] if self.clock else None
        # A fresh (not retained) warmup/running message after a finished run = a new replay.
        was_done = old_status in (None, c.STATUS_FINISHED, c.STATUS_STOPPED)
        is_starting = payload["status"] in (c.STATUS_WARMUP, c.STATUS_RUNNING)
        if was_done and is_starting and not retained:
            self.clear()
        self.clock = payload
        if payload["status"] != old_status and payload["status"] in (c.STATUS_RUNNING, c.STATUS_FINISHED, c.STATUS_STOPPED):
            if not (payload["status"] == c.STATUS_RUNNING and old_status == c.STATUS_GAP):
                self.log(payload["replay_ts"], f"Replay {payload['status']}", BLUE)

    def update_twin(self, new):
        old = self.twin or {}
        ts = new["ts"]
        if old and new["mode"] != old["mode"]:
            # If the mode flips back and forth within a few seconds, keep ONE line instead of many.
            start_mode = old["mode"]
            last = self.events[0] if self.events else None
            if last and last[1].startswith("Compressor mode") and seconds_between(last[0], ts) < 10:
                self.events.pop(0)       # replace the previous mode line...
                start_mode = last[3]     # ...but remember where that flip started
            if new["mode"] != start_mode:  # if it flipped right back, there's nothing to report
                self.log(ts, f"Compressor mode: {nice(start_mode)} → {nice(new['mode'])}", BLUE, start_mode)
        # warnings and dwell alerts: log when one switches on or off
        for kind, now_on, was_on in (("Warning", new["warnings"], old.get("warnings", [])),
                                     ("Twin alert", new["drift"]["alerts"], old.get("drift", {}).get("alerts", []))):
            for name in set(now_on) - set(was_on):
                self.log(ts, f"{kind} ON: {nice(name)}", ORANGE)
            for name in set(was_on) - set(now_on):
                self.log(ts, f"{kind} off: {nice(name)}", GREEN)
        self.twin = new

    def update_ml(self, new):
        timestamp = pd.to_datetime(new["timestamp"], utc=True)
        seq = new["seq"]
        if type(seq) is not int or seq < 0 or pd.isna(timestamp):
            raise ValueError("ML result needs a valid timestamp and nonnegative integer seq")
        if not self.rows:
            return
        snapshot_time = pd.to_datetime(self.rows[-1][0], utc=True)
        if seq > self.last_seq or timestamp > snapshot_time:
            return  # No buffering of predictions ahead of the sensor stream.
        if (seq == self.last_seq) != (timestamp == snapshot_time):
            raise ValueError("ML sequence/time mismatch")
        old = self.ml or {}
        if old:
            if seq <= old["seq"]:
                return
            if timestamp <= pd.to_datetime(old["timestamp"], utc=True):
                raise ValueError("ML sequence/time mismatch")
        new_consensus = new.get("consensus") or {}
        old_consensus = old.get("consensus") or {}
        if new_consensus.get("ready") and any(new_consensus.get(key) != old_consensus.get(key)
                                              for key in ("severity", "final_anomaly")):
            severity = new_consensus["severity"]
            verdict = "Anomaly detected" if new_consensus["final_anomaly"] else "No consensus anomaly"
            self.log(new["timestamp"], f"ML: {verdict} · agreement: {severity}",
                     SEVERITY_COLOURS.get(severity, GREY) if new_consensus["final_anomaly"] else GREEN)
        self.ml = new
        self.ml_rows.append((new["timestamp"], new))
        if len(self.ml_rows) > CHART_HISTORY:
            self.ml_rows.pop(0)

    def update_drift(self, new):
        if new.get("reset_after_gap") or new.get("status") == "warming_up":
            self.drift = new
            return
        if new.get("status") != "evaluated":
            return
        sustained = new.get("sustained") or {}
        previous = (self.drift or {}).get("sustained") or {}
        if sustained.get("status") == "evaluated":
            detected = bool(sustained.get("drift_detected"))
            if detected != bool(previous.get("drift_detected")):
                self.log(new["ts"], "Sustained drift DETECTED (DV_pressure)" if detected
                         else "Sustained drift cleared (DV_pressure)", ORANGE if detected else GREEN)
        self.drift = new

    def log(self, ts, text, colour, extra=None):
        # Keep the list sorted by DATA time, newest first. (ML results arrive a bit later
        # than the twin's, so "newest received" isn't always "newest in the data".)
        self.events.append((ts, text, colour, extra))
        self.events.sort(key=lambda event: event[0], reverse=True)
        del self.events[EVENT_LOG_SIZE:]

    def copy(self):
        """A snapshot of everything, so the page draws one consistent picture."""
        with self.lock:
            ml = dict(self.ml) if self.ml is not None else None
            if ml is not None:
                ml["matches_snapshot"] = bool(self.rows and ml["seq"] == self.last_seq and
                    pd.to_datetime(ml["timestamp"], utc=True) == pd.to_datetime(self.rows[-1][0], utc=True))
            return {
                "connected": self.connected, "clock": self.clock, "twin": self.twin,
                "ml": ml, "drift": self.drift, "last_gap": self.last_gap,
                "rows": list(self.rows), "ml_rows": list(self.ml_rows), "events": list(self.events),
                "received": self.received, "missing": self.missing, "duplicates": self.duplicates,
                "scheduling_errors_ms": list(self.scheduling_errors_ms[-5000:]),
                "lags_ms": list(self.lags_ms[-5000:]),
            }


# Streamlit re-runs this whole script on every refresh. cache_resource makes sure the
# LiveData (and its MQTT connection) is created only ONCE and then reused.
@st.cache_resource
def get_live_data():
    return LiveData()


# ---------------------------------------------------------------- small helpers
def nice(text):
    """'no_active_warnings' -> 'No active warnings'"""
    if text in (None, ""):
        return "—"
    return str(text).replace("_", " ").capitalize()


def tint(colour, alpha):
    """'#f85149', 0.15  ->  'rgba(248,81,73,0.15)' (a see-through version of a colour)"""
    r, g, b = int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16)
    return f"rgba({r},{g},{b},{alpha})"


def badge(text, colour):
    """A small status label: coloured text on a lightly tinted background."""
    return (f'<span style="background:{tint(colour, 0.15)};color:{colour};border:1px solid {tint(colour, 0.35)};'
            f'padding:1px 9px;border-radius:6px;font-size:0.8rem;font-weight:600;white-space:nowrap">{text}</span>')


def status_value(text, colour, size="1.25rem"):
    """A big status value with a coloured dot in front, e.g.  ● Critical"""
    return (f'<span style="color:{colour};font-size:{size};font-weight:650;letter-spacing:-0.01em">'
            f'<span style="font-size:0.7em;vertical-align:0.15em">●</span> {text}</span>')


def seconds_between(ts1, ts2):
    return abs((pd.Timestamp(ts2) - pd.Timestamp(ts1)).total_seconds())


def timing_summary(values_ms):
    if not values_ms:
        return "—"
    p50, p95 = np.percentile(values_ms, [50, 95])
    return f"median {p50:.1f} · p95 {p95:.1f} · max {max(values_ms):.1f}"


def failure_at(ts):
    """Return the reported failure that covers this data time, if any."""
    if not ts:
        return None
    for failure in c.FAILURES:
        if pd.Timestamp(failure["start"]) <= pd.Timestamp(ts) <= pd.Timestamp(failure["end"]):
            return failure
    return None


def shade_failures(fig, first, last, label=False):
    """Light red background where a reported failure overlaps the time shown."""
    for failure in c.FAILURES:
        start, end = pd.Timestamp(failure["start"]), pd.Timestamp(failure["end"])
        if start <= last and end >= first:
            if label and start >= first:  # label at the start of the failure, only while it's visible
                fig.add_vrect(x0=max(start, first), x1=min(end, last), fillcolor=RED, opacity=0.07, line_width=0,
                              annotation_text="reported failure", annotation_position="top left",
                              annotation_font=dict(color=RED, size=10))
            else:
                fig.add_vrect(x0=max(start, first), x1=min(end, last), fillcolor=RED, opacity=0.07, line_width=0)


def section(label, question):
    """Small heading above a block, e.g.  TWIN VERDICT  what is the state now?"""
    st.markdown(f'<div class="sec">{label} <span>{question}</span></div>', unsafe_allow_html=True)


def style_chart(fig, height, legend=True):
    # Quiet charts: transparent background, faint grid, muted axes. Every chart gets the same
    # margins and the legend sits ON TOP, so all plot areas have the same size and line up.
    fig.update_layout(height=height, template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=10, color=MUTED),
                      margin=dict(l=4, r=4, t=24, b=4), showlegend=legend, hovermode="x unified",
                      legend=dict(orientation="h", x=0, y=1.0, yanchor="bottom", font=dict(size=10, color="#9aa7b8")),
                      transition=dict(duration=0), uirevision="keep")  # keeps your zoom when the chart refreshes
    fig.update_xaxes(tickformat="%H:%M", gridcolor="rgba(255,255,255,0.05)", zeroline=False, showline=False)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)", zeroline=False, showline=False)


def show_chart(fig, key):
    for trace in fig.data:
        trace.uid = f"{key}:{trace.name}"
    st.plotly_chart(fig, key=key, config={"displayModeBar": False})  # no toolbar, keeps it clean


# Page-wide styles. Also hides Streamlit's own menu/header ("Rerun" there only redraws the
# page, it does NOT restart the replay).
PAGE_STYLE = """
<style>
  [data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {display: none;}
  .block-container {padding: 1.4rem 2.2rem 0 2.2rem; max-width: 100%;}
  [data-testid="stVerticalBlock"] {gap: 0.55rem;}
  html, body {font-variant-numeric: tabular-nums;}   /* digits all the same width: numbers don't jump */
  [class*="st-key-panel"] {background: #0f192b;}   /* every panel: a slightly lighter surface */
  .sec {color: #9aa7b8; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.09em; margin-top: 0.3rem;}
  .sec span {color: #5d6b80; font-weight: 500; letter-spacing: 0; text-transform: none; margin-left: 0.4rem;}
  .kpi-label {color: #7d8da3; font-size: 0.72rem; font-weight: 500; margin-bottom: 4px;}
  .kpi-note {color: #7d8da3; font-size: 0.72rem; margin-top: 3px; min-height: 1.1em;}
  .chart-title {font-size: 0.82rem; font-weight: 600; color: #c9d4e2; margin-top: 2px;}
  .chart-title span {color: #5d6b80; font-weight: 500;}
  .tl {border-left: 1px solid #1e2a3d; margin: 4px 0 0 5px; padding-left: 16px;}
  .tl-item {position: relative; margin: 0 0 10px 0; font-size: 0.83rem; line-height: 1.35;}
  .tl-dot {position: absolute; left: -21px; top: 5px; width: 9px; height: 9px; border-radius: 50%;
           box-shadow: 0 0 0 3px #0b1220;}
  .tl-time {color: #5d6b80; font-size: 0.75rem; margin-right: 8px;}
</style>
"""

# Restyle Role 2's component drawing to match this page (only colours/fonts/sizes via CSS,
# their code is untouched): no scroll bar, no duplicate title/labels, quieter boxes and pipes.
# Status colours (green compressor, amber warnings) are set inside their drawing and stay.
COMPONENT_VIEW_STYLE = """
  body {overflow: hidden; background: transparent;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", sans-serif;}
  .wrap {padding: 0 4px; max-width: none;}
  .wrap > h2, .wrap > .sub, .wrap > p.sub, .wrap > .stats {display: none;}
  .box {fill: #111a2b; stroke: #2a3a52; stroke-width: 1.5;}
  .label {fill: #e6edf5; font-size: 17px; font-weight: 600;}
  .reading {fill: #8b9bb0; font-size: 14px;}
  .pipe {stroke: #23476a; stroke-width: 6;}
  svg text {font-family: inherit;}
"""


def kpi(label, value_html, note=""):
    """One item in the verdict panel: small label, big value, small note."""
    return (f'<div><div class="kpi-label">{label}</div><div>{value_html}</div>'
            f'<div class="kpi-note">{note}</div></div>')


# ---------------------------------------------------------------- page sections
def show_top_bar(data):
    clock = data["clock"]
    left, right = st.columns([5, 6])
    with left:
        st.markdown('<div class="sec" style="margin:0">METROPT <span>Porto metro · air production unit</span></div>'
                    '<div style="font-size:1.45rem;font-weight:650;letter-spacing:-0.02em">APU digital shadow</div>',
                    unsafe_allow_html=True)
    with right:
        if not data["connected"]:
            st.warning(f"Not connected to the broker at {c.MQTT_HOST}:{c.MQTT_PORT} (retrying…)")
            return
        if clock is None:
            st.info("Connected. Waiting for a replay: `docker compose up replay`")
            return
        status = clock["status"]
        status_colour = {c.STATUS_RUNNING: GREEN, c.STATUS_WARMUP: YELLOW, c.STATUS_GAP: YELLOW}.get(status, GREY)
        parts = []
        failure = failure_at(clock["replay_ts"])
        if failure:
            # Ground truth from the maintenance reports. The twin itself never sees this.
            parts.append(badge(f"⚑ Reported failure interval: {failure['label'].lower()}", RED))
        parts.append(badge(f"{nice(status)} · {clock['speed']:g}×", status_colour))
        parts.append(f'<span style="font-size:1.35rem;font-weight:600;letter-spacing:-0.01em">'
                     f'{clock["replay_ts"][11:19]}</span> <span style="color:{MUTED};font-size:0.8rem">'
                     f'{clock["replay_ts"][:10]}</span>')
        st.markdown('<div style="text-align:right;padding-top:0.5rem">' + " &nbsp; ".join(parts) + "</div>",
                    unsafe_allow_html=True)


def show_verdict(twin, ml):
    section("TWIN VERDICT", "what is the state now?")
    with st.container(border=True, height=TOP_PANEL_HEIGHT, key="panel_verdict"):
        consensus = ml.get("consensus", {}) if ml else {}
        if consensus.get("ready"):
            severity = consensus["severity"]
            anomaly = consensus["final_anomaly"]
            ml_value = status_value("Anomaly detected" if anomaly else "No consensus anomaly",
                                    SEVERITY_COLOURS.get(severity, GREY) if anomaly else GREEN, size="1.55rem")
            ml_note = f"Agreement: {severity} · {consensus['score']} of {len(ml['models'])} models"
        else:
            ml_value = status_value("Warming up" if ml else "—", GREY, size="1.55rem")
            ml_note = "needs 30 min of data" if ml else ""
        if ml:
            match = "Matches current sensor snapshot" if ml.get("matches_snapshot") else "Prediction is for a different sensor snapshot"
            match_label = "Snapshot: matches" if ml.get("matches_snapshot") else "Snapshot: different"
            ml_note += (f"<br>{ml['timestamp']}"
                        f'<span title="{match}" style="display:block;white-space:nowrap">{match_label}</span>')
        mode = twin["mode"] if twin else None
        health = twin["health"] if twin else None
        tower = twin["active_dryer_tower"] if twin else None
        health_colour = ORANGE if health == "warning" else GREEN if health == "no_active_warnings" else GREY
        items = [
            kpi("ML anomaly verdict", ml_value, ml_note),
            kpi("Monitored warnings", status_value("Warning" if health == "warning" else "None" if health else "—",
                                                    health_colour),
                ", ".join(nice(w) for w in twin["warnings"]) if twin and twin["warnings"] else "no active warnings"),
            kpi("Compressor mode", status_value(nice(mode), BLUE if mode not in (None, "unknown") else GREY),
                "from the state machine"),
            kpi("Dryer tower", status_value(str(tower) if tower is not None else "—", BLUE), "active tower"),
        ]
        st.markdown('<div style="display:grid;grid-template-columns:1.3fr 1fr 1fr 0.7fr;gap:10px;margin-bottom:4px">'
                    + "".join(items) + "</div>", unsafe_allow_html=True)
        show_component_view(twin, ml)


def show_component_view(twin, ml=None):
    if not HAVE_COMPONENT_VIEW:
        st.caption("Component view not available (src/apu_visualization.py is missing).")
        return
    if not twin:
        st.caption("Component view appears once the twin engine publishes its state.")
        return
    # render_apu_html expects an APUState object, so we rebuild one from the twin state message.
    state = APUState(
        timestamp=datetime.fromisoformat(twin["ts"]),
        mode=CompressorMode(twin["mode"]),
        health=HealthStatus(twin["health"]),
        warnings=tuple(twin["warnings"]),
        active_dryer_tower=twin["active_dryer_tower"],
        measurements=twin["measurements"],
        measurement_timestamps={},
        stale_sensors=tuple(twin["stale_sensors"]),
        diagnostics=tuple(twin["diagnostics"]),
        uncertain_loaded_duration_s=twin["diagnostic_duration_s"] or 0.0,
    )
    # Match highlighting against the physical readings displayed in this schematic.
    if ml is not None:
        ml = dict(ml, matches_snapshot=(ml.get("matches_snapshot", False) and ml["seq"] == twin["seq"] and
                  pd.to_datetime(ml["timestamp"], utc=True) == pd.to_datetime(twin["ts"], utc=True)))
    html = render_apu_html(state, ml, show_ml_details=False)
    html = html.replace("</style>", COMPONENT_VIEW_STYLE + "</style>", 1)
    st.iframe(html, height=330)


def show_ml(ml_rows, ml, rows):
    section("ANOMALY DETECTION", "when did we notice?")
    with st.container(border=True, height=TOP_PANEL_HEIGHT, key="panel_ml"):
        if not ml_rows:
            st.caption(f"Not available yet (waiting for {c.ML_ANOMALY_TOPIC}).")
            return
        times = pd.to_datetime([ts for ts, result in ml_rows])
        fig = go.Figure()
        for name in ml["models"]:
            scores = [result["models"][name]["anomaly_score"] for ts, result in ml_rows]
            colour = MODEL_COLOURS.get(name, GREY)
            # The system model (looks at all sensors) is the main line: thicker, with a soft fill.
            main = name == "system"
            fig.add_trace(go.Scatter(x=times, y=scores, name=name.replace("_", " "), mode="lines",
                                     line=dict(color=colour, width=2.4 if main else 1.3),
                                     fill="tozeroy" if main else None, fillcolor=tint(colour, 0.08) if main else None))
        # above this line a model flags an anomaly (the only red line on the chart)
        fig.add_hline(y=ML_ALERT_LINE, line_dash="dot", line_color=RED, line_width=1.2,
                      annotation_text="alert line", annotation_position="bottom right",
                      annotation_font=dict(color=RED, size=10))
        shade_failures(fig, times[0], times[-1], label=True)
        st.markdown('<div class="chart-title">Anomaly score per model <span>· above the red line = flagged</span></div>',
                    unsafe_allow_html=True)
        style_chart(fig, height=300)
        show_chart(fig, "ml_scores")

        # Is the ML keeping up? Compare its latest data time with the latest sensor data time.
        if rows:
            behind = (pd.to_datetime(rows[-1][0], utc=True) - pd.to_datetime(ml["timestamp"], utc=True)).total_seconds()
            if behind <= 5:
                st.markdown(f'<div class="kpi-note">{badge("live", GREEN)} &nbsp;ML is keeping up with the sensors</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="kpi-note">{badge("lagging", ORANGE)} &nbsp;ML is {behind:.0f} data-seconds '
                            f'behind the sensors: try a lower replay speed</div>', unsafe_allow_html=True)


def show_event_log(events):
    section("EVENT LOG", "what happened?")
    with st.container(border=True, height=TOP_PANEL_HEIGHT, key="panel_events"):  # scrolls inside if long
        if not events:
            st.caption("What the twin notices (mode changes, warnings, ML verdicts, drift) appears here.")
            return
        items = []
        for ts, text, colour, extra in events:
            # Routine things (mode changes, replay status) are quiet; alerts stand out in colour.
            routine = colour in (BLUE, GREY)
            text_style = "color:#8b9bb0" if routine else f"color:{colour};font-weight:600"
            dot = "#3a4a63" if routine else colour
            items.append(f'<div class="tl-item"><span class="tl-dot" style="background:{dot}"></span>'
                         f'<span class="tl-time">{ts[11:19]}</span><span style="{text_style}">{text}</span></div>')
        st.markdown('<div class="tl">' + "".join(items) + "</div>", unsafe_allow_html=True)


def sensor_chart(frame, columns, title, unit, step=False):
    st.markdown(f'<div class="chart-title">{title} <span>· {unit}</span></div>', unsafe_allow_html=True)
    fig = go.Figure()
    for colour, name in zip(LINE_COLOURS, columns):
        fig.add_trace(go.Scatter(x=frame.index, y=frame[name], name=name, mode="lines",
                                 line=dict(color=colour, width=1.3, shape="hv" if step else "linear")))
    shade_failures(fig, frame.index[0], frame.index[-1])
    style_chart(fig, height=190, legend=len(columns) > 1)
    show_chart(fig, title)


def show_sensor_charts(rows):
    section("SENSORS", "the raw evidence, last 30 min of data")
    if not rows:
        st.caption("No sensor data yet.")
        return
    times = pd.to_datetime([ts for ts, values in rows])
    frame = pd.DataFrame([values for ts, values in rows], index=times)
    with st.container(border=True, key="panel_sensors"):
        cols = st.columns(4, gap="large")
        with cols[0]:
            sensor_chart(frame, ["TP2", "TP3", "H1", "Reservoirs", "DV_pressure"], "Pressures", "bar")
        with cols[1]:
            sensor_chart(frame, ["Motor_current"], "Motor current", "A")
        with cols[2]:
            sensor_chart(frame, ["Oil_temperature"], "Oil temperature", "°C")
        with cols[3]:
            sensor_chart(frame, ["COMP", "DV_eletric", "LPS", "Oil_level"], "Key digital signals", "0/1", step=True)


def trust_card(title, badge_html, detail):
    with st.container(border=True, key="panel_trust_" + title.split()[0].lower()):
        st.markdown(f'<div style="display:flex;justify-content:space-between;align-items:center">'
                    f'<span style="font-weight:600;font-size:0.9rem">{title}</span><span>{badge_html}</span></div>'
                    f'<div class="kpi-note" style="margin-top:6px">{detail}</div>', unsafe_allow_html=True)


def show_fidelity_and_drift(data):
    section("TRUST", "can we believe what we see?")
    twin, drift = data["twin"], data["drift"]
    col1, col2, col3 = st.columns(3)

    with col1:
        ok = data["missing"] == 0 and data["duplicates"] == 0
        trust_card("Sensor & temporal fidelity", badge("no data lost" if ok else "data lost", GREEN if ok else RED),
                   f"{data['received']:,} rows · {data['missing']} missing · {data['duplicates']} duplicates · "
                   f"send-time error {timing_summary(data['scheduling_errors_ms'])} ms")

    with col2:
        if twin:
            issues = twin["fidelity_issues"]
            trust_card("Representation fidelity",
                       badge("consistent" if not issues else "inconsistency", GREEN if not issues else ORANGE),
                       f"{twin['fidelity_checked_snapshots']:,} snapshots checked against the operating rules · "
                       f"now: {', '.join(nice(i) for i in issues) or 'no rule broken'}")
        else:
            trust_card("Representation fidelity", badge("—", GREY), "Waiting for the twin engine.")

    with col3:
        alerts = twin["drift"]["alerts"] if twin else []
        state_badge = badge(", ".join(nice(a) for a in alerts) or "normal", ORANGE if alerts else GREEN) if twin else badge("—", GREY)
        sustained = (drift or {}).get("sustained") or {}
        if sustained.get("status") == "evaluated":
            detected = sustained["drift_detected"]
            data_badge = badge("Drift detected" if detected else "No drift detected", ORANGE if detected else GREEN)
            minutes = sustained["window_seconds"] // 60
            detail = (f"Sustained shift · {minutes}-min check · {drift['ts'][11:19]}<br>"
                      f"Mean shift: {sustained['rolling_adjusted_mean_bar']:+.3f} bar · "
                      f"threshold: ±{sustained['threshold_abs_adjusted_mean_bar']:.4f} bar")
        else:
            data_badge = badge("Warming up" if sustained else "Waiting", GREY)
            detail = "Sustained shift · waiting for a full 60-min window" if sustained else "Waiting for sustained-drift results"
        detail += f"<br>State transitions: {state_badge}"
        trust_card("DV_pressure", data_badge, detail)


# ---------------------------------------------------------------- the page
st.set_page_config(page_title="MetroPT digital shadow", layout="wide")
st.markdown(PAGE_STYLE, unsafe_allow_html=True)
live_data = get_live_data()


# run_every=1 -> Streamlit redraws this part of the page every second.
@st.fragment(run_every=1.0)
def live_page():
    data = live_data.copy()
    show_top_bar(data)
    left, middle, right = st.columns([4, 4, 2.2], gap="medium")
    with left:
        show_verdict(data["twin"], data["ml"])
    with middle:
        show_ml(data["ml_rows"], data["ml"], data["rows"])
    with right:
        show_event_log(data["events"])
    show_sensor_charts(data["rows"])
    show_fidelity_and_drift(data)


live_page()
