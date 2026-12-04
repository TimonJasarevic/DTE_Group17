"""Live dashboard for the MetroPT APU digital shadow (built with Streamlit).

What it shows, top to bottom:
  - status cards: where the replay is, compressor mode, warnings, ML verdict
  - the APU component view (drawn by Role 2's render_apu_html) + an event log
  - ML anomaly scores over time, with the reported failure period shaded red
  - live sensor charts
  - fidelity and drift indicators

How it works: a background MQTT client collects incoming messages into a
LiveData object. The page itself just redraws from that object once per second.
The dashboard only READS from MQTT; it never changes anything in the twin.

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

# Colours for status badges. The ML ones are the same as Role 3's SEVERITY_COLORS.
GREEN, YELLOW, ORANGE, RED, GREY, BLUE = "#6b8e73", "#d6a52a", "#e47a28", "#c43b3b", "#5b6b80", "#569dd6"
SEVERITY_COLOURS = {"Normal": GREEN, "Weak": YELLOW, "Medium": ORANGE, "Critical": RED}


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
        old = self.ml or {}
        new_consensus = new.get("consensus") or {}
        old_consensus = old.get("consensus") or {}
        if new_consensus.get("ready") and new_consensus.get("severity") != old_consensus.get("severity"):
            severity = new_consensus["severity"]
            self.log(new["timestamp"], f"ML verdict: {severity}", SEVERITY_COLOURS.get(severity, GREY))
        self.ml = new
        self.ml_rows.append((new["timestamp"], new))
        if len(self.ml_rows) > CHART_HISTORY:
            self.ml_rows.pop(0)

    def update_drift(self, new):
        if new.get("status") != "evaluated":
            return
        was_drift = bool(self.drift and self.drift.get("drift_detected"))
        if new["drift_detected"] != was_drift:
            self.log(new["ts"], "Data drift DETECTED (DV_pressure)" if new["drift_detected"]
                     else "Data drift cleared", RED if new["drift_detected"] else GREEN)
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
            return {
                "connected": self.connected, "clock": self.clock, "twin": self.twin,
                "ml": self.ml, "drift": self.drift, "last_gap": self.last_gap,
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


def badge(text, colour):
    """A small coloured label, e.g. a green 'Normal' or a red 'Critical'."""
    return (f'<span style="background:{colour};color:white;padding:2px 10px;border-radius:10px;'
            f'font-size:0.85em;font-weight:600">{text}</span>')


def card(title, value_html, note=""):
    """One status card for the top row."""
    return (f'<div style="background:#1b2d42;border:1px solid #33506a;border-radius:10px;padding:10px 14px;'
            f'min-height:88px"><div style="color:#a7bbcf;font-size:0.8em">{title}</div>'
            f'<div style="font-size:1.25em;margin:4px 0">{value_html}</div>'
            f'<div style="color:#a7bbcf;font-size:0.75em">{note}</div></div>')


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


def shade_failures(fig, first, last):
    """Red background where a reported failure overlaps the time shown."""
    for failure in c.FAILURES:
        start, end = pd.Timestamp(failure["start"]), pd.Timestamp(failure["end"])
        if start <= last and end >= first:
            fig.add_vrect(x0=max(start, first), x1=min(end, last), fillcolor=RED, opacity=0.15, line_width=0)


def style_chart(fig, title, unit, height=260):
    fig.update_layout(title=title, yaxis_title=unit, height=height, template="plotly_dark",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#13233a",
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      uirevision=title)  # keeps your zoom when the chart refreshes


# ---------------------------------------------------------------- page sections
def show_header(data):
    clock, twin, ml = data["clock"], data["twin"], data["ml"]
    st.markdown("## MetroPT · APU digital shadow")
    if clock:
        st.caption(f"Replaying {clock['start'].replace('T', ' ')} → {clock['end'].replace('T', ' ')} "
                   f"at {clock['speed']:g}× speed · broker {c.MQTT_HOST}:{c.MQTT_PORT}")
    if not data["connected"]:
        st.warning(f"Not connected to the broker at {c.MQTT_HOST}:{c.MQTT_PORT} (retrying…)")
    elif clock is None:
        st.info("Connected. Waiting for a replay: `docker compose up replay`")

    data_time = clock["replay_ts"] if clock else None
    status = clock["status"] if clock else None
    status_colour = {c.STATUS_RUNNING: GREEN, c.STATUS_WARMUP: YELLOW, c.STATUS_GAP: YELLOW}.get(status, GREY)
    mode = twin["mode"] if twin else None
    health = twin["health"] if twin else None
    consensus = ml.get("consensus", {}) if ml else {}

    cols = st.columns(5)
    cols[0].markdown(card("Data time", data_time.replace("T", " ") if data_time else "—",
                          "time inside the dataset"), unsafe_allow_html=True)
    cols[1].markdown(card("Replay", badge(nice(status), status_colour),
                          f"{clock['speed']:g}× real time" if clock else ""), unsafe_allow_html=True)
    cols[2].markdown(card("Compressor mode", badge(nice(mode), BLUE if mode not in (None, "unknown") else GREY),
                          "from the twin's state machine"), unsafe_allow_html=True)
    cols[3].markdown(card("Monitored warnings", badge(nice(health), ORANGE if health == "warning" else
                                                      GREEN if health == "no_active_warnings" else GREY),
                          ", ".join(nice(w) for w in twin["warnings"]) if twin else ""), unsafe_allow_html=True)
    if consensus.get("ready"):
        severity = consensus["severity"]
        cols[4].markdown(card("ML verdict", badge(severity, SEVERITY_COLOURS.get(severity, GREY)),
                              f"{consensus['score']} of the models agree"), unsafe_allow_html=True)
    else:
        cols[4].markdown(card("ML verdict", badge("Warming up" if ml else "—", GREY),
                              "needs 30 min of data first" if ml else "waiting for ML"), unsafe_allow_html=True)

    failure = failure_at(data_time)
    if failure:
        # Ground truth from the maintenance reports. The twin itself never sees this.
        st.error(f"Reported failure period: **{failure['label']}** ({failure['start'][11:16]} → "
                 f"{failure['end'].replace('T', ' ')[:16]}). From the maintenance reports, "
                 "shown for evaluation only: the twin does not see this.")


def show_component_view(twin):
    if not HAVE_COMPONENT_VIEW:
        st.info("Component view: needs Role 2's apu_visualization.py")
        return
    if not twin:
        st.info("Component view appears once the twin engine publishes its state.")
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
    st.iframe(render_apu_html(state), height=470)


def show_event_log(events, twin):
    st.markdown("#### Event log")
    if not events:
        st.caption("Things the twin notices (mode changes, warnings, ML verdicts, drift) appear here.")
    else:
        lines = [f'<div style="margin:3px 0"><span style="color:#a7bbcf;font-family:monospace">{ts[11:19]}</span> '
                 f'<span style="color:{colour}">●</span> {text}</div>' for ts, text, colour, extra in events[:14]]
        st.markdown("".join(lines), unsafe_allow_html=True)
    if twin and twin["diagnostics"]:
        st.caption("Current diagnostics: " + ", ".join(nice(d) for d in twin["diagnostics"]))


def show_ml(ml_rows, ml, rows):
    st.markdown("#### Anomaly detection (ML)")
    if not ml_rows:
        st.caption(f"Not available yet (waiting for {c.ML_ANOMALY_TOPIC}).")
        return
    times = pd.to_datetime([ts for ts, result in ml_rows])
    fig = go.Figure()
    for name in ml["models"]:
        scores = [result["models"][name]["anomaly_score"] for ts, result in ml_rows]
        fig.add_trace(go.Scatter(x=times, y=scores, name=name.replace("_", " "), mode="lines"))
    fig.add_hline(y=ML_ALERT_LINE, line_dash="dash", line_color=RED,
                  annotation_text="alert line", annotation_font_color=RED)
    shade_failures(fig, times[0], times[-1])
    style_chart(fig, "Anomaly score per model (above the dashed line = flagged)", "score", height=300)
    st.plotly_chart(fig, key="ml_scores")

    # Is the ML keeping up? Compare its latest data time with the latest sensor data time.
    if rows:
        behind = (pd.Timestamp(rows[-1][0]) - pd.Timestamp(ml["timestamp"])).total_seconds()
        st.caption(f"ML is {behind:.0f} data-seconds behind the sensors"
                   + (" (keeping up)" if behind <= 5 else " (falling behind: try a lower replay speed)"))


def sensor_chart(frame, columns, title, unit, step=False):
    fig = go.Figure()
    for name in columns:
        fig.add_trace(go.Scatter(x=frame.index, y=frame[name], name=name, mode="lines",
                                 line_shape="hv" if step else "linear"))  # "hv" = steps, for 0/1 signals
    shade_failures(fig, frame.index[0], frame.index[-1])
    style_chart(fig, title, unit)
    st.plotly_chart(fig, key=title)


def show_sensor_charts(rows):
    st.markdown("#### Live sensors")
    if not rows:
        st.caption("No sensor data yet.")
        return
    times = pd.to_datetime([ts for ts, values in rows])
    frame = pd.DataFrame([values for ts, values in rows], index=times)
    left, right = st.columns(2)
    with left:
        sensor_chart(frame, ["TP2", "TP3", "H1", "Reservoirs", "DV_pressure"], "Pressures", "bar")
        sensor_chart(frame, ["Oil_temperature"], "Oil temperature", "°C")
    with right:
        sensor_chart(frame, ["Motor_current"], "Motor current", "A")
        sensor_chart(frame, ["COMP", "DV_eletric", "LPS", "Oil_level"], "Key digital signals", "0/1", step=True)
    st.caption(f"Last {len(frame):,} data seconds. Red area = reported failure period.")


def show_fidelity_and_drift(data):
    st.markdown("#### Fidelity and drift")
    col1, col2, col3 = st.columns(3)
    twin, drift = data["twin"], data["drift"]

    with col1:
        st.markdown("**Sensor & temporal fidelity**")
        ok = data["missing"] == 0 and data["duplicates"] == 0
        st.markdown(badge("no data lost" if ok else "data lost", GREEN if ok else RED), unsafe_allow_html=True)
        st.markdown(f"Rows received: **{data['received']:,}** · missing: **{data['missing']}** · "
                    f"duplicates: **{data['duplicates']}**  \n"
                    f"Scheduling error (ms): {timing_summary(data['scheduling_errors_ms'])}  \n"
                    f"Delivery lag (ms): {timing_summary(data['lags_ms'])}")
        gap = data["last_gap"]
        if gap:
            st.caption(f"Last compressed gap: {gap['from']} → {gap['to']} "
                       f"({gap['duration_s'] / 3600:.1f} h replayed as {gap['compressed_to_s']:g} s)")

    with col2:
        st.markdown("**Representation fidelity**")
        if twin:
            issues = twin["fidelity_issues"]
            st.markdown(badge("consistent" if not issues else "inconsistency", GREEN if not issues else ORANGE),
                        unsafe_allow_html=True)
            st.markdown(f"Snapshots checked: **{twin['fidelity_checked_snapshots']:,}**  \n"
                        f"Current rule inconsistencies: **{', '.join(nice(i) for i in issues) or 'none'}**")
        else:
            st.caption("Waiting for the twin engine.")

    with col3:
        st.markdown("**Drift**")
        if twin:
            alerts = twin["drift"]["alerts"]
            st.markdown(f"State transitions: {badge(', '.join(nice(a) for a in alerts) or 'normal', ORANGE if alerts else GREEN)}",
                        unsafe_allow_html=True)
        if drift and drift.get("status") == "evaluated":
            detected = drift["drift_detected"]
            st.markdown(f"Data drift (DV_pressure): {badge('DRIFT' if detected else 'no drift', RED if detected else GREEN)}",
                        unsafe_allow_html=True)
            st.caption(f"10-min mean shift {drift['rolling_adjusted_mean_bar']:+.3f} bar "
                       f"(limit ±{drift['threshold_abs_adjusted_mean_bar']:.3f})")
        else:
            st.markdown("Data drift (DV_pressure): waiting for first check")


# ---------------------------------------------------------------- the page
st.set_page_config(page_title="MetroPT digital shadow", layout="wide")
live_data = get_live_data()


# run_every=1 -> Streamlit redraws this part of the page every second.
@st.fragment(run_every=1.0)
def live_page():
    data = live_data.copy()
    show_header(data)
    left, right = st.columns([3, 2])
    with left:
        show_component_view(data["twin"])
    with right:
        show_event_log(data["events"], data["twin"])
    show_ml(data["ml_rows"], data["ml"], data["rows"])
    show_sensor_charts(data["rows"])
    show_fidelity_and_drift(data)


live_page()
