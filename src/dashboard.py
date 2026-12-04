"""Live dashboard for the MetroPT APU digital shadow (built with Streamlit).

What it shows, top to bottom:
  - where the replay is (data time, speed) + the twin's current state + ML verdict
  - the APU component view (drawn by Role 2's render_apu_html)
  - live sensor charts, with the reported failure period shaded red
  - fidelity and drift indicators

How it works: a background MQTT client collects incoming messages into a
LiveData object. The page itself just redraws from that object once per second.
The dashboard only READS from MQTT; it never changes anything in the twin.

Run it:   uv run streamlit run src/dashboard.py     -> opens http://localhost:8501
Docker:   docker compose up dashboard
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
        self.rows = []          # (timestamp, values) of recent snapshots, for the charts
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
                # A fresh (not retained) warmup/running message after a finished run = new replay.
                was_done = self.clock is None or self.clock["status"] in (c.STATUS_FINISHED, c.STATUS_STOPPED)
                is_starting = payload["status"] in (c.STATUS_WARMUP, c.STATUS_RUNNING)
                if was_done and is_starting and not message.retain:
                    self.clear()
                self.clock = payload
            elif message.topic == c.GAP_TOPIC:
                self.last_gap = payload
            elif message.topic == c.TWIN_STATE_TOPIC:
                self.twin = payload
            elif message.topic == c.ML_ANOMALY_TOPIC:
                self.ml = payload
            elif message.topic == c.DATA_DRIFT_TOPIC:
                self.drift = payload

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

    def copy(self):
        """A snapshot of everything, so the page draws one consistent picture."""
        with self.lock:
            return {
                "connected": self.connected, "clock": self.clock, "twin": self.twin,
                "ml": self.ml, "drift": self.drift, "last_gap": self.last_gap,
                "rows": list(self.rows), "received": self.received,
                "missing": self.missing, "duplicates": self.duplicates,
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


# ---------------------------------------------------------------- page sections
def show_header(data):
    clock, twin, ml = data["clock"], data["twin"], data["ml"]
    st.title("MetroPT APU digital shadow")
    if not data["connected"]:
        st.warning(f"Not connected to the broker at {c.MQTT_HOST}:{c.MQTT_PORT} (retrying…)")
    elif clock is None:
        st.info("Connected. Waiting for a replay: `docker compose up replay`")

    data_time = clock["replay_ts"] if clock else None
    cols = st.columns(5)
    cols[0].metric("Data time", data_time.replace("T", " ") if data_time else "—")
    if clock:
        cols[1].metric("Replay", nice(clock["status"]), f"{clock['speed']:g}× speed", delta_color="off")
    else:
        cols[1].metric("Replay", "—")
    cols[2].metric("Compressor mode", nice(twin["mode"]) if twin else "—")
    cols[3].metric("Monitored warnings", nice(twin["health"]) if twin else "—")
    consensus = ml.get("consensus", {}) if ml else {}
    if consensus.get("ready"):
        cols[4].metric("ML anomaly", nice(consensus["severity"]), f"score {consensus['score']}", delta_color="off")
    else:
        cols[4].metric("ML anomaly", "—", "not available yet", delta_color="off")

    failure = failure_at(data_time)
    if failure:
        # Ground truth from the maintenance reports. The twin itself never sees this.
        st.error(f"Reported failure period: **{failure['label']}** ({failure['start']} → {failure['end']}). "
                 "From the maintenance reports, shown for evaluation only.")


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


def show_twin_and_ml(twin, ml):
    st.subheader("Twin state")
    if twin:
        st.markdown(f"**Warnings:** {', '.join(nice(w) for w in twin['warnings']) or 'none'}")
        st.markdown(f"**Diagnostics:** {', '.join(nice(d) for d in twin['diagnostics']) or 'none'}")
        st.markdown(f"**Stale sensors:** {', '.join(twin['stale_sensors']) or 'none'}")
    else:
        st.caption("Waiting for the twin engine.")

    st.subheader("ML anomaly detection")
    if ml and ml.get("models"):
        table = pd.DataFrame(ml["models"]).T  # one row per model
        st.dataframe(table[["anomaly_score", "is_anomaly", "severity", "rolling_anomaly_rate"]])
    else:
        st.caption("Not available yet.")


def sensor_chart(frame, columns, title, unit, step=False):
    fig = go.Figure()
    for name in columns:
        fig.add_trace(go.Scatter(x=frame.index, y=frame[name], name=name, mode="lines",
                                 line_shape="hv" if step else "linear"))  # "hv" = steps, for 0/1 signals
    # Shade the reported failure period, if it's inside the time shown.
    first, last = frame.index[0], frame.index[-1]
    for failure in c.FAILURES:
        start, end = pd.Timestamp(failure["start"]), pd.Timestamp(failure["end"])
        if start <= last and end >= first:
            fig.add_vrect(x0=max(start, first), x1=min(end, last), fillcolor="red", opacity=0.08, line_width=0)
    fig.update_layout(title=title, yaxis_title=unit, height=260,
                      margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h"),
                      uirevision=title)  # keeps your zoom when the chart refreshes
    st.plotly_chart(fig, key=title)


def show_sensor_charts(rows):
    st.subheader("Live sensors")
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
    st.subheader("Fidelity and drift")
    col1, col2, col3 = st.columns(3)
    twin, drift = data["twin"], data["drift"]

    with col1:
        st.markdown("**Sensor & temporal fidelity**")
        st.markdown(f"Rows received: **{data['received']:,}**  \n"
                    f"Missing: **{data['missing']}** · duplicates: **{data['duplicates']}**  \n"
                    f"Scheduling error (ms): {timing_summary(data['scheduling_errors_ms'])}  \n"
                    f"Delivery lag (ms): {timing_summary(data['lags_ms'])}")
        gap = data["last_gap"]
        if gap:
            st.caption(f"Last compressed gap: {gap['from']} → {gap['to']} "
                       f"({gap['duration_s'] / 3600:.1f} h replayed as {gap['compressed_to_s']:g} s)")

    with col2:
        st.markdown("**Representation fidelity**")
        if twin:
            issues = ", ".join(nice(i) for i in twin["fidelity_issues"]) or "none"
            st.markdown(f"Snapshots checked: **{twin['fidelity_checked_snapshots']:,}**  \n"
                        f"Current rule inconsistencies: **{issues}**")
        else:
            st.caption("Waiting for the twin engine.")

    with col3:
        st.markdown("**Drift**")
        if twin:
            alerts = ", ".join(nice(a) for a in twin["drift"]["alerts"]) or "no alerts"
            st.markdown(f"State transitions: **{alerts}**")
        if drift and drift.get("status") == "evaluated":
            verdict = "DRIFT" if drift["drift_detected"] else "no drift"
            st.markdown(f"Data drift (DV_pressure): **{verdict}**  \n"
                        f"shift {drift['rolling_adjusted_mean_bar']:+.3f} bar "
                        f"(limit ±{drift['threshold_abs_adjusted_mean_bar']:.3f})")
        else:
            st.markdown("Data drift (DV_pressure): **waiting for first check**")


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
        show_twin_and_ml(data["twin"], data["ml"])
    show_sensor_charts(data["rows"])
    show_fidelity_and_drift(data)


live_page()
