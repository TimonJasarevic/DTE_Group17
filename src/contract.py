"""Shared message contract for the MetroPT digital shadow.

Import topic names, channel names and payload helpers from here instead of
hard-coding strings, so replay, twin engine and dashboard cannot drift apart.
See MetroPT_integration_rules.pdf (shared in the group chat) for the readable version.
"""
import os

# --- Broker -----------------------------------------------------------------
# Inside Docker Compose the broker is reachable as "mosquitto"; from your own
# machine it is "localhost". Override with MQTT_HOST / MQTT_PORT.
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))

# --- Channels (exact CSV column names, including the source's "DV_eletric") --
ANALOG_CHANNELS = {
    # name: unit
    "TP2": "bar",
    "TP3": "bar",
    "H1": "bar",
    "DV_pressure": "bar",
    "Reservoirs": "bar",
    "Oil_temperature": "degC",
    "Flowmeter": "m3/h",
    "Motor_current": "A",
}
DIGITAL_CHANNELS = [
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]
CHANNELS = list(ANALOG_CHANNELS) + DIGITAL_CHANNELS  # the 16 APU channels
TIMESTAMP_COLUMN = "timestamp"

# --- Topics -----------------------------------------------------------------
ROOT = "metropt"
SENSOR_TOPIC = ROOT + "/apu/sensor/{channel}"  # one message per channel per row
SENSOR_WILDCARD = ROOT + "/apu/sensor/+"
SNAPSHOT_TOPIC = ROOT + "/apu/snapshot"         # one message per row, all 16 values
CLOCK_TOPIC = ROOT + "/replay/clock"            # retained, ~1 Hz wall clock + status changes
GAP_TOPIC = ROOT + "/replay/gap"                # one message per compressed gap
TWIN_STATE_TOPIC = ROOT + "/twin/state"         # retained, published by the twin engine
FIDELITY_TOPIC = ROOT + "/fidelity/temporal"    # retained, published by the fidelity monitor
ML_TOPIC = ROOT + "/ml/anomaly"                 # Role 3: ml.mqtt_interface.localization_payload() as JSON
DATA_DRIFT_TOPIC = ROOT + "/ml/data_drift/dv_pressure"  # data-drift result (ml/dv_pressure_drift_consumer.py)


def sensor_topic(channel: str) -> str:
    return SENSOR_TOPIC.format(channel=channel)


# --- Replay status values (CLOCK_TOPIC "status") -----------------------------
STATUS_WARMUP = "warmup"      # rows before START, published as fast as possible
STATUS_RUNNING = "running"
STATUS_GAP = "gap"            # inside a compressed gap
STATUS_FINISHED = "finished"
STATUS_STOPPED = "stopped"     # replay interrupted (Ctrl+C / docker stop)

# --- Known failures (maintenance reports; Veloso et al. 2022) ---------------
FAILURES = [
    {"id": 1, "start": "2022-02-28T21:53:00", "end": "2022-03-01T02:00:00",
     "label": "Air leak in the air dryer"},
    {"id": 2, "start": "2022-03-23T14:54:00", "end": "2022-03-23T15:24:00",
     "label": "Air leak in clients"},
    {"id": 3, "start": "2022-05-30T12:00:00", "end": "2022-06-02T06:18:00",
     "label": "Oil leak in the compressor"},
]

# --- Chronological split (Role 3) ---------------------------------------------
TRAIN_END = "2022-02-01T00:00:00"        # January = training
CALIBRATION_END = "2022-02-21T00:00:00"  # 1-20 Feb = threshold calibration
# 21 Feb onward = replay / test
