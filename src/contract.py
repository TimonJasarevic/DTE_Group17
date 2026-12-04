"""The shared "contract" of the project: all names that more than one program uses.

Everything talks through the MQTT broker, never directly. So if the replay sends
to "metropt/apu/snapshot" and someone listens to "metropt/apu/snapshots", nothing
crashes, you just silently get nothing. To avoid that, every program imports
the topic names, sensor names and dates from this one file instead of typing them.
"""
import os

# ---- Broker ------------------------------------------------------------------
# Inside Docker the broker is called "mosquitto" (the service name in compose.yaml).
# From your own laptop it's "localhost". The MQTT_HOST variable decides which.
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))

# ---- The 16 APU sensors --------------------------------------------------------
# Exactly as named in the CSV, including the typo "DV_eletric" from the source,
# so nobody ever has to translate names.
ANALOG_CHANNELS = {  # name: unit
    "TP2": "bar",
    "TP3": "bar",
    "H1": "bar",
    "DV_pressure": "bar",
    "Reservoirs": "bar",
    "Oil_temperature": "degC",
    "Flowmeter": "m3/h",
    "Motor_current": "A",
}
DIGITAL_CHANNELS = [  # these are always 0 or 1
    "COMP",
    "DV_eletric",
    "Towers",
    "MPG",
    "LPS",
    "Pressure_switch",
    "Oil_level",
    "Caudal_impulses",
]
CHANNELS = list(ANALOG_CHANNELS) + DIGITAL_CHANNELS  # all 16
TIMESTAMP_COLUMN = "timestamp"

# ---- MQTT topics -----------------------------------------------------------------
ROOT = "metropt"
# from the replay:
SENSOR_TOPIC = ROOT + "/apu/sensor/{channel}"   # one message per sensor per row
SENSOR_WILDCARD = ROOT + "/apu/sensor/+"         # "+" = all 16 sensor topics at once
SNAPSHOT_TOPIC = ROOT + "/apu/snapshot"          # one message per row with all 16 values
CLOCK_TOPIC = ROOT + "/replay/clock"             # where the replay is (retained, ~1x per second)
GAP_TOPIC = ROOT + "/replay/gap"                 # announces a long stop that was shortened
# from the other parts of the twin:
TWIN_STATE_TOPIC = ROOT + "/twin/state"          # twin engine (Role 2), retained
ML_ANOMALY_TOPIC = ROOT + "/ml/anomalies"        # ML results per snapshot (Role 3), not retained
DATA_DRIFT_TOPIC = ROOT + "/ml/data_drift/dv_pressure"  # data-drift check on DV_pressure
FIDELITY_TOPIC = ROOT + "/fidelity/temporal"     # reserved for live fidelity numbers


def sensor_topic(channel):
    """e.g. sensor_topic("TP2") -> "metropt/apu/sensor/TP2" """
    return SENSOR_TOPIC.format(channel=channel)


# ---- Replay status (the "status" field in the clock message) ---------------------
STATUS_WARMUP = "warmup"      # sending history before START as fast as possible
STATUS_RUNNING = "running"    # normal timed replay
STATUS_GAP = "gap"            # in a shortened long stop
STATUS_FINISHED = "finished"  # reached the end
STATUS_STOPPED = "stopped"    # interrupted (Ctrl+C or docker stop)

# ---- Known failures, from the maintenance reports (Veloso et al. 2022) -----------
# This is ground truth for EVALUATION only. The twin itself never gets to see it.
FAILURES = [
    {"id": 1, "start": "2022-02-28T21:53:00", "end": "2022-03-01T02:00:00",
     "label": "Air leak in the air dryer"},
    {"id": 2, "start": "2022-03-23T14:54:00", "end": "2022-03-23T15:24:00",
     "label": "Air leak in clients"},
    {"id": 3, "start": "2022-05-30T12:00:00", "end": "2022-06-02T06:18:00",
     "label": "Oil leak in the compressor"},
]

# ---- How we split the data in time (so ML never trains on the test period) -------
TRAIN_END = "2022-02-01T00:00:00"        # January = training
CALIBRATION_END = "2022-02-21T00:00:00"  # 1-20 Feb = tuning thresholds
# from 21 Feb on = replay / test (all three failures are in here)
