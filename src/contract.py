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

# What each sensor measures, and how it produces readings (the assignment asks us to
# document this). In MetroPT ALL 16 are PERIODIC: one reading per second (1 Hz) while
# the train is switched on, and no readings while it's off (e.g. 02:00-06:00 every night).
# The digital ones are on/off states that are SAMPLED every second, not events.
# Descriptions based on Veloso et al. (2022), the MetroPT data paper.
SENSOR_INFO = {
    "TP2": "pressure on the compressor (bar)",
    "TP3": "pressure generated at the pneumatic panel (bar)",
    "H1": "pressure valve, active above the 10.2 bar operating pressure (bar)",
    "DV_pressure": "pressure drop when the air-dryer towers discharge water (bar)",
    "Reservoirs": "pressure inside the air tanks (bar)",
    "Oil_temperature": "temperature of the compressor oil (degC)",
    "Flowmeter": "airflow at the pneumatic control panel (m3/h)",
    "Motor_current": "compressor motor current: ~0 A off, ~4 A unloaded, ~7 A loaded (A)",
    "COMP": "air intake valve signal: 1 when no air is taken in (compressor off/unloaded)",
    "DV_eletric": "compressor outlet valve command: 1 when the compressor works under load",
    "Towers": "which air-dryer tower is active (0 = tower one, 1 = tower two)",
    "MPG": "intake valve command when pressure is below 8.2 bar",
    "LPS": "low pressure signal: 1 when pressure drops below 7 bar",
    "Pressure_switch": "pressure detected at the pilot control valve",
    "Oil_level": "1 when the compressor oil level is below the expected level",
    "Caudal_impulses": "pulses from the flowmeter signalling airflow",
}
SAMPLING = "periodic, 1 Hz (while the train is switched on)"
TIMESTAMP_COLUMN = "timestamp"

# ---- MQTT topics -----------------------------------------------------------------
ROOT = "metropt"
# from the replay:
SENSOR_TOPIC = ROOT + "/apu/sensor/{channel}"   # one message per sensor per row
SENSOR_WILDCARD = ROOT + "/apu/sensor/+"         # "+" = all 16 sensor topics at once
SNAPSHOT_TOPIC = ROOT + "/apu/snapshot"          # one message per row with all 16 values
CLOCK_TOPIC = ROOT + "/replay/clock"             # where the replay is (retained, ~1x per second)
GAP_TOPIC = ROOT + "/replay/gap"                 # announces a long stop (and how long we wait for it)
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
STATUS_GAP = "gap"            # waiting through a long stop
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
