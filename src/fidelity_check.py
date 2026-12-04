"""Sensor & temporal fidelity check: does the replay reproduce the dataset faithfully?

Start this FIRST, then start a replay. It listens to everything the replay
publishes, and when the replay says "finished" (or "stopped") it prints a report:

  Sensor fidelity   - did every row arrive, once, in order, with all 16 sensors?
                    - are the values and timestamps exactly the ones in the dataset?
  Temporal fidelity - scheduling error: how far from its planned time was each row sent?
                    - delivery lag: how long from sending to arriving here (via the broker)?

Run it:   uv run python src/fidelity_check.py               (prints the report)
          uv run python src/fidelity_check.py results.json  (also saves it as JSON)
"""
import json
import sys
import threading
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

import contract as c

DATA_FILE = "data/metropt.parquet"

# Everything we collect during one replay run.
snapshots = {}         # seq -> (ts, values) for every snapshot received
sensor_counts = {}     # seq -> how many per-sensor messages arrived for that row
duplicates = 0
out_of_order = 0
last_seq = None
scheduling_errors_ms = []  # sent time - planned time, per row
lags_ms = []               # arrival time - sent time, per row
gaps = []                  # compressed gaps announced by the replay
replay_info = {}           # speed, start, end (from the clock message)
run_started = False
run_finished = threading.Event()


def on_connect(client, userdata, flags, reason_code, properties):
    client.subscribe([(c.SNAPSHOT_TOPIC, 0), (c.SENSOR_WILDCARD, 0),
                      (c.CLOCK_TOPIC, 1), (c.GAP_TOPIC, 1)])
    print("Listening. Now start a replay, e.g.: docker compose up replay", flush=True)


def on_message(client, userdata, message):
    global duplicates, out_of_order, last_seq, run_started
    arrived = time.time()
    payload = json.loads(message.payload)

    if message.topic == c.CLOCK_TOPIC:
        if message.retain:
            return  # leftover from an earlier run, ignore
        if payload["status"] in (c.STATUS_WARMUP, c.STATUS_RUNNING) and not run_started:
            run_started = True
            replay_info.update(payload)
            print(f"Replay started: {payload['start']} -> {payload['end']} at {payload['speed']:g}x", flush=True)
        if payload["status"] in (c.STATUS_FINISHED, c.STATUS_STOPPED) and run_started:
            replay_info["status"] = payload["status"]
            run_finished.set()
        return

    if not run_started:
        return  # only measure a run we saw from the beginning

    if message.topic == c.GAP_TOPIC:
        gaps.append(payload)

    elif message.topic == c.SNAPSHOT_TOPIC:
        seq = payload["seq"]
        if seq in snapshots:
            duplicates += 1
            return
        if last_seq is not None and seq < last_seq:
            out_of_order += 1
        last_seq = seq
        snapshots[seq] = (payload["ts"], payload["values"])
        if "due" in payload:  # warmup rows are not scheduled, so they are not timed
            scheduling_errors_ms.append((payload["pub"] - payload["due"]) * 1000)
            lags_ms.append((arrived - payload["pub"]) * 1000)

    else:  # one of the 16 per-sensor topics
        seq = payload["seq"]
        sensor_counts[seq] = sensor_counts.get(seq, 0) + 1


def compare_with_dataset():
    """Check every received row against the Parquet file: same timestamp, same 16 values?"""
    seqs = sorted(snapshots)
    first_ts, last_ts = snapshots[seqs[0]][0], snapshots[seqs[-1]][0]
    window = pd.read_parquet(
        DATA_FILE, columns=[c.TIMESTAMP_COLUMN] + c.CHANNELS,
        filters=[(c.TIMESTAMP_COLUMN, ">=", pd.Timestamp(first_ts)),
                 (c.TIMESTAMP_COLUMN, "<=", pd.Timestamp(last_ts))])
    # The dataset row for "seq" is at position (seq - first seq) in this window.
    wrong_rows = 0
    for seq in seqs:
        ts, values = snapshots[seq]
        expected = window.iloc[seq - seqs[0]]
        same_time = expected[c.TIMESTAMP_COLUMN].strftime("%Y-%m-%dT%H:%M:%S") == ts
        same_values = all(expected[name] == values[name] for name in c.CHANNELS)
        if not (same_time and same_values):
            wrong_rows += 1
    return wrong_rows


def summary(values_ms):
    if not values_ms:
        return None
    p50, p95, p99 = np.percentile(values_ms, [50, 95, 99])
    return {"p50": round(p50, 2), "p95": round(p95, 2), "p99": round(p99, 2),
            "max": round(max(values_ms), 2)}


def build_report():
    seqs = sorted(snapshots)
    expected_rows = seqs[-1] - seqs[0] + 1  # rows are numbered consecutively
    sensors_on = len(sensor_counts) > 0
    incomplete = sum(1 for s in seqs if sensor_counts.get(s, 0) != 16) if sensors_on else None
    return {
        "replay": {k: replay_info.get(k) for k in ("start", "end", "speed", "status")},
        "sensor_fidelity": {
            "rows_received": len(seqs),
            "rows_missing": expected_rows - len(seqs),
            "duplicates": duplicates,
            "out_of_order": out_of_order,
            "rows_with_incomplete_sensor_messages": incomplete,
            "rows_not_matching_dataset": compare_with_dataset(),
        },
        "temporal_fidelity": {
            "timed_rows": len(scheduling_errors_ms),
            "scheduling_error_ms": summary(scheduling_errors_ms),
            "delivery_lag_ms": summary(lags_ms),
            "rows_more_than_100ms_late": sum(1 for e in scheduling_errors_ms if e > 100),
            "compressed_gaps": len(gaps),
        },
    }


def print_report(report):
    print("\n=== Fidelity report ===")
    r = report["replay"]
    print(f"Replay {r['start']} -> {r['end']} at {r['speed']:g}x ({r['status']})")
    print("\nSensor fidelity")
    for key, value in report["sensor_fidelity"].items():
        print(f"  {key.replace('_', ' '):40} {value if value is not None else 'n/a (sensor topics off)'}")
    print("\nTemporal fidelity")
    for key, value in report["temporal_fidelity"].items():
        if isinstance(value, dict):
            value = "  ".join(f"{k} {v}" for k, v in value.items())
        print(f"  {key.replace('_', ' '):40} {value}")


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="metropt-fidelity-check")
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(c.MQTT_HOST, c.MQTT_PORT)
    except OSError:
        raise SystemExit(f"Can't reach the broker at {c.MQTT_HOST}:{c.MQTT_PORT}")
    client.loop_start()
    try:
        run_finished.wait()
    except KeyboardInterrupt:
        print("\nStopped before the replay finished; reporting what arrived so far.")
    time.sleep(1)  # let the last messages arrive
    client.loop_stop()
    if not snapshots:
        raise SystemExit("No replay data received.")

    report = build_report()
    print_report(report)
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved to {sys.argv[1]}")


if __name__ == "__main__":
    main()
