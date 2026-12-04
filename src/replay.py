"""Historical replay: publish MetroPT rows to MQTT at a configurable speed.

Usage: uv run python src/replay.py        (settings via environment variables)

For each row it publishes the 16 per-sensor messages, then the snapshot (which
therefore also marks "row complete"). Wall-clock scheduling follows the plan:
a row with data time T is due at t0 + (T - T0) / speed, except that gaps longer
than GAP_THRESHOLD_S take only GAP_COMPRESS_TO_S wall seconds. Rows before
REPLAY_START are sent as fast as possible with status "warmup".
"""
import json
import os
import signal
import sys
import threading
import time

import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt
import pyarrow.parquet as pq

import contract as c

DATA = os.environ.get("REPLAY_DATA", "data/metropt.parquet")
START = pd.Timestamp(os.environ.get("REPLAY_START", "2022-02-28T18:00:00"))
END = pd.Timestamp(os.environ.get("REPLAY_END", "2022-03-01T02:00:00"))
SPEED = float(os.environ.get("REPLAY_SPEED", "60"))
WARMUP_S = int(os.environ.get("REPLAY_WARMUP_S", "1800"))
GAP_THRESHOLD_S = float(os.environ.get("GAP_THRESHOLD_S", "60"))
GAP_COMPRESS_TO_S = float(os.environ.get("GAP_COMPRESS_TO_S", "2"))
PUBLISH_SENSORS = os.environ.get("PUBLISH_SENSORS", "1") != "0"
CHUNK_ROWS = 50_000
ISO = "%Y-%m-%dT%H:%M:%S"

stop = threading.Event()
signal.signal(signal.SIGINT, lambda *_: stop.set())
signal.signal(signal.SIGTERM, lambda *_: stop.set())


def load_window():
    """Return the rows in [START - warmup, END] plus the global row number of the first one."""
    first_ts = START - pd.Timedelta(seconds=WARMUP_S)
    timestamps = pq.read_table(DATA, columns=[c.TIMESTAMP_COLUMN])[c.TIMESTAMP_COLUMN]
    timestamps = timestamps.to_numpy()
    first_seq = int(np.searchsorted(timestamps, first_ts.to_datetime64(), side="left"))
    df = pd.read_parquet(
        DATA,
        columns=[c.TIMESTAMP_COLUMN] + c.CHANNELS,
        filters=[(c.TIMESTAMP_COLUMN, ">=", first_ts), (c.TIMESTAMP_COLUMN, "<=", END)],
    )
    return df.reset_index(drop=True), first_seq


class Publisher:
    def __init__(self):
        self.connected = threading.Event()
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="metropt-replay")
        self.client.on_connect = lambda *_: self.connected.set()
        self.client.max_queued_messages_set(0)  # unlimited client-side queue
        for attempt in range(30):  # the broker may still be starting
            try:
                self.client.connect(c.MQTT_HOST, c.MQTT_PORT)
                break
            except OSError:
                time.sleep(1)
        else:
            sys.exit(f"Cannot reach broker at {c.MQTT_HOST}:{c.MQTT_PORT}")
        self.client.loop_start()
        if not self.connected.wait(10):
            sys.exit("Connected socket but no CONNACK from broker")

    def send(self, topic, payload, qos=0, retain=False):
        self.client.publish(topic, json.dumps(payload, separators=(",", ":")), qos=qos, retain=retain)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def main():
    df, first_seq = load_window()
    if df.empty:
        sys.exit(f"No rows between {START - pd.Timedelta(seconds=WARMUP_S)} and {END}")
    n = len(df)
    warmup_rows = int((df[c.TIMESTAMP_COLUMN] < START).sum())
    print(f"Replaying {n:,} rows ({warmup_rows:,} warmup) from {DATA}: "
          f"{START} -> {END} at {SPEED:g}x, gaps > {GAP_THRESHOLD_S:g}s compressed to "
          f"{GAP_COMPRESS_TO_S:g}s, per-sensor topics {'on' if PUBLISH_SENSORS else 'off'}",
          flush=True)

    # Wall-clock schedule (seconds after t0) for every non-warmup row.
    seconds = df[c.TIMESTAMP_COLUMN].to_numpy().astype("datetime64[s]").astype("int64")
    step = np.diff(seconds, prepend=seconds[0]).astype(float)
    wall_step = np.where(step > GAP_THRESHOLD_S, GAP_COMPRESS_TO_S, step / SPEED)
    wall_step[:warmup_rows + 1] = 0.0  # warmup is unscheduled; first real row is due at t0
    offset = np.cumsum(wall_step)

    pub = Publisher()
    clock = {"replay_ts": None, "seq": None, "speed": SPEED, "status": None,
             "start": START.strftime(ISO), "end": END.strftime(ISO)}

    def send_clock(status, ts, seq):
        clock.update(status=status, replay_ts=ts, seq=seq)
        pub.send(c.CLOCK_TOPIC, clock, qos=1, retain=True)

    status = c.STATUS_WARMUP if warmup_rows else c.STATUS_RUNNING
    send_clock(status, df.iloc[0][c.TIMESTAMP_COLUMN].strftime(ISO), first_seq)
    t0 = None
    last_clock = last_log = 0.0
    late = 0
    for chunk_start in range(0, n, CHUNK_ROWS):
        chunk = df.iloc[chunk_start:chunk_start + CHUNK_ROWS]
        ts_strings = chunk[c.TIMESTAMP_COLUMN].dt.strftime(ISO).tolist()
        columns = {ch: chunk[ch].tolist() for ch in c.CHANNELS}  # native int/float
        for j, ts in enumerate(ts_strings):
            if stop.is_set():
                break
            i = chunk_start + j
            seq = first_seq + i

            if i == warmup_rows:  # first real row: start the wall clock
                status = c.STATUS_RUNNING
                t0 = time.time()
                send_clock(status, ts, seq)
            if t0 is not None:
                is_gap = i > warmup_rows and step[i] > GAP_THRESHOLD_S
                if is_gap:
                    previous = pd.Timestamp(int(seconds[i - 1]), unit="s").strftime(ISO)
                    pub.send(c.GAP_TOPIC, {"from": previous, "to": ts,
                                           "duration_s": float(step[i]),
                                           "compressed_to_s": GAP_COMPRESS_TO_S}, qos=1)
                    send_clock(c.STATUS_GAP, previous, seq - 1)
                due = t0 + offset[i]
                wait = due - time.time()
                if wait > 0:
                    stop.wait(wait)
                elif wait < -0.1:
                    late += 1
                if is_gap:
                    send_clock(c.STATUS_RUNNING, ts, seq)
            else:
                due = None

            values = {ch: columns[ch][j] for ch in c.CHANNELS}
            now = time.time()
            if PUBLISH_SENSORS:
                for ch in c.CHANNELS:
                    pub.send(c.sensor_topic(ch), {"ts": ts, "seq": seq, "pub": now, "value": values[ch]})
            snapshot = {"ts": ts, "seq": seq, "pub": now, "values": values}
            if due is not None:
                snapshot["due"] = due  # scheduled wall time, for the fidelity monitor
            pub.send(c.SNAPSHOT_TOPIC, snapshot)

            if now - last_clock >= 1.0:
                send_clock(status, ts, seq)
                last_clock = now
            if now - last_log >= 10.0:
                print(f"[{status}] {ts}  row {i + 1:,}/{n:,}  late rows: {late}", flush=True)
                last_log = now
        if stop.is_set():
            break

    final = c.STATUS_STOPPED if stop.is_set() else c.STATUS_FINISHED
    send_clock(final, ts, seq)
    time.sleep(0.5)  # let queued messages flush
    pub.close()
    print(f"{final}: {i + 1:,} rows published, {late} rows more than 100 ms late", flush=True)


if __name__ == "__main__":
    main()
