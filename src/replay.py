"""Historical replay: plays the MetroPT data back over MQTT, as if the train was live.

This script stands in for the real train + its sensors. It reads a time window
from the Parquet file and publishes every row (= one second of data) to the
broker, on a schedule. At speed 60, one real second covers one minute of data.

For every row it publishes:
  1. 16 small messages, one per sensor (metropt/apu/sensor/<name>)
  2. one "snapshot" message with all 16 values together (metropt/apu/snapshot)
The snapshot goes last, so when you receive it you know the row is complete.

Timing follows the assignment's rule exactly: a reading with data time T is sent at
    t0 + (T - T0) / speed
where t0 = real time when the replay starts and T0 = the start of the chosen window.
Optional, for demos only: COMPRESS_GAPS=1 shortens long stops (e.g. the train being
off overnight) to a couple of seconds. That's a deliberate deviation from the rule
above, so it's off by default.

Run it:  uv run python src/replay.py
Settings come from environment variables (see the list below), e.g.
         REPLAY_SPEED=20 uv run python src/replay.py   (keep it <= 30: the ML can't keep up beyond that)
"""
import json
import os
import signal
import time

import pandas as pd
import paho.mqtt.client as mqtt

import contract as c

# ---- Settings (environment variable, or the default demo values) -------------
DATA_FILE = os.environ.get("REPLAY_DATA", "data/metropt.parquet")
# Default = the demo: 30 min of normal operation, then failure 1 (air leak, reported from 21:53).
START = pd.Timestamp(os.environ.get("REPLAY_START", "2022-02-28T21:30:00"))
END = pd.Timestamp(os.environ.get("REPLAY_END", "2022-02-28T23:30:00"))
# 30x: the ML can score ~60 snapshots per second at most, so 30x leaves it room to keep up.
SPEED = float(os.environ.get("REPLAY_SPEED", "30"))          # data seconds per real second
WARMUP_SECONDS = int(os.environ.get("REPLAY_WARMUP_S", "1800"))  # history sent before START
GAP_THRESHOLD = float(os.environ.get("GAP_THRESHOLD_S", "60"))   # what counts as a "long stop"
COMPRESS_GAPS = os.environ.get("COMPRESS_GAPS", "0") == "1"      # 1 = shorten long stops (demo only)
GAP_REPLAY_TIME = float(os.environ.get("GAP_COMPRESS_TO_S", "2"))  # how long a shortened stop takes
PUBLISH_SENSORS = os.environ.get("PUBLISH_SENSORS", "1") != "0"  # 0 = only send snapshots
STARTUP_DELAY = float(os.environ.get("REPLAY_STARTUP_DELAY_S", "0"))  # wait before the first message

TIME_FORMAT = "%Y-%m-%dT%H:%M:%S"  # e.g. 2022-02-28T21:53:00

# Make "docker stop" behave like Ctrl+C, so we can still say "stopped" at the end.
signal.signal(signal.SIGTERM, signal.default_int_handler)


def load_rows():
    """Read the rows we want to replay, plus the row number of the first one.

    We also load WARMUP_SECONDS of history before START, so that anything
    using rolling averages (ML, drift) has data from the first real row on.
    """
    first_time = START - pd.Timedelta(seconds=WARMUP_SECONDS)

    # seq = row number in the FULL dataset. To know where our window starts,
    # count how many rows come before it (only the timestamp column is needed).
    all_times = pd.read_parquet(DATA_FILE, columns=[c.TIMESTAMP_COLUMN])[c.TIMESTAMP_COLUMN]
    first_seq = int((all_times < first_time).sum())

    # Now read just our window, with the timestamp and the 16 sensor columns.
    rows = pd.read_parquet(
        DATA_FILE,
        columns=[c.TIMESTAMP_COLUMN] + c.CHANNELS,
        filters=[(c.TIMESTAMP_COLUMN, ">=", first_time), (c.TIMESTAMP_COLUMN, "<=", END)],
    )
    return rows, first_seq


def connect_to_broker():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="metropt-replay")
    try:
        client.connect(c.MQTT_HOST, c.MQTT_PORT)
    except OSError:
        raise SystemExit(f"Can't reach the broker at {c.MQTT_HOST}:{c.MQTT_PORT}. "
                         "Start it with: docker compose up -d mosquitto")
    client.loop_start()  # paho sends our messages in a background thread
    return client


def publish(client, topic, payload, qos=0, retain=False):
    client.publish(topic, json.dumps(payload), qos=qos, retain=retain)


def main():
    rows, first_seq = load_rows()
    if rows.empty:
        raise SystemExit(f"No data between {START} and {END}")
    warmup_count = int((rows[c.TIMESTAMP_COLUMN] < START).sum())
    print(f"Replaying {len(rows):,} rows ({warmup_count:,} warmup), {START} -> {END}, "
          f"speed {SPEED:g}x, sensor topics {'on' if PUBLISH_SENSORS else 'off'}, "
          f"long stops {'shortened' if COMPRESS_GAPS else 'replayed in full'}", flush=True)

    client = connect_to_broker()
    if STARTUP_DELAY > 0:
        # In Docker all services start together; give the twin and ML a moment to load
        # and subscribe, so they don't miss the start of the replay.
        print(f"Waiting {STARTUP_DELAY:g} s for the other services to start listening...", flush=True)
        time.sleep(STARTUP_DELAY)

    # The clock message tells everyone where the replay is. It's "retained",
    # so a dashboard that starts later still gets the latest one right away.
    clock = {"replay_ts": None, "seq": None, "speed": SPEED, "status": None,
             "start": START.strftime(TIME_FORMAT), "end": END.strftime(TIME_FORMAT)}

    def send_clock(status, ts, seq):
        clock.update(status=status, replay_ts=ts, seq=seq)
        publish(client, c.CLOCK_TOPIC, clock, qos=1, retain=True)

    status = c.STATUS_WARMUP if warmup_count > 0 else c.STATUS_RUNNING
    first_ts = rows[c.TIMESTAMP_COLUMN].iloc[0].strftime(TIME_FORMAT)
    send_clock(status, first_ts, first_seq)  # announce the run before the first row

    start_wall_time = None  # real time when the first non-warmup row is sent
    planned_offset = 0.0    # where in real time (seconds after start) the current row belongs
    previous_time = None
    last_clock_sent = last_progress_print = 0.0
    late_rows = 0
    status_at_end = c.STATUS_FINISHED
    i, ts, seq = 0, first_ts, first_seq  # so the end message works even if stopped right away

    try:
        for i, row in enumerate(rows.itertuples(index=False)):
            data_time = row[0]  # first column is the timestamp
            ts = data_time.strftime(TIME_FORMAT)
            seq = first_seq + i
            due = None  # warmup rows have no schedule, they go out immediately

            if i == warmup_count:
                # First real row: the replay clock starts now.
                status = c.STATUS_RUNNING
                start_wall_time = time.time()
                due = start_wall_time
                send_clock(status, ts, seq)
            elif i > warmup_count:
                # How many seconds passed in the data since the previous row?
                data_gap = (data_time - previous_time).total_seconds()
                is_long_stop = data_gap > GAP_THRESHOLD
                if is_long_stop and COMPRESS_GAPS:
                    wait_for_this_row = GAP_REPLAY_TIME  # demo option: don't wait hours
                else:
                    wait_for_this_row = data_gap / SPEED  # the normal rule: (T - T0) / speed
                if is_long_stop:
                    # Long stop (e.g. the train is off overnight). Tell everyone, so the
                    # gap is visible instead of hidden, and say how long we'll wait for it.
                    previous_ts = previous_time.strftime(TIME_FORMAT)
                    publish(client, c.GAP_TOPIC, {"from": previous_ts, "to": ts,
                                                  "duration_s": data_gap,
                                                  "compressed_to_s": wait_for_this_row}, qos=1)
                    send_clock(c.STATUS_GAP, previous_ts, seq - 1)
                planned_offset += wait_for_this_row

                # We plan every row relative to the START of the replay, not "x seconds
                # after the previous row". That way small delays don't add up over time.
                due = start_wall_time + planned_offset
                wait = due - time.time()
                if wait > 0:
                    time.sleep(wait)
                elif wait < -0.1:
                    late_rows += 1  # more than 100 ms behind schedule

                if is_long_stop:
                    send_clock(c.STATUS_RUNNING, ts, seq)

            # ---- send this row ----
            # Analog sensors are decimals, digital ones are 0/1 (see contract.py).
            values = {}
            for name in c.ANALOG_CHANNELS:
                values[name] = float(getattr(row, name))
            for name in c.DIGITAL_CHANNELS:
                values[name] = int(getattr(row, name))
            now = time.time()
            if PUBLISH_SENSORS:
                for name in c.CHANNELS:
                    publish(client, c.sensor_topic(name),
                            {"ts": ts, "seq": seq, "pub": now, "value": values[name]})
            snapshot = {"ts": ts, "seq": seq, "pub": now, "values": values}
            if due is not None:
                snapshot["due"] = due  # when it SHOULD have gone out; used to measure fidelity
            publish(client, c.SNAPSHOT_TOPIC, snapshot)

            # Clock update about once per real second, progress print every 10 seconds.
            if now - last_clock_sent >= 1.0:
                send_clock(status, ts, seq)
                last_clock_sent = now
            if now - last_progress_print >= 10.0:
                print(f"[{status}] {ts}  row {i + 1:,}/{len(rows):,}  late rows: {late_rows}", flush=True)
                last_progress_print = now
            previous_time = data_time
    except KeyboardInterrupt:
        status_at_end = c.STATUS_STOPPED  # Ctrl+C or docker stop

    send_clock(status_at_end, ts, seq)
    time.sleep(0.5)  # give paho a moment to send the last messages
    client.loop_stop()
    client.disconnect()
    print(f"{status_at_end}: {i + 1:,} rows published, {late_rows} rows more than 100 ms late", flush=True)


if __name__ == "__main__":
    main()
