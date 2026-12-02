"""Calibrate uninterrupted loaded-command dwell time using PRE-replay MetroPT data.

This is a COMMAND-duration diagnostic, not measured compressor-loaded runtime.
CSV columns: timestamp, DV_eletric, COMP, Motor_current, LPS, Oil_level, TP3.
Intervals must be fully observed at consecutive 1-second timestamps and have
consistent complementary control signals throughout; warning-affected intervals
are censored. January establishes a baseline, February 1–20 calibrates, and
Feb 21+ is not read. No failure labels are assumed.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibrate_transition_drift import PERIODS

COLS = ["timestamp", "DV_eletric", "COMP", "Motor_current", "LPS", "Oil_level", "TP3"]


def collect_loaded_command_dwells(path: Path, chunksize: int = 150_000):
    """Return complete command dwell seconds per period and censor statistics.

    Complete = entered from a directly observed command=0, exited to a directly
    observed command=0, all records are one second apart and satisfy the clean
    control/pressure mask. Data gaps and warning rows invalidate an episode.
    """
    durations = {period: [] for period in PERIODS}
    quality = {period: Counter() for period in PERIODS}
    prev_time = None
    prev_period = None
    prev_command = None
    active_length = 0
    active_entered = False
    active_period = None

    def close(next_command, contiguous, next_period):
        nonlocal active_length, active_entered, active_period
        if active_length:
            if (active_entered and contiguous and next_period == active_period
                    and next_command == 0):
                durations[active_period].append(active_length)
                quality[active_period]["complete_dwells"] += 1
            else:
                quality[active_period]["censored_dwells"] += 1
        active_length = 0
        active_entered = False
        active_period = None

    for chunk in pd.read_csv(path, usecols=COLS, chunksize=chunksize):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="raise")
        if chunk["timestamp"].isna().any():
            raise ValueError("Invalid timestamps")
        if not chunk["timestamp"].is_monotonic_increasing:
            raise ValueError("Out-of-order timestamps in a chunk")
        for period, (start, end) in PERIODS.items():
            frame = chunk.loc[(chunk["timestamp"] >= start) & (chunk["timestamp"] < end)]
            if frame.empty:
                continue
            ts = frame["timestamp"].to_numpy(dtype="datetime64[ns]")
            v = frame["DV_eletric"].to_numpy()
            c = frame["COMP"].to_numpy()
            current = frame["Motor_current"].to_numpy(dtype=float)
            lps = frame["LPS"].to_numpy()
            oil = frame["Oil_level"].to_numpy()
            pressure = frame["TP3"].to_numpy(dtype=float)
            # State 0 is an eligible inactive command; 1 is an eligible active command.
            # State -1 censors a run, rather than silently treating bad data as off.
            eligible = (np.isfinite(current) & np.isfinite(pressure)
                        & ((v == 0) | (v == 1)) & (c == 1 - v)
                        & (lps == 0) & (oil == 0) & (pressure >= 7))
            codes = np.where(eligible, v, -1).astype(np.int8)
            quality[period]["rows"] += len(codes)
            quality[period]["ineligible_rows"] += int((codes < 0).sum())

            # Vectorized segment boundaries, including chunk and period boundary.
            boundaries = [0]
            for k in range(1, len(codes)):
                if codes[k] != codes[k-1] or ts[k] - ts[k-1] != np.timedelta64(1, "s"):
                    boundaries.append(k)
            boundaries.append(len(codes))
            for i, j in zip(boundaries[:-1], boundaries[1:]):
                command = int(codes[i])
                first_t = pd.Timestamp(ts[i])
                last_t = pd.Timestamp(ts[j-1])
                consecutive = (prev_time is not None and prev_period == period
                               and first_t - prev_time == pd.Timedelta(seconds=1))
                if not consecutive:
                    close(-1, False, period)
                    if prev_time is not None and prev_period == period:
                        quality[period]["time_gaps"] += 1
                elif active_length and command != 1:
                    close(command, True, period)

                if command == 1:
                    if active_length and consecutive:
                        active_length += j - i
                    else:
                        active_length = j - i
                        active_entered = consecutive and prev_command == 0
                        active_period = period
                prev_time = last_t
                prev_command = command
                prev_period = period
        if chunk["timestamp"].iloc[-1] >= PERIODS["calibration"][1]:
            break
    close(-1, False, None)
    return durations, {p: dict(q) for p, q in quality.items()}


def report_threshold(dwells, quality, min_samples=20):
    jan = np.asarray(dwells["baseline"], dtype=float)
    feb = np.asarray(dwells["calibration"], dtype=float)
    sufficient = len(jan) >= min_samples and len(feb) >= min_samples
    jan_median = float(np.median(jan)) if len(jan) else None
    feb_p99 = float(np.quantile(feb, .99)) if len(feb) else None
    threshold = max(3 * jan_median, feb_p99) if sufficient else None
    return {
        "metric": "loaded_command_continuous_dwell_seconds",
        "meaning": "DV_eletric=1 command duration, not verified compressor-loaded physical operation",
        "source_periods": {k: [str(a), str(b)] for k, (a,b) in PERIODS.items()},
        "evaluation_data_used": False,
        "clean_screen": "COMP=1-DV_eletric, LPS=0, Oil_level=0, TP3>=7, finite current, 1s cadence; NOT independently verified healthy",
        "quality": quality,
        "january_n": len(jan), "february_n": len(feb),
        "january_median_s": jan_median, "february_p99_s": feb_p99,
        "long_command_threshold_s": threshold,
        "status": "provisional_calibrated" if sufficient else "insufficient_clean_dwells",
        "limitation": "Command duration is not motor runtime; validate against maintenance logs and operating context before interpreting alerts."
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data/dataset_train.csv"))
    ap.add_argument("--output", type=Path, default=Path("output/student2"))
    ap.add_argument("--chunksize", type=int, default=150_000)
    args = ap.parse_args()
    if not args.data.is_file():
        ap.error(f"CSV not found: {args.data}")
    data, quality = collect_loaded_command_dwells(args.data, args.chunksize)
    report = report_threshold(data, quality)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "loaded_command_calibration.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== LOADED-COMMAND CALIBRATION (not physical loaded state) ===")
    print("January completed:", report["january_n"], "median:", report["january_median_s"])
    print("February completed:", report["february_n"], "p99:", report["february_p99_s"])
    print("Limit:", report["long_command_threshold_s"], "status:", report["status"])
    print("Quality:", quality)
    print("Saved:", path)


if __name__ == "__main__":
    main()
