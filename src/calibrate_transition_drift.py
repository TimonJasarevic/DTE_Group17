"""Calibrate per-mode APU state dwell thresholds without looking into replay data.

Usage: python -m src.calibrate_transition_drift --data data/dataset_train.csv

January is a candidate baseline, February 1-20 is calibration, and February 21+
is held out. 'Clean' is a signal-based proxy, not verified maintenance health.
Completed dwells require two directly observed, different valid operating modes
at consecutive one-second timestamps. Invalid/gapped/partial dwells are censored.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["timestamp", "Motor_current", "DV_eletric", "COMP", "LPS", "Oil_level", "TP3"]
MODE = {1: "off", 2: "unloaded", 3: "loaded"}
PERIODS = {
    "baseline": (pd.Timestamp("2022-01-01"), pd.Timestamp("2022-02-01")),
    "calibration": (pd.Timestamp("2022-02-01"), pd.Timestamp("2022-02-21")),
}


@dataclass
class OpenRun:
    mode: int
    start: pd.Timestamp
    end: pd.Timestamp
    length: int
    entered_from_known: bool


def clean_modes(frame: pd.DataFrame) -> np.ndarray:
    """Return 0 for unusable/uncertain rows, 1/2/3 for clean known modes.

    This is a conservative screening rule, NOT a ground-truth health label.
    No replay/evaluation data is used to establish a threshold.
    """
    current = frame["Motor_current"].to_numpy(dtype=float)
    valve = frame["DV_eletric"].to_numpy(dtype=float)
    comp = frame["COMP"].to_numpy(dtype=float)
    lps = frame["LPS"].to_numpy(dtype=float)
    oil = frame["Oil_level"].to_numpy(dtype=float)
    pressure = frame["TP3"].to_numpy(dtype=float)
    eligible = (
        np.isfinite(current) & np.isfinite(valve) & np.isfinite(comp)
        & np.isfinite(lps) & np.isfinite(oil) & np.isfinite(pressure)
        & (lps == 0) & (oil == 0) & (pressure >= 7.0)
        & ((valve == 0) | (valve == 1))
        & (comp == 1 - valve)
    )
    codes = np.zeros(len(frame), dtype=np.int8)
    codes[eligible & (valve == 0) & (current < 1.5) & (current >= -0.5)] = 1
    codes[eligible & (valve == 0) & (current >= 1.5) & (current < 5.5)] = 2
    codes[eligible & (valve == 1) & (current >= 5.5) & (current < 8.5)] = 3
    return codes


def extract_clean_dwells(path: Path, chunksize: int = 150_000) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, int]]]:
    """Streaming, chunk-boundary safe contiguous run extraction.

    Only completed episodes bounded by valid state transitions are counted.
    Large timestamp gaps and incomplete/contaminated episodes are excluded.
    """
    durations = {p: {label: [] for label in MODE.values()} for p in PERIODS}
    quality = {p: Counter() for p in PERIODS}
    previous_time: pd.Timestamp | None = None
    open_run: OpenRun | None = None
    previous_mode = 0
    previous_period: str | None = None

    def close_run(next_mode: int, contiguous: bool, period: str | None):
        nonlocal open_run
        if open_run is None:
            return
        if (open_run.entered_from_known and contiguous and period == previous_period
                and next_mode > 0 and next_mode != open_run.mode):
            durations[previous_period][MODE[open_run.mode]].append(open_run.length)
            quality[previous_period]["completed_dwells"] += 1
        else:
            quality[previous_period]["censored_runs"] += 1
        open_run = None

    for chunk in pd.read_csv(path, usecols=COLUMNS, chunksize=chunksize):
        chunk["timestamp"] = pd.to_datetime(chunk["timestamp"], errors="raise")
        if chunk["timestamp"].isna().any():
            raise ValueError("Invalid timestamp")
        for period, (start, end) in PERIODS.items():
            frame = chunk.loc[(chunk["timestamp"] >= start) & (chunk["timestamp"] < end)]
            if frame.empty:
                continue
            times = frame["timestamp"].reset_index(drop=True)
            codes = clean_modes(frame)
            n = len(codes)
            quality[period]["rows"] += n
            quality[period]["eligible_rows"] += int(np.count_nonzero(codes))
            quality[period]["excluded_rows"] += int(np.count_nonzero(codes == 0))
            # Keep group boundaries at mode changes, gaps, or dataset/period boundaries.
            time_arr = times.to_numpy(dtype="datetime64[ns]")
            breaks = np.empty(n, dtype=bool)
            first_contiguous = (
                previous_time is not None and previous_period == period
                and times.iloc[0] - previous_time == pd.Timedelta(seconds=1)
            )
            breaks[0] = not(first_contiguous and previous_mode == int(codes[0]))
            if n > 1:
                adjacent = np.diff(time_arr) == np.timedelta64(1, "s")
                breaks[1:] = (codes[1:] != codes[:-1]) | ~adjacent
                quality[period]["gaps_inside_chunk"] += int(np.count_nonzero(~adjacent))
            if previous_time is not None and previous_period == period and not first_contiguous:
                quality[period]["gaps_at_chunk_boundary"] += 1
            boundaries = np.flatnonzero(breaks)
            if boundaries.size == 0 or boundaries[0] != 0:
                boundaries = np.insert(boundaries, 0, 0)
            starts = boundaries.tolist()
            ends = starts[1:] + [n]
            for i, j in zip(starts, ends):
                mode = int(codes[i])
                start_t, end_t = times.iloc[i], times.iloc[j-1]
                adjacent_to_prior = (
                    previous_time is not None and previous_period == period
                    and start_t - previous_time == pd.Timedelta(seconds=1)
                )
                if open_run is not None:
                    if (mode == open_run.mode and adjacent_to_prior and mode > 0):
                        open_run.end = end_t
                        open_run.length += j - i
                    else:
                        close_run(mode, adjacent_to_prior, period)
                if mode > 0 and open_run is None:
                    entered = adjacent_to_prior and previous_mode > 0 and previous_mode != mode
                    open_run = OpenRun(mode, start_t, end_t, j-i, entered)
                previous_time, previous_mode, previous_period = end_t, mode, period
        # All rows after the held-out start are ignored; never calibrate on them.
        if chunk["timestamp"].iloc[-1] >= PERIODS["calibration"][1]:
            break
    close_run(0, False, None)
    return durations, {p: dict(stats) for p, stats in quality.items()}


def make_report(durations, quality, min_samples: int = 20, ratio_floor: float = 3.0, quantile: float = 0.99):
    result = {"dataset_periods": {
        k: {"start": str(v[0]), "end_exclusive": str(v[1])} for k, v in PERIODS.items()
    }, "method": {
        "healthy_baseline": "Signal-based proxy only: LPS=0, Oil_level=0, TP3>=7, consistent COMP/DV_eletric and known current/valve mode",
        "completed_dwell": "Observed known->known transition on both sides, 1-second cadence, no gaps",
        "threshold": "max(3 * January median, February 99th percentile); only if each period has >= 20 completed dwells",
        "evaluation_data_used": False,
        "warning": "NOT manufacturer limits or verified healthy labels; manually verify failure-report exclusions before deployment",
    }, "quality": quality, "modes": {}}
    for mode in MODE.values():
        jan = np.asarray(durations["baseline"][mode], dtype=float)
        feb = np.asarray(durations["calibration"][mode], dtype=float)
        enough = len(jan) >= min_samples and len(feb) >= min_samples
        med = float(np.median(jan)) if len(jan) else None
        q_jan = float(np.quantile(jan, quantile)) if len(jan) else None
        q_feb = float(np.quantile(feb, quantile)) if len(feb) else None
        threshold = float(max(ratio_floor * med, q_feb)) if enough and med is not None else None
        result["modes"][mode] = {
            "january_n": len(jan), "february_n": len(feb),
            "january_median_s": med, "january_p99_s": q_jan,
            "february_median_s": float(np.median(feb)) if len(feb) else None,
            "february_p99_s": q_feb, "drift_long_dwell_threshold_s": threshold,
            "status": "provisional_calibrated" if enough else "insufficient_clean_dwells",
        }
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/dataset_train.csv"))
    parser.add_argument("--output", type=Path, default=Path("output/student2"))
    parser.add_argument("--chunksize", type=int, default=150_000)
    args = parser.parse_args(argv)
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}. Copy dataset_train.csv into data/ first.")
    durations, quality = extract_clean_dwells(args.data, args.chunksize)
    report = make_report(durations, quality)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "drift_calibration_pre_replay.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    csv_path = args.output / "drift_candidate_dwells.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["period", "mode", "duration_s"])
        for period, grouped in durations.items():
            for mode, seconds in grouped.items():
                writer.writerows((period, mode, s) for s in seconds)
    print("\n=== REAL-DATA PRE-REPLAY DWELL CALIBRATION ===")
    for mode, values in report["modes"].items():
        print(f"{mode:9} January n={values['january_n']:5}  Feb n={values['february_n']:5}  "
              f"January median={values['january_median_s']} s  "
              f"Feb p99={values['february_p99_s']} s  "
              f"limit={values['drift_long_dwell_threshold_s']} s  [{values['status']}]")
    for period, q in quality.items():
        print(f"{period}: {q}")
    print(f"\nSaved: {report_path}\nSaved: {csv_path}")
    print("IMPORTANT: These are provisional thresholds; verify healthy historical windows against maintenance records.")


if __name__ == "__main__":
    main()


def check_replay_duration(calibration: dict, mode: str, duration_s: float) -> dict:
    """Apply a frozen long-dwell threshold to one replay-time duration.

    This is a monitoring indicator, not a confirmed fault or statistical proof.
    Caller must reset dwell timing after gaps/staleness and mode changes.
    """
    if duration_s < 0 or not np.isfinite(duration_s):
        raise ValueError("duration_s must be finite and nonnegative")
    info = calibration["modes"].get(mode)
    if info is None:
        return {"mode": mode, "status": "not_supported", "alert": False}
    threshold = info["drift_long_dwell_threshold_s"]
    if threshold is None:
        return {"mode": mode, "status": "not_calibrated", "alert": False}
    return {
        "mode": mode,
        "status": "evaluated",
        "observed_duration_s": duration_s,
        "threshold_s": threshold,
        "alert": duration_s > threshold,
        "reason": "long_dwell_provisional" if duration_s > threshold else None,
    }
