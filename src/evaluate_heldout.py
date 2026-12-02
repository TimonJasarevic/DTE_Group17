"""Evaluate frozen MetroPT dwell limits on Feb 21+ data; never fit thresholds.

Usage: python -m src.evaluate_heldout --data data/dataset_train.csv
Reads timestamp, Motor_current, DV_eletric, COMP, LPS, Oil_level, TP3.
Flags >limit only for COMPLETED, consecutive episodes. Alert records show
co-occurring LPS and low TP3, not independently verified failures.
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

START = pd.Timestamp('2022-02-21')
COLS = ['timestamp', 'Motor_current', 'DV_eletric', 'COMP', 'LPS', 'Oil_level', 'TP3']
MODE = {0: 'unknown', 1: 'off', 2: 'unloaded', 3: 'loaded'}


def load_thresholds(drift_path: Path, command_path: Path):
    drift = json.loads(drift_path.read_text(encoding='utf-8'))
    command = json.loads(command_path.read_text(encoding='utf-8'))
    if drift.get('method', {}).get('evaluation_data_used') is not False:
        raise ValueError('State calibration not confirmed to exclude evaluation data')
    if command.get('evaluation_data_used') is not False:
        raise ValueError('Command calibration not confirmed to exclude evaluation data')
    thresholds = {}
    for key in ('off', 'unloaded', 'loaded'):
        item = drift['modes'][key]
        if item.get('status') != 'provisional_calibrated':
            thresholds[key] = None
        else:
            v = item.get('drift_long_dwell_threshold_s')
            thresholds[key] = float(v) if v is not None else None
    if command.get('status') != 'provisional_calibrated':
        thresholds['loaded_command'] = None
    else:
        v = command.get('long_command_threshold_s')
        thresholds['loaded_command'] = float(v) if v is not None else None
    for k, v in thresholds.items():
        if v is not None and (not np.isfinite(v) or v <= 0):
            raise ValueError(f'Invalid frozen threshold for {k}: {v}')
    return thresholds


def classifications(frame: pd.DataFrame):
    current = frame['Motor_current'].to_numpy(dtype=float)
    valve = frame['DV_eletric'].to_numpy(dtype=float)
    comp = frame['COMP'].to_numpy(dtype=float)
    lps = frame['LPS'].to_numpy(dtype=float)
    oil = frame['Oil_level'].to_numpy(dtype=float)
    p = frame['TP3'].to_numpy(dtype=float)
    valid = (np.isfinite(current) & np.isfinite(valve) & np.isfinite(comp)
             & np.isfinite(lps) & np.isfinite(oil) & np.isfinite(p)
             & np.isin(valve, [0, 1]) & np.isin(comp, [0, 1]))
    mode = np.zeros(len(frame), dtype=np.int8)
    mode[valid & (valve == 0) & (current >= -0.5) & (current < 1.5)] = 1
    mode[valid & (valve == 0) & (current >= 1.5) & (current < 5.5)] = 2
    mode[valid & (valve == 1) & (current >= 5.5) & (current < 8.5)] = 3
    # -1 = invalid control signal; never interpret as command=0
    command = np.where(valid, valve, -1).astype(np.int8)
    return mode, command, valid


@dataclass
class OpenRun:
    code: int
    start: pd.Timestamp
    end: pd.Timestamp
    length: int
    entered: bool
    lps_count: int
    low_tp3_count: int


class Tracker:
    def __init__(self, kind: str, thresholds: dict):
        self.kind = kind
        self.thresholds = thresholds
        self.open: OpenRun | None = None
        self.prev_t = None
        self.prev_code = None
        self.stats = Counter()
        self.alerts: list[dict] = []

    def _name(self, code):
        return MODE[code] if self.kind == 'mode' else 'loaded_command'

    def _eligible(self, code):
        return (code > 0) if self.kind == 'mode' else code == 1

    def _entered(self, code, prior, continuous):
        if not continuous:
            return False
        return (prior > 0 and prior != code) if self.kind == 'mode' else (prior == 0 and code == 1)

    def _completed(self, code, next_code, continuous):
        if not continuous:
            return False
        return (next_code > 0 and next_code != code) if self.kind == 'mode' else next_code == 0

    def _close(self, next_code=None, continuous=False):
        run = self.open
        if run is None:
            return
        name = self._name(run.code)
        if run.entered and self._completed(run.code, next_code, continuous):
            self.stats[f'{name}_completed'] += 1
            threshold = self.thresholds.get(name)
            if threshold is None:
                self.stats[f'{name}_uncalibrated_completed'] += 1
            elif run.length > threshold:
                self.stats[f'{name}_alerts'] += 1
                self.alerts.append({
                    'metric': name, 'start': run.start.isoformat(),
                    'end': run.end.isoformat(), 'duration_s': run.length,
                    'threshold_s': threshold,
                    'lps_active_readings': run.lps_count,
                    'tp3_below_7_readings': run.low_tp3_count,
                    'lps_overlap_pct': round(100 * run.lps_count / run.length, 3),
                    'interpretation': 'provisional_long_dwell_not_confirmed_failure',
                })
        else:
            self.stats[f'{name}_censored'] += 1
        self.open = None

    def feed_segment(self, code, start, end, size, lps_count, low_tp3_count):
        continuous = self.prev_t is not None and start - self.prev_t == pd.Timedelta(seconds=1)
        if self.prev_t is not None and not continuous:
            self.stats['time_gaps'] += 1
        if self.open is not None:
            if continuous and self.open.code == code:
                self.open.end = end
                self.open.length += size
                self.open.lps_count += lps_count
                self.open.low_tp3_count += low_tp3_count
            else:
                self._close(code, continuous)
        if self.open is None and self._eligible(code):
            self.open = OpenRun(code, start, end, size,
                                self._entered(code, self.prev_code, continuous),
                                lps_count, low_tp3_count)
        self.prev_t = end
        self.prev_code = code

    def finish(self):
        self._close()


def evaluate(data: Path, thresholds: dict, chunksize=150_000):
    if chunksize < 1:
        raise ValueError('chunksize must be positive')
    mode_tracker = Tracker('mode', thresholds)
    command_tracker = Tracker('command', thresholds)
    quality = Counter()
    previous_time = None
    for chunk in pd.read_csv(data, usecols=COLS, chunksize=chunksize):
        chunk['timestamp'] = pd.to_datetime(chunk['timestamp'], errors='raise')
        frame = chunk.loc[chunk['timestamp'] >= START]
        if frame.empty:
            continue
        time = frame['timestamp'].to_numpy(dtype='datetime64[ns]')
        if previous_time is not None and pd.Timestamp(time[0]) <= previous_time:
            raise ValueError('Duplicate or unordered timestamp across chunks')
        if len(time) > 1 and np.any(np.diff(time) <= np.timedelta64(0, 'ns')):
            raise ValueError('Duplicate or unordered timestamp within chunk')
        previous_time = pd.Timestamp(time[-1])
        mode, command, valid = classifications(frame)
        lps = frame['LPS'].to_numpy(dtype=float)
        oil = frame['Oil_level'].to_numpy(dtype=float)
        p = frame['TP3'].to_numpy(dtype=float)
        comp = frame['COMP'].to_numpy(dtype=float)
        valve = frame['DV_eletric'].to_numpy(dtype=float)
        quality['rows'] += len(frame)
        quality['invalid_sensor_rows'] += int(np.count_nonzero(~valid))
        quality['control_conflicts'] += int(np.count_nonzero(valid & (comp != 1 - valve)))
        quality['lps_active_rows'] += int(np.count_nonzero(lps == 1))
        quality['oil_active_rows'] += int(np.count_nonzero(oil == 1))
        quality['lps_tp3_disagreements'] += int(np.count_nonzero(valid & ((lps == 1) != (p < 7))))
        quality['unknown_mode_rows'] += int(np.count_nonzero(mode == 0))
        low_p = (p < 7).astype(np.int64)
        lps_active = (lps == 1).astype(np.int64)
        for codes, tracker in ((mode, mode_tracker), (command, command_tracker)):
            breaks = np.empty(len(codes), dtype=bool)
            breaks[0] = True
            if len(codes) > 1:
                breaks[1:] = (codes[1:] != codes[:-1]) | (np.diff(time) != np.timedelta64(1, 's'))
            starts = np.flatnonzero(breaks)
            ends = np.append(starts[1:], len(codes))
            cumulative_lps = np.concatenate(([0], np.cumsum(lps_active)))
            cumulative_low = np.concatenate(([0], np.cumsum(low_p)))
            for i, j in zip(starts, ends):
                tracker.feed_segment(int(codes[i]), pd.Timestamp(time[i]),
                    pd.Timestamp(time[j - 1]), int(j - i),
                    int(cumulative_lps[j] - cumulative_lps[i]),
                    int(cumulative_low[j] - cumulative_low[i]))
    mode_tracker.finish()
    command_tracker.finish()
    if quality['rows'] == 0:
        raise ValueError('No evaluation records on or after 2022-02-21')
    report = {
        'evaluation_start_inclusive': str(START),
        'thresholds_frozen_before_evaluation': thresholds,
        'metric_scope': 'Observed modes and loaded command; not independently verified failures',
        'quality': dict(quality),
        'mode_episodes': dict(mode_tracker.stats),
        'loaded_command_episodes': dict(command_tracker.stats),
        'alert_counts': {k: (mode_tracker.stats.get(f'{k}_alerts', 0)
                            if k != 'loaded_command' else command_tracker.stats.get('loaded_command_alerts', 0))
                         for k in ('off', 'unloaded', 'loaded', 'loaded_command')},
        'limitations': [
            'Complete dwell requires preceding and following observed state/command transitions; censored episodes excluded.',
            'Any timestamp gap breaks the episode; no duration is carried through missing time.',
            'Sensor observations are not independent ground-truth failure labels.',
            'Physical LOADED duration is not calibrated; command duration is a separate metric.',
            'Current mode definition uses fixed provisional thresholds; no evaluation-period tuning.',
        ],
    }
    return report, mode_tracker.alerts + command_tracker.alerts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=Path('data/dataset_train.csv'))
    ap.add_argument('--drift', type=Path, default=Path('output/student2/drift_calibration_pre_replay.json'))
    ap.add_argument('--command', type=Path, default=Path('output/student2/loaded_command_calibration.json'))
    ap.add_argument('--output', type=Path, default=Path('output/student2'))
    ap.add_argument('--chunksize', type=int, default=150_000)
    args = ap.parse_args(argv)
    for path in (args.data, args.drift, args.command):
        if not path.is_file():
            ap.error(f'Missing file: {path}')
    thresholds = load_thresholds(args.drift, args.command)
    report, alerts = evaluate(args.data, thresholds, args.chunksize)
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / 'heldout_evaluation.json'
    alerts_path = args.output / 'heldout_drift_alerts.csv'
    result_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    with alerts_path.open('w', newline='', encoding='utf-8') as f:
        cols = ['metric', 'start', 'end', 'duration_s', 'threshold_s',
                'lps_active_readings', 'tp3_below_7_readings',
                'lps_overlap_pct', 'interpretation']
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(alerts)
    print('\n=== HELD-OUT EVALUATION (FEB 21 ONWARD) ===')
    print('Evaluated rows:', report['quality']['rows'])
    print('Quality:', report['quality'])
    print('Mode episode counts:', report['mode_episodes'])
    print('Loaded-command episodes:', report['loaded_command_episodes'])
    print('Frozen thresholds:', thresholds)
    print('Alert counts:', report['alert_counts'])
    print('Alert records:', len(alerts))
    print('Saved:', result_path)
    print('Saved:', alerts_path)
    print('NOTE: alerts indicate unusually long observed dwell, not proven breakdowns.')


if __name__ == '__main__':
    main()
