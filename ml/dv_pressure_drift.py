"""Replay-time DV_pressure mean-shift monitoring, conditioned on DV_eletric.

This is univariate, operating-command-adjusted data drift, NOT model-performance
or concept drift. Uses a frozen pre-replay calibration file. No online fitting.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta
from math import isfinite
from typing import Mapping


class DVPressureDriftMonitor:
    def __init__(self, calibration: Mapping, *, window_seconds: int | None = None):
        if calibration.get('metric') != 'dv_pressure_command_adjusted_mean_shift':
            raise ValueError('Wrong DV_pressure drift calibration format')
        if calibration.get('evaluation_data_used') is not False:
            raise ValueError('Calibration must exclude replay/test data')
        self.window = int(window_seconds or calibration['window_seconds'])
        self.step = int(calibration.get('evaluation_stride_seconds', 60))
        self.threshold = float(calibration['threshold_abs_adjusted_mean_bar'])
        self.means = {int(k): float(v) for k, v in calibration['reference_mean_by_command_bar'].items()}
        if self.window < 2 or self.step < 1 or self.threshold <= 0 or not isfinite(self.threshold) or set(self.means) != {0, 1}:
            raise ValueError('Invalid calibration parameters')
        self.consecutive_required = int(calibration.get('consecutive_windows_required', 2))
        if self.consecutive_required < 1:
            raise ValueError('Invalid consecutive_windows_required')
        self.sustained = DVPressureDriftMonitor(calibration['sustained']) if 'sustained' in calibration else None
        self.samples = deque(maxlen=self.window)
        self.last_ts: datetime | None = None
        self.last_seq: int | None = None
        self.last_check: datetime | None = None
        self.exceedances = 0

    def reset(self):
        if self.sustained is not None:
            self.sustained.reset()
        self.samples.clear()
        self.last_check = None
        self.exceedances = 0

    def update(self, ts: datetime, seq: int, pressure: float, command: int) -> dict:
        if not isinstance(ts, datetime):
            raise ValueError('timestamp must be a datetime')
        if type(seq) is not int or type(command) is not int or command not in (0, 1):
            raise ValueError('Bad sequence or DV_eletric command')
        if isinstance(pressure, bool) or not isinstance(pressure, (int,float)) or not isfinite(pressure):
            raise ValueError('Invalid DV_pressure')
        if self.last_ts is not None and (ts <= self.last_ts or seq <= self.last_seq):
            raise ValueError('Out-of-order/duplicate replay message')
        gap = self.last_ts is not None and (ts-self.last_ts) != timedelta(seconds=1)
        if gap:
            self.reset()
        self.last_ts, self.last_seq = ts, seq
        sustained = self.sustained.update(ts, seq, pressure, command) if self.sustained is not None else None
        residual = float(pressure)-self.means[command]
        self.samples.append((float(pressure), residual, command))
        result = {
            'feature':'DV_pressure', 'metric':'command_adjusted_rolling_mean_shift',
            'status':'warming_up', 'ts':ts.isoformat(), 'seq':seq,
            'window_seconds':self.window, 'samples':len(self.samples),
            'threshold_abs_adjusted_mean_bar':self.threshold,
            'drift_detected':False, 'reset_after_gap':gap,
            'triggered_checks':[],
            'sustained':{key:sustained[key] for key in (
                'status', 'window_seconds', 'threshold_abs_adjusted_mean_bar',
                'rolling_adjusted_mean_bar', 'drift_detected')} if sustained is not None else None,
            'reference_mean_by_command_bar':self.means,
            'rolling_raw_mean_bar':None, 'expected_mean_for_command_mix_bar':None,
            'rolling_adjusted_mean_bar':None, 'consecutive_exceedances':self.exceedances,
            'limitation':'Mean-shift indicator, not a confirmed fault or direct proof of Isolation Forest degradation',
        }
        if len(self.samples) < self.window:
            return result
        if self.last_check is not None and (ts-self.last_check).total_seconds() < self.step:
            result['status']='between_checks'
            return result
        self.last_check = ts
        n=len(self.samples)
        raw=sum(x[0] for x in self.samples)/n
        adj=sum(x[1] for x in self.samples)/n
        expected=raw-adj
        self.exceedances = self.exceedances+1 if abs(adj)>self.threshold else 0
        result.update(status='evaluated',rolling_raw_mean_bar=round(raw,6),
                      expected_mean_for_command_mix_bar=round(expected,6),
                      rolling_adjusted_mean_bar=round(adj,6),
                      consecutive_exceedances=self.exceedances,
                      drift_detected=self.exceedances>=self.consecutive_required)
        if result['drift_detected']:
            result['triggered_checks'].append('short')
        if sustained is not None and sustained['drift_detected']:
            result['triggered_checks'].append('sustained')
            result['drift_detected'] = True
        return result
