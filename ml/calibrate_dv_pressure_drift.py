"""Calibrate DV_pressure mean-shift detector from Jan train + Feb 1-20 validation.

Reads raw MetroPT CSV in chunks. No held-out observations are used.
Uses 10-minute uninterrupted windows, adjusts for DV_eletric command mix, and
calibrates threshold with the absolute validation-window residual means (p99).
"""
from __future__ import annotations
import argparse
from contextlib import closing
import json
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

TRAIN_END = pd.Timestamp('2022-02-01')
VALID_END = pd.Timestamp('2022-02-21')


def records(path, chunksize=150_000):
    previous=None
    with pd.read_csv(path, usecols=['timestamp','DV_pressure','DV_eletric'], chunksize=chunksize) as reader:
        for chunk in reader:
            t=pd.to_datetime(chunk['timestamp'], errors='raise')
            if t.isna().any() or (len(t)>1 and not t.is_monotonic_increasing):
                raise ValueError('Invalid/out-of-order timestamps')
            for ts,p,d in zip(t,chunk['DV_pressure'],chunk['DV_eletric']):
                if previous is not None and ts<=previous:
                    raise ValueError('Duplicate/nonincreasing timestamps')
                previous=ts
                if ts>=VALID_END:
                    return
                if not np.isfinite(p) or d not in (0,1):
                    yield ts,None,None
                else:
                    yield ts,float(p),int(d)


def calibrate(csv_path, window=600, min_windows=20, chunksize=150_000, sustained_window=3600):
    sums={0:0.,1:0.}; counts={0:0,1:0}
    with closing(records(csv_path,chunksize)) as stream:
        for ts,p,d in stream:
            if ts>=TRAIN_END:
                break
            if p is not None:
                sums[d]+=p; counts[d]+=1
    if min(counts.values())==0:
        raise ValueError('Training period lacks valid examples of both command values')
    means={k:sums[k]/counts[k] for k in (0,1)}
    last=None; bucket=[]; validation_windows=[]
    with closing(records(csv_path,chunksize)) as stream:
        for ts,p,d in stream:
            if ts<TRAIN_END:
                continue
            contiguous= last is not None and (ts-last)==timedelta(seconds=1)
            if not contiguous or p is None:
                bucket=[]
            last=ts
            if p is None:
                continue
            bucket.append(p-means[d])
            if len(bucket)==window:
                validation_windows.append(sum(bucket)/window)
                bucket=[]  # Non-overlapping windows reduce correlated calibration examples.
    if len(validation_windows)<min_windows:
        raise ValueError(f'Only {len(validation_windows)} valid validation windows; need {min_windows}')
    threshold=float(np.quantile(np.abs(validation_windows),0.99))
    if threshold <= 0 or not np.isfinite(threshold):
        raise ValueError('Invalid threshold from validation data')
    config = {
        'metric':'dv_pressure_command_adjusted_mean_shift',
        'feature':'DV_pressure','conditioning_feature':'DV_eletric',
        'training_period':{'start':'2022-01-01','end_exclusive':'2022-02-01'},
        'calibration_period':{'start':'2022-02-01','end_exclusive':'2022-02-21'},
        'evaluation_data_used':False,
        'window_seconds':window,'evaluation_stride_seconds':60,
        'consecutive_windows_required':2,
        'reference_mean_by_command_bar':{str(k):means[k] for k in (0,1)},
        'reference_counts_by_command':{str(k):counts[k] for k in (0,1)},
        'validation_complete_windows':len(validation_windows),
        'validation_abs_adjusted_mean_p99_bar':threshold,
        'threshold_abs_adjusted_mean_bar':threshold,
        'method':f'January conditional mean; 99th percentile absolute {window}-second nonoverlapping validation window residual means; reset after data gaps',
        'limitation':'Univariate covariate drift only; reference is not independently verified healthy, and threshold is not a failure boundary',
    }

    if sustained_window is not None:
        config['sustained'] = calibrate(csv_path, sustained_window, min_windows, chunksize, sustained_window=None)
    return config


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',type=Path,default=Path('data/dataset_train.csv'))
    ap.add_argument('--out',type=Path,default=Path('config/data_drift/dv_pressure_baseline.json'))
    ap.add_argument('--window-seconds',type=int,default=600)
    args=ap.parse_args()
    if args.window_seconds<2:
        ap.error('--window-seconds must be >= 2')
    config=calibrate(args.data,args.window_seconds)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(config,indent=2),encoding='utf-8')
    print('Saved',args.out)
    print('Validation windows:',config['validation_complete_windows'])
    print('Threshold (bar):',config['threshold_abs_adjusted_mean_bar'])
    print('Reference means:',config['reference_mean_by_command_bar'])

if __name__=='__main__':
    main()
