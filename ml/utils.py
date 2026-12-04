"""Model-set manifests and trailing rolling means shared by training and inference."""
import json
from collections import deque
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .config import COMPONENT_MODELS, ROLLING_WINDOWS, ROLLING_SENSORS, DEFAULT_MODEL_SET_FILENAME
else:
    from config import COMPONENT_MODELS, ROLLING_WINDOWS, ROLLING_SENSORS, DEFAULT_MODEL_SET_FILENAME


def active_models(exclude_features=()):
    return {name: component for name, component in COMPONENT_MODELS.items()
            if not (name == 'air_dryer' and 'DV_pressure' in exclude_features)}


def save_model_set(directory, models, excluded_features=(), *, filename=DEFAULT_MODEL_SET_FILENAME):
    path = Path(directory) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'models': models, 'excluded_features': list(excluded_features)}, indent=2) + '\n')


def load_model_set(directory, *, filename=DEFAULT_MODEL_SET_FILENAME):
    path = Path(directory) / filename
    if path.exists():
        return json.loads(path.read_text())
    # Existing artifacts predate run manifests. Retraining records exclusions explicitly.
    return {'models': dict(COMPONENT_MODELS), 'excluded_features': []}


def rolling_feature_spec(columns, windows=ROLLING_WINDOWS):
    """Use canonical CSV names and only sensors present in this model's input."""
    return {f'{sensor}_mean_{window}': (sensor, window)
            for sensor in ROLLING_SENSORS if sensor in columns
            for window in windows}


def add_rolling_means(data: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Keep raw columns; full trailing windows include the current observation."""
    means = {name: data[sensor].rolling(window, min_periods=window).mean().astype('float32')
             for name, (sensor, window) in spec.items()}
    return pd.concat([data, pd.DataFrame(means, index=data.index)], axis=1)


class IncrementalRollingMeans:
    """Full trailing observation windows, retained across batches with bounded memory.

    Running sums use compensated float64 arithmetic; feature output stays float32
    like add_rolling_means. Missing/nonfinite readings keep a window unready until
    they leave it. Reset when a stream loses observations or starts a new replay.
    """
    def __init__(self, spec: dict):
        self.spec = dict(spec)
        if any(not isinstance(window, int) or window <= 0 for _, window in self.spec.values()):
            raise ValueError('Rolling windows must be positive observation counts')
        self.reset()

    def reset(self):
        self.buffers = {tuple(value): deque() for value in self.spec.values()}
        self.totals = dict.fromkeys(self.buffers, 0.0)
        self.corrections = dict.fromkeys(self.buffers, 0.0)
        self.counts = dict.fromkeys(self.buffers, 0)

    def update(self, data: pd.DataFrame) -> pd.DataFrame:
        # Check all columns before changing any history.
        values = {sensor: data[sensor].to_numpy(dtype='float64', na_value=np.nan)
                  for sensor, _ in self.buffers}
        means = {}
        for key, buffer in self.buffers.items():
            sensor, window = key
            output = np.full(len(data), np.nan, dtype='float32')
            for index, value in enumerate(values[sensor]):
                removed = buffer.popleft() if len(buffer) == window else np.nan
                buffer.append(value)
                for number, sign in ((removed, -1), (value, 1)):
                    if isfinite(number):
                        change = sign * number - self.corrections[key]
                        total = self.totals[key] + change
                        self.corrections[key] = (total - self.totals[key]) - change
                        self.totals[key] = total
                        self.counts[key] += sign
                if self.counts[key] == window:
                    output[index] = self.totals[key] / window
            means[key] = output
        return pd.concat([data, pd.DataFrame({name: means[tuple(key)] for name, key in self.spec.items()},
                                            index=data.index)], axis=1)
