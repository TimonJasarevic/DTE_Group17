"""Model-set manifests and trailing rolling means shared by training and inference."""
import json
from pathlib import Path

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
