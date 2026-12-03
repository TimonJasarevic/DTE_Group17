"""Temporal model votes, agreement severity, and system-gated final decisions."""
import numpy as np
import pandas as pd

if __package__:
    from .config import CONSENSUS_WINDOW, RATE_THRESHOLD, SEVERITY_THRESHOLDS, DECISION_THRESHOLD
else:
    from config import CONSENSUS_WINDOW, RATE_THRESHOLD, SEVERITY_THRESHOLDS, DECISION_THRESHOLD

WINDOW = pd.Timedelta(CONSENSUS_WINDOW)


def temporal_consensus(flags: pd.DataFrame) -> pd.DataFrame:
    """Flags have a chronological DatetimeIndex and one column per active model.

    Rates use (timestamp - WINDOW, timestamp], including available history
    from the beginning of each split.
    """
    rates = flags.rolling(WINDOW, min_periods=1, closed='right').mean()
    # Keep each model's earlier observations in its own rate, but never treat
    # a missing current prediction as a normal vote.
    complete = flags.notna().all(axis=1)
    flags = flags.loc[complete].astype(bool)
    rates = rates.loc[complete]
    abnormal = rates > RATE_THRESHOLD
    components = abnormal.drop(columns='system').sum(axis=1)
    system = abnormal['system']
    result = pd.concat([flags.add_suffix('_anomaly'), rates.add_suffix('_rate'),
                        abnormal.add_suffix('_abnormal')], axis=1)
    result['component_count'] = components
    result['consensus_score'] = components + system.astype(int)
    result['severity'] = consensus_severity(result['consensus_score'])
    result['final_anomaly'] = system & (components >= 1)
    result['status'] = np.select([
        (components == 0) & system, (components == 1) & ~system,
        (components == 1) & system, (components >= 2) & ~system,
        (components == 2) & system, (components >= 3) & system,
    ], ['Possible system-level anomaly', 'Component warning', 'Corroborated anomaly',
        'Multi-component anomaly', 'High-confidence anomaly', 'High-confidence system anomaly'], default='Normal')
    result.index.name = 'timestamp'
    return result


class ConsensusStream:
    """Retain only the configured time window; use a fresh instance for each split."""
    def __init__(self):
        self.history = None

    def update(self, flags: pd.DataFrame) -> pd.DataFrame:
        if flags.empty:
            return temporal_consensus(flags)
        batch = pd.concat([self.history, flags]) if self.history is not None else flags
        result = temporal_consensus(batch)
        count = int(flags.notna().all(axis=1).sum())
        result = result.iloc[-count:] if count else result.iloc[:0]
        self.history = batch.loc[batch.index > batch.index[-1] - WINDOW].copy()
        return result


def consensus_severity(scores):
    """Severity of agreement across models; includes count 4 in Critical."""
    values = np.asarray(scores)
    return np.select([values >= SEVERITY_THRESHOLDS[level] for level in ('Critical', 'Medium', 'Weak')],
                     ['Critical', 'Medium', 'Weak'], default='Normal')


def independent_severity(flags):
    """One model supplies one vote: Normal or Weak, never collective severity."""
    return np.where(np.asarray(flags, dtype=bool), 'Weak', 'Normal')


def configuration():
    return {'decision_threshold': DECISION_THRESHOLD, 'decision_comparison': '<',
            'consensus_window': CONSENSUS_WINDOW, 'rate_threshold': RATE_THRESHOLD,
            'rate_comparison': '>', 'severity_thresholds': SEVERITY_THRESHOLDS,
            'severity_comparison': '>=', 'model_anomaly_score': '-decision_score',
            'final_rule': 'system_abnormal and component_count >= 1'}
