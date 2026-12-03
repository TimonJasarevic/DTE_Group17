"""JSON-safe per-observation output contract, ready for a future MQTT publisher.

No network publishing happens here. Local model states are independent; agreement
severity is separate and never assigned to a component as its own score.
"""
import pandas as pd


def localization_payload(timestamp, predictions, consensus=None):
    models = {}
    for name, row in predictions.items():
        ready = row is not None and pd.notna(row.get('decision_score'))
        flag = bool(row['is_anomaly']) if ready else None
        rate = consensus.get(f'{name}_rate') if consensus is not None else None
        abnormal = consensus.get(f'{name}_abnormal') if consensus is not None else None
        models[name] = {
            'ready': ready,
            'decision_score': float(row['decision_score']) if ready else None,
            'anomaly_score': -float(row['decision_score']) if ready else None,
            'is_anomaly': flag,
            'severity': ('Weak' if flag else 'Normal') if ready else None,
            'rolling_anomaly_rate': float(rate) if rate is not None and pd.notna(rate) else None,
            'rolling_is_anomaly': bool(abnormal) if abnormal is not None and pd.notna(abnormal) else None,
        }
    return {
        'schema_version': 1, 'timestamp': pd.Timestamp(timestamp).isoformat(),
        'models': models,
        'consensus': {'ready': consensus is not None,
                      'score': int(consensus['consensus_score']) if consensus is not None else None,
                      'severity': str(consensus['severity']) if consensus is not None else None,
                      'final_anomaly': bool(consensus['final_anomaly']) if consensus is not None else None},
    }
