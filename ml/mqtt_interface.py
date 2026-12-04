"""Publish saved-model anomaly results from replay snapshots over MQTT.

Local model states remain independent; agreement severity is separate and never
assigned to a component as its own score. The existing JSONL payload stays usable.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import paho.mqtt.client as mqtt

if __package__:
    from .config import ROOT, DEFAULT_MODELS_DIR, DECISION_THRESHOLD
    from .consensus import ConsensusStream
    from .utils import IncrementalRollingMeans, load_model_set
else:
    from config import ROOT, DEFAULT_MODELS_DIR, DECISION_THRESHOLD
    from consensus import ConsensusStream
    from utils import IncrementalRollingMeans, load_model_set
    sys.path.insert(0, str(ROOT))

from src import contract as c
from src.twin_adapter import normalize_snapshot

LOG = logging.getLogger('ml-mqtt')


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


class AnomalyStream:
    """Score chronological complete snapshots using saved artifacts, without fitting.

    Rolling means count observations, while consensus uses elapsed source time.
    Duplicate/late sequence numbers are ignored; missing sequence numbers restart
    warm-up. A new replay needs reset() (the MQTT worker resets on reconnection).
    """
    def __init__(self, models_dir=ROOT / DEFAULT_MODELS_DIR):
        models = load_model_set(models_dir)['models']
        if 'system' not in models:
            raise ValueError('Live consensus requires the system model')
        self.artifacts = {name: joblib.load(Path(models_dir) / f'{name}_isolation_forest.joblib')
                          for name in models}
        spec = {}
        raw = set()
        for artifact in self.artifacts.values():
            rolling = artifact.get('rolling_features', {})
            for name in artifact['feature_names']:
                if name in rolling:
                    definition = tuple(rolling[name])
                    if name in spec and spec[name] != definition:
                        raise ValueError(f'Conflicting rolling feature: {name}')
                    spec[name] = definition
                    raw.add(definition[0])
                else:
                    raw.add(name)
        if raw - set(c.CHANNELS):
            raise ValueError(f'Model features absent from snapshot contract: {sorted(raw - set(c.CHANNELS))}')
        self.rolling = IncrementalRollingMeans(spec)
        self.reset()

    def reset(self):
        self.rolling.reset()
        self.consensus = ConsensusStream()
        self.last_seq = self.last_timestamp = None

    def process(self, snapshot):
        timestamp, seq, _ = normalize_snapshot(snapshot)
        if self.last_seq is not None and seq <= self.last_seq:
            return None
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError('Sequence/time mismatch in ML stream')
        data = pd.DataFrame([snapshot['values']], dtype='float32')
        if not np.isfinite(data.to_numpy()).all():
            raise ValueError('Snapshot values must fit float32 model inputs')
        if self.last_seq is not None and seq != self.last_seq + 1:
            self.reset()
        prepared = self.rolling.update(data)
        predictions, flags = {}, {}
        for name, artifact in self.artifacts.items():
            features = prepared.loc[:, artifact['feature_names']]
            ready = features.notna().all(axis=1).iloc[0]
            if ready:
                score = float(artifact['model'].decision_function(features)[0])
                predictions[name] = {'decision_score': score, 'is_anomaly': score < DECISION_THRESHOLD}
                flags[name] = score < DECISION_THRESHOLD
            else:
                predictions[name] = None
                flags[name] = np.nan
        votes = pd.DataFrame([flags], index=pd.DatetimeIndex([snapshot['ts']], name='timestamp'))
        final = self.consensus.update(votes)
        payload = localization_payload(snapshot['ts'], predictions, final.iloc[-1] if len(final) else None)
        payload.update(seq=seq, source=c.SNAPSHOT_TOPIC)
        self.last_seq, self.last_timestamp = seq, timestamp
        return payload


class AnomalySubscriber:
    """Score and publish each snapshot directly in the MQTT callback."""
    def __init__(self, models_dir=ROOT / DEFAULT_MODELS_DIR):
        self.stream = AnomalyStream(models_dir)
        self.status = None
        self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id='metropt-ml-anomalies')
        self.client.on_connect = self.on_connect
        self.client.on_message = self.on_message

    def on_connect(self, client, userdata, flags, reason_code, properties):
        if reason_code.is_failure:
            LOG.error('MQTT connection refused: %s', reason_code)
            return
        self.stream.reset()
        client.subscribe([(c.SNAPSHOT_TOPIC, 0), (c.CLOCK_TOPIC, 1)])
        LOG.info('Subscribed to %s; publishing %s', c.SNAPSHOT_TOPIC, c.ML_ANOMALY_TOPIC)

    def on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode('utf-8'))
            if message.topic == c.CLOCK_TOPIC:
                status = payload.get('status')
                if (status == c.STATUS_WARMUP and self.status != c.STATUS_WARMUP
                        or self.status in (c.STATUS_FINISHED, c.STATUS_STOPPED) and status == c.STATUS_RUNNING):
                    self.stream.reset()
                self.status = status
            elif message.topic == c.SNAPSHOT_TOPIC:
                result = self.stream.process(payload)
                if result is not None:
                    client.publish(c.ML_ANOMALY_TOPIC, json.dumps(result, allow_nan=False), qos=1, retain=False)
        except (ValueError, KeyError, TypeError) as error:
            LOG.warning('Rejected message on %s: %s', message.topic, error)

    def run(self, host=c.MQTT_HOST, port=c.MQTT_PORT):
        self.client.connect(host, port, keepalive=60)
        try:
            self.client.loop_forever()
        finally:
            self.client.disconnect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir', type=Path, default=ROOT / DEFAULT_MODELS_DIR)
    parser.add_argument('--host', default=c.MQTT_HOST)
    parser.add_argument('--port', type=int, default=c.MQTT_PORT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    AnomalySubscriber(args.models_dir).run(args.host, args.port)


if __name__ == '__main__':
    main()
