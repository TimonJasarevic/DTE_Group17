"""Run saved Isolation Forest models on observations or historical CSV splits."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .config import DATE_SPLITS, TIMESTAMP_FORMAT, COMPONENT_MODELS, DECISION_THRESHOLD
    from .config import INFERENCE_SPLITS, PREDICTION_TIMESTAMP_FORMAT, PREDICTION_COLUMNS, DEFAULT_INFERENCE_SPLITS
    from .config import ROOT, DEFAULT_DATA_PATH, DEFAULT_RESULTS_ROOT, DEFAULT_MODELS_DIR, DEFAULT_MODEL_PATH, DEFAULT_COMPONENT_RESULTS_DIR, DEFAULT_CHUNKSIZE
    from .mqtt_interface import localization_payload
    from .evaluation import print_severity_evaluation, print_failure_metrics, events_for_split
    from .consensus import ConsensusStream, temporal_consensus, independent_severity, configuration
    from .utils import load_model_set, save_model_set, add_rolling_means
    from .data_extractor import iter_data
else:
    from config import DATE_SPLITS, TIMESTAMP_FORMAT, COMPONENT_MODELS, DECISION_THRESHOLD
    from config import INFERENCE_SPLITS, PREDICTION_TIMESTAMP_FORMAT, PREDICTION_COLUMNS, DEFAULT_INFERENCE_SPLITS
    from config import ROOT, DEFAULT_DATA_PATH, DEFAULT_RESULTS_ROOT, DEFAULT_MODELS_DIR, DEFAULT_MODEL_PATH, DEFAULT_COMPONENT_RESULTS_DIR, DEFAULT_CHUNKSIZE
    from mqtt_interface import localization_payload
    from evaluation import print_severity_evaluation, print_failure_metrics, events_for_split
    from consensus import ConsensusStream, temporal_consensus, independent_severity, configuration
    from utils import load_model_set, save_model_set, add_rolling_means
    from data_extractor import iter_data



class AnomalyDetector:
    """Load a trained model once and use its saved feature order."""

    def __init__(self, model_path: str | Path):
        artifact = joblib.load(model_path)
        self.model = artifact['model']
        self.feature_names = artifact['feature_names']
        self.rolling_features = artifact.get('rolling_features', {})
        self.raw_features = list(dict.fromkeys(
            self.rolling_features[name][0] if name in self.rolling_features else name
            for name in self.feature_names))
        self.history_rows = max((window - 1 for _, window in self.rolling_features.values()), default=0)

    def detect(self, data: pd.DataFrame) -> pd.DataFrame:
        """Score a chronological raw batch, omitting incomplete rolling windows.

        Each call has independent history; CSV scoring preserves history across chunks.
        """
        prepared = add_rolling_means(data, self.rolling_features)
        usable = prepared.loc[:, self.feature_names].notna().all(axis=1)
        prepared = prepared.loc[usable]
        scores = (self.model.decision_function(prepared.loc[:, self.feature_names])
                  if len(prepared) else np.array([], dtype=float))
        anomalies = scores < DECISION_THRESHOLD
        result = pd.DataFrame({
            'prediction': np.where(anomalies, -1, 1),
            'is_anomaly': anomalies,
            'decision_score': scores,
            'anomaly_score': -scores,
            'severity': independent_severity(anomalies),
        }, index=prepared.index)
        if 'timestamp' in data:
            result.insert(0, 'timestamp', prepared['timestamp'])
        return result

    def detect_csv_splits(
        self,
        data_path: str | Path = DEFAULT_DATA_PATH,
        output_dir: str | Path = DEFAULT_RESULTS_ROOT,
        chunksize: int = DEFAULT_CHUNKSIZE,
        *, splits: tuple[str, ...] | list[str] = DEFAULT_INFERENCE_SPLITS,
    ) -> dict[str, dict[str, int]]:
        """Score selected splits with the saved model; never refit it."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        summary = {}
        for split in splits:
            path = output / f'{split}_predictions.csv'
            pd.DataFrame(columns=PREDICTION_COLUMNS).to_csv(path, index=False)
            counts = {'rows': 0, 'anomalies': 0}
            history = None
            for chunk in iter_data(data_path, *INFERENCE_SPLITS[split], self.raw_features, chunksize):
                batch = pd.concat([history, chunk]) if history is not None else chunk
                result = self.detect(batch)
                if self.history_rows:
                    history = batch.tail(self.history_rows).copy()
                result.to_csv(path, mode='a', header=False, index=False, date_format=PREDICTION_TIMESTAMP_FORMAT)
                counts['rows'] += len(result)
                counts['anomalies'] += int(result['is_anomaly'].sum())
            summary[split] = counts
        return summary


def detect_all_csv_splits(models_dir, data_path, results_root, chunksize=DEFAULT_CHUNKSIZE,
                          splits=DEFAULT_INFERENCE_SPLITS, *, export_localization=False):
    """Score active models together and compute consensus on common scored rows."""
    manifest = load_model_set(models_dir)
    models = manifest['models']
    detectors = {name: AnomalyDetector(Path(models_dir) / f'{name}_isolation_forest.joblib')
                 for name in models}
    columns = list(dict.fromkeys(c for detector in detectors.values() for c in detector.raw_features))
    history_rows = max(detector.history_rows for detector in detectors.values())
    root = Path(results_root)
    summaries = {}
    for split in splits:
        paths = {name: root / name / f'{split}_predictions.csv' for name in models}
        final_path = root / 'consensus' / f'{split}_predictions.csv'
        for path in [*paths.values(), final_path]:
            path.parent.mkdir(parents=True, exist_ok=True)
        for path in paths.values():
            pd.DataFrame(columns=PREDICTION_COLUMNS).to_csv(path, index=False)
        empty_flags = pd.DataFrame(index=pd.DatetimeIndex([], name='timestamp'), columns=list(models), dtype=bool)
        temporal_consensus(empty_flags).to_csv(final_path)
        counts = {name: {'rows': 0, 'anomalies': 0} for name in [*models, 'consensus']}
        localization_path = root / 'localization' / f'{split}.jsonl'
        if export_localization:
            localization_path.parent.mkdir(parents=True, exist_ok=True)
            localization_path.write_text('')
        history = None
        consensus = ConsensusStream()
        for chunk in iter_data(data_path, *INFERENCE_SPLITS[split], columns, chunksize):
            batch = pd.concat([history, chunk]) if history is not None else chunk
            predictions = {}
            model_results = {}
            for name, detector in detectors.items():
                result = detector.detect(batch)
                # Shorter-window models may also score retained history. Emit new rows only.
                result = result.loc[result.index.isin(chunk.index)]
                result.to_csv(paths[name], mode='a', header=False, index=False, date_format=PREDICTION_TIMESTAMP_FORMAT)
                counts[name]['rows'] += len(result)
                counts[name]['anomalies'] += int(result.is_anomaly.sum())
                predictions[name] = result.is_anomaly
                model_results[name] = result
            flags = pd.concat(predictions, axis=1).sort_index()
            flags.index = pd.DatetimeIndex(chunk.loc[flags.index, 'timestamp'], name='timestamp')
            final = consensus.update(flags)
            final.to_csv(final_path, mode='a', header=False, date_format=PREDICTION_TIMESTAMP_FORMAT)
            if export_localization:
                records = {name: result.to_dict('index') for name, result in model_results.items()}
                consensus_records = final.to_dict('index')
                with localization_path.open('a') as stream:
                    for index, timestamp in chunk.timestamp.items():
                        payload = localization_payload(timestamp,
                            {name: rows.get(index) for name, rows in records.items()},
                            consensus_records.get(pd.Timestamp(timestamp)))
                        stream.write(json.dumps(payload, allow_nan=False, separators=(',', ':')) + '\n')
            counts['consensus']['rows'] += len(final)
            counts['consensus']['anomalies'] += int(final.final_anomaly.sum())
            if history_rows:
                history = batch.tail(history_rows).copy()
        save_model_set(root, models, manifest['excluded_features'], filename=f'{split}_models.json')
        (root / f'{split}_thresholds.json').write_text(json.dumps(configuration(), indent=2) + '\n')
        summaries[split] = counts
        for name, count in counts.items():
            print(f"{name}: {split}: {count['rows']:,} rows, {count['anomalies']:,} flagged", flush=True)
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=ROOT / DEFAULT_MODEL_PATH)
    parser.add_argument('--data', type=Path, default=ROOT / DEFAULT_DATA_PATH)
    parser.add_argument('--output-dir', type=Path, default=ROOT / DEFAULT_COMPONENT_RESULTS_DIR)
    parser.add_argument('--all-components', action='store_true', help='Run each component model and the system-wide model')
    parser.add_argument('--models-dir', type=Path, default=ROOT / DEFAULT_MODELS_DIR)
    parser.add_argument('--results-root', type=Path, default=ROOT / DEFAULT_RESULTS_ROOT)
    parser.add_argument('--chunksize', type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument('--splits', nargs='+', choices=INFERENCE_SPLITS,
                        default=list(DEFAULT_INFERENCE_SPLITS), help='Splits to score; dataset scores the entire CSV without date filtering')
    parser.add_argument('--export-localization', action='store_true', help='Write per-timestamp JSONL payloads for a future MQTT publisher')
    parser.add_argument('--plot', action='store_true', help='Save plots for the selected splits after detection')
    args = parser.parse_args()
    if args.export_localization and not args.all_components:
        parser.error('--export-localization requires --all-components')
    if args.plot and not args.all_components:
        parser.error('--plot requires --all-components to generate the consensus grid')
    if args.all_components:
        detect_all_csv_splits(args.models_dir, args.data, args.results_root, args.chunksize, args.splits,
                              export_localization=args.export_localization)
        for split in args.splits:
            print_severity_evaluation(args.results_root, split)
            if split in ('test', 'dataset'):
                print_failure_metrics(args.results_root / 'consensus' / f'{split}_predictions.csv',
                                      *events_for_split(split))
        if args.plot:
            if __package__:
                from .visualization import plot_component_grid
            else:
                from visualization import plot_component_grid
            for split in args.splits:
                plot_component_grid(args.results_root, args.results_root / f'{split}_components.png',
                                    split=split, show_all_failures=True)
        return
    runs = [(args.model, args.output_dir)]
    for model_path, output_dir in runs:
        detector = AnomalyDetector(model_path)
        summary = detector.detect_csv_splits(args.data, output_dir, args.chunksize, splits=args.splits)
        for split, counts in summary.items():
            start, end = INFERENCE_SPLITS[split]
            print(f"{model_path.stem}: {split} [{start}, {end}): {counts['rows']:,} rows, "
                  f"{counts['anomalies']:,} flagged; {output_dir / (split + '_predictions.csv')}", flush=True)


if __name__ == '__main__':
    main()
