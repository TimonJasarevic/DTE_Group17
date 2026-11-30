"""Run saved Isolation Forest models on observations or historical CSV splits."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

if __package__:
    from .data_extractor import DATE_SPLITS, TIMESTAMP_FORMAT, COMPONENT_MODELS, iter_data
else:
    from data_extractor import DATE_SPLITS, TIMESTAMP_FORMAT, COMPONENT_MODELS, iter_data


class AnomalyDetector:
    """Load a trained model once and use its saved feature order."""

    def __init__(self, model_path: str | Path):
        artifact = joblib.load(model_path)
        self.model = artifact['model']
        self.feature_names = artifact['feature_names']

    def detect(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return predictions and decision scores without changing the input."""
        scores = self.model.decision_function(data.loc[:, self.feature_names])
        anomalies = scores < -0.2
        result = pd.DataFrame({
            'prediction': np.where(anomalies, -1, 1),
            'is_anomaly': anomalies,
            'decision_score': scores,
        }, index=data.index)
        if 'timestamp' in data:
            result.insert(0, 'timestamp', data['timestamp'])
        return result

    def detect_csv_splits(
        self,
        data_path: str | Path = 'data/dataset_train.csv',
        output_dir: str | Path = 'ml/results',
        chunksize: int = 150_000,
        *, splits: tuple[str, ...] | list[str] = ('validation', 'test'),
    ) -> dict[str, dict[str, int]]:
        """Score selected splits with the saved model; never refit it."""
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        summary = {}
        for split in splits:
            path = output / f'{split}_predictions.csv'
            pd.DataFrame(columns=['timestamp', 'prediction', 'is_anomaly', 'decision_score']).to_csv(path, index=False)
            counts = {'rows': 0, 'anomalies': 0}
            for chunk in iter_data(data_path, *DATE_SPLITS[split], self.feature_names, chunksize):
                result = self.detect(chunk)
                result.to_csv(path, mode='a', header=False, index=False, date_format=TIMESTAMP_FORMAT)
                counts['rows'] += len(result)
                counts['anomalies'] += int(result['is_anomaly'].sum())
            summary[split] = counts
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    directory = Path(__file__).resolve().parent
    parser.add_argument('--model', type=Path, default=directory / 'models/compressor_isolation_forest.joblib')
    parser.add_argument('--data', type=Path, default=directory.parent / 'data/dataset_train.csv')
    parser.add_argument('--output-dir', type=Path, default=directory / 'results/compressor')
    parser.add_argument('--all-components', action='store_true', help='Run each component model and the system-wide model')
    parser.add_argument('--models-dir', type=Path, default=directory / 'models')
    parser.add_argument('--results-root', type=Path, default=directory / 'results')
    parser.add_argument('--chunksize', type=int, default=150_000)
    parser.add_argument('--splits', nargs='+', choices=DATE_SPLITS,
                        default=['validation', 'test'], help='Splits to score (default: validation test)')
    parser.add_argument('--plot', action='store_true', help='Save plots for the selected splits after detection')
    args = parser.parse_args()
    runs = ([(args.models_dir / f'{name}_isolation_forest.joblib', args.results_root / name)
             for name in COMPONENT_MODELS] if args.all_components else [(args.model, args.output_dir)])
    for model_path, output_dir in runs:
        detector = AnomalyDetector(model_path)
        summary = detector.detect_csv_splits(args.data, output_dir, args.chunksize, splits=args.splits)
        for split, counts in summary.items():
            start, end = DATE_SPLITS[split]
            print(f"{model_path.stem}: {split} [{start}, {end}): {counts['rows']:,} rows, "
                  f"{counts['anomalies']:,} flagged; {output_dir / (split + '_predictions.csv')}", flush=True)
        if args.plot:
            if __package__:
                from .visualization import plot_predictions
            else:
                from visualization import plot_predictions

            for split, counts in summary.items():
                if counts['rows']:
                    path = plot_predictions(output_dir / f'{split}_predictions.csv',
                                            output_dir / f'{split}_anomalies.png')
                    print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
