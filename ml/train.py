"""Train January-only Isolation Forests for the three fault-associated components and the whole system."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

if __package__:
    from .data_extractor import DATE_SPLITS, COMPONENT_MODELS, DataExtractor, load_data, read_csv_columns
    from .ontology_loader import OntologyLoader, Topology
else:
    from data_extractor import DATE_SPLITS, COMPONENT_MODELS, DataExtractor, load_data, read_csv_columns
    from ontology_loader import OntologyLoader, Topology



def train_isolation_forest(X_train: pd.DataFrame) -> tuple[IsolationForest, list[str]]:
    """Remove constant columns and fit without changing the input frame."""
    features = X_train.columns[X_train.nunique() > 1].tolist()
    if not features:
        raise ValueError('No variable features remain after excluding constants')
    model = IsolationForest(n_estimators=200, max_samples=1024, contamination='auto', random_state=42, n_jobs=-1)
    model.fit(X_train.loc[:, features])
    return model, features


def train_models(
    data: pd.DataFrame, topology: Topology, output_dir: str | Path, *,
    exclude_features: tuple[str, ...] | list[str] = (),
) -> dict[str, Path]:
    """Train the affected components and all non-GPS measurements on January only."""
    extractor = DataExtractor(data, topology)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for label, component in COMPONENT_MODELS.items():
        training = (extractor.get_all_data('train') if label == 'system'
                    else extractor.get_component_data(component, 'train'))
        training = training.drop(columns=list(exclude_features), errors='ignore')
        model, names = train_isolation_forest(training)
        artifact = {
            'model': model, 'feature_names': names,
            'training_period': {'start': DATE_SPLITS['train'][0], 'end': DATE_SPLITS['train'][1], 'end_exclusive': True},
            'component_identifier': component,
            'ontology': {'sha256': topology.ontology_sha256},
        }
        path = output / f'{label}_isolation_forest.joblib'
        joblib.dump(artifact, path)
        paths[label] = path
        print(f'{label}: {len(training):,} January rows; features={names}; saved {path}', flush=True)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--data', type=Path, default=root / 'data/dataset_train.csv')
    parser.add_argument('--ontology', type=Path, default=root / 'data/apu.ttl')
    parser.add_argument('--output-dir', type=Path, default=root / 'ml/models')
    parser.add_argument('--chunksize', type=int, default=150_000)
    parser.add_argument('--exclude-features', nargs='+', default=[], metavar='CSV_COLUMN',
                        help='Exclude these canonical CSV features from every model (e.g. DV_pressure)')
    args = parser.parse_args()
    columns = read_csv_columns(args.data)
    topology = OntologyLoader.load(args.ontology, columns)
    print('Direct component mappings (CSV names):', dict(topology.components), flush=True)
    print('Scanning CSV; retaining January measurements only...', flush=True)
    columns = [c for c in columns if c != 'timestamp' and c not in topology.gps_columns]
    data = load_data(args.data, *DATE_SPLITS['train'], columns, args.chunksize)
    train_models(data, topology, args.output_dir, exclude_features=args.exclude_features)


if __name__ == '__main__':
    main()
