"""Train Isolation Forests for the three fault-associated components and the whole system."""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest

if __package__:
    from .config import DATE_SPLITS, COMPONENT_MODELS, ROLLING_WINDOWS, ISOLATION_FOREST_PARAMS
    from .config import ROOT, DEFAULT_DATA_PATH, DEFAULT_ONTOLOGY_PATH, DEFAULT_MODELS_DIR, DEFAULT_CHUNKSIZE
    from .data_extractor import DataExtractor, load_data, read_csv_columns
    from .utils import active_models, save_model_set, add_rolling_means, rolling_feature_spec
    from .ontology_loader import OntologyLoader, Topology
else:
    from config import DATE_SPLITS, COMPONENT_MODELS, ROLLING_WINDOWS, ISOLATION_FOREST_PARAMS
    from config import ROOT, DEFAULT_DATA_PATH, DEFAULT_ONTOLOGY_PATH, DEFAULT_MODELS_DIR, DEFAULT_CHUNKSIZE
    from data_extractor import DataExtractor, load_data, read_csv_columns
    from utils import active_models, save_model_set, add_rolling_means, rolling_feature_spec
    from ontology_loader import OntologyLoader, Topology



def train_isolation_forest(X_train: pd.DataFrame) -> tuple[IsolationForest, list[str]]:
    """Remove constant columns and fit without changing the input frame."""
    features = X_train.columns[X_train.nunique() > 1].tolist()
    if not features:
        raise ValueError('No variable features remain after excluding constants')
    model = IsolationForest(**ISOLATION_FOREST_PARAMS)
    model.fit(X_train.loc[:, features])
    return model, features


def train_models(
    data: pd.DataFrame, topology: Topology, output_dir: str | Path, *,
    exclude_features: tuple[str, ...] | list[str] = (),
    rolling_windows: tuple[int, ...] = ROLLING_WINDOWS,
) -> dict[str, Path]:
    """Train the affected components and all non-GPS measurements on the configured training period."""
    extractor = DataExtractor(data, topology)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    models = active_models(exclude_features)
    for label, component in models.items():
        training = (extractor.get_all_data('train') if label == 'system'
                    else extractor.get_component_data(component, 'train'))
        training = training.drop(columns=list(exclude_features), errors='ignore')
        rolling_features = rolling_feature_spec(training.columns, rolling_windows)
        training = add_rolling_means(training, rolling_features).dropna()
        model, names = train_isolation_forest(training)
        artifact = {
            'model': model, 'feature_names': names,
            'rolling_features': {name: spec for name, spec in rolling_features.items() if name in names},
            'training_period': {'start': DATE_SPLITS['train'][0], 'end': DATE_SPLITS['train'][1], 'end_exclusive': True},
            'component_identifier': component,
            'ontology': {'sha256': topology.ontology_sha256},
        }
        path = output / f'{label}_isolation_forest.joblib'
        joblib.dump(artifact, path)
        paths[label] = path
        print(f'{label}: {len(training):,} training rows; features={names}; saved {path}', flush=True)
    save_model_set(output, models, exclude_features)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / DEFAULT_DATA_PATH)
    parser.add_argument('--ontology', type=Path, default=ROOT / DEFAULT_ONTOLOGY_PATH)
    parser.add_argument('--output-dir', type=Path, default=ROOT / DEFAULT_MODELS_DIR)
    parser.add_argument('--chunksize', type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument('--exclude-features', nargs='+', default=[], metavar='CSV_COLUMN',
                        help='Exclude these canonical CSV features from every model (e.g. DV_pressure)')
    args = parser.parse_args()
    columns = read_csv_columns(args.data)
    topology = OntologyLoader.load(args.ontology, columns)
    print('Direct component mappings (CSV names):', dict(topology.components), flush=True)
    print(f"Scanning CSV; retaining training period [{DATE_SPLITS['train'][0]}, {DATE_SPLITS['train'][1]})...", flush=True)
    columns = [c for c in columns if c != 'timestamp' and c not in topology.gps_columns]
    data = load_data(args.data, *DATE_SPLITS['train'], columns, args.chunksize)
    train_models(data, topology, args.output_dir, exclude_features=args.exclude_features)


if __name__ == '__main__':
    main()