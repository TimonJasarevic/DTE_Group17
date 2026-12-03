"""Static configuration shared by training, inference, evaluation and plotting."""
from pathlib import Path

from rdflib import Namespace

DATE_SPLITS = {
    'train': ('2022-01-01', '2022-02-01'),
    'validation': ('2022-02-01', '2022-02-21'),
    'test': ('2022-02-21', '2022-07-01'),
}

COMPONENT_MODELS = {
    'pneumatic_panel': 'PneumaticPanel_1',
    'air_dryer': 'AirDryer_1',
    'compressor': 'Compressor_1',
    'system': 'System-wide',
}

TIMESTAMP_FORMAT = '%Y-%m-%d %H:%M:%S'
TIMESTAMP_PARSE_FORMAT = 'ISO8601'

INFERENCE_SPLITS = {**DATE_SPLITS, 'dataset': (None, None)}
PREDICTION_TIMESTAMP_FORMAT = TIMESTAMP_FORMAT + '.%f'
PREDICTION_COLUMNS = ['timestamp', 'prediction', 'is_anomaly', 'decision_score', 'anomaly_score', 'severity']

METRO = Namespace('https://example.org/metropt/')
COLUMN_ALIASES = (
    ('TP24', 'TP2'), ('TP34', 'TP3'), ('H14', 'H1'),
    ('Oil_Temperature', 'Oil_temperature'), ('Motor_Current', 'Motor_current'),
    ('DV_electric', 'DV_eletric'), ('TOWERS', 'Towers'), ('Oil_Level', 'Oil_level'),
)

ROLLING_WINDOWS = (60, 300, 1800)
ROLLING_SENSORS = (
    'TP2', 'TP3', 'H1', 'DV_pressure', 'Reservoirs', 'Oil_temperature',
    'Motor_current', 'Flowmeter', 'DV_eletric', 'COMP', 'LPS',
)

ISOLATION_FOREST_PARAMS = {
    'n_estimators': 200, 'max_samples': 1024, 'contamination': 'auto', 'random_state': 42, 'n_jobs': -1,
}

DECISION_THRESHOLD = -0.2  # Isolation Forest decision score: lower is more anomalous
CONSENSUS_WINDOW = '15min'
RATE_THRESHOLD = 0.05
SEVERITY_THRESHOLDS = {'Weak': 1, 'Medium': 2, 'Critical': 3}
SEVERITY_COLORS = {'Normal': '#6b8e73', 'Weak': '#d6a52a', 'Medium': '#e47a28', 'Critical': '#c43b3b'}

FAILURE_WINDOWS = {
    1: ('2022-02-28 21:53', '2022-03-01 02:00', 'Air leak — Downstream pneumatic system'),
    2: ('2022-03-24 14:54:00', '2022-03-24 15:24:00', 'Air leak — Air dryer'),
    3: ('2022-05-30 12:00', '2022-06-02 06:18', 'Oil leak — Compressor'),
}
FAILURE_WINDOWS_V2 = {
    1: ('2022-06-04 10:19:24.300', '2022-06-04 14:22:39.188', 'Air leak'),
    2: ('2022-07-11 10:10:18.948', '2022-07-14 10:22:08.046', 'Oil leak'),
}
# Exact CSV transitions, checked against the minute-resolution times supplied
# from Jakobs et al. (2026), DOI: 10.1007/s41060-026-01039-3.
# Keep a reported but unverified time separate from an observed transition.
LPS_REFERENCES = {
    1: ('2022-02-28 22:50:43', 'Verified CSV activation; study reports 22:50'),
    2: (None, 'No LPS activation in the corrected documented interval'),
    3: ('2022-06-02 06:18:33', 'Verified CSV activation; study reports 06:18 (33 seconds after documented end)'),
}
LPS_REFERENCES_V2 = {
    1: ('2022-06-04 11:26:01.422', 'Verified CSV activation; study reports 11:26'),
    2: ('2022-07-13 19:43:52.593', 'Verified CSV activation; study reports 19:43'),
}

FAILURE_EPISODE_GAP = '1min'
EARLY_WARNING_MINUTES = 120

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = 'data/dataset_train.csv'
DEFAULT_ONTOLOGY_PATH = 'data/apu.ttl'
DEFAULT_MODELS_DIR = 'ml/models'
DEFAULT_RESULTS_ROOT = 'ml/results'
DEFAULT_MODEL_PATH = DEFAULT_MODELS_DIR + '/compressor_isolation_forest.joblib'
DEFAULT_COMPONENT_RESULTS_DIR = DEFAULT_RESULTS_ROOT + '/compressor'
DEFAULT_MODEL_SET_FILENAME = 'model_set.json'
DEFAULT_CHUNKSIZE = 150_000
DEFAULT_INFERENCE_SPLITS = ('validation', 'test')
DEFAULT_PLOT_FREQUENCY = 'h'
DEFAULT_PLOT_SPLIT = 'all'
DEFAULT_CONTEXT_HOURS = 2
DEFAULT_BIN_MINUTES = 1
