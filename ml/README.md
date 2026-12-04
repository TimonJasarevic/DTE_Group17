# MetroPT machine learning

The modules separate ontology mappings, historical data access, feature
engineering, training, inference, temporal consensus, and visualization. They assume a valid, chronological MetroPT CSV with
numeric, nonmissing measurements and a valid known RDF schema. Missing/ambiguous ontology mappings still raise clear errors. Historical batch detection relies on pandas/scikit-learn for input compatibility;
the live MQTT worker additionally validates complete finite snapshots and sequence/timestamp ordering.

## Module structure

| Module | Responsibility |
|---|---|
| `config.py` | Static configuration: date splits, mappings, timestamp formats, rolling sensors/windows, model parameters, thresholds, colors, paths, chunk sizes, and failure/LPS definitions |
| `ontology_loader.py` | Read and validate ontology mappings |
| `data_extractor.py` | Timestamp parsing, CSV loading, and split/component selection |
| `utils.py` | Batch/incremental rolling feature generation and model-set manifests |
| `train.py` | Train and save Isolation Forest artifacts |
| `anomaly_detector.py` | Load saved models and score observations or historical CSV splits |
| `consensus.py` | Temporal consensus, severity classification, and scoring configuration export |
| `evaluation.py` | Failure selection, detection timing, severity, and outside-failure alarm evaluation |
| `mqtt_interface.py` | Localization payloads, incremental snapshot scoring, and MQTT anomaly publishing |
| `visualization.py` | Plot saved predictions |
| `calibrate_dv_pressure_drift.py` | Calibrate short and sustained drift thresholds from January/February |
| `dv_pressure_drift.py` | Command-adjusted pressure mean-shift monitoring |
| `dv_pressure_drift_consumer.py` | Subscribe to snapshots and publish drift results |

`mqtt_interface.py` also runs the live MQTT worker described below.
CLI commands, arguments, output filenames, and trained artifact formats are unchanged.
Imports from the removed `features`/`model_set`, `thresholds`,
`failure_events`/`failure_metrics`/`severity_evaluation`, and `localization` modules
must use the corresponding modules above. Static values now live in `config.py`.

## Commands

From the repository root:

```bash
uv sync
uv run python -m unittest discover -v
uv run python -m ml.train
uv run python -m ml.anomaly_detector --all-components
uv run python -m ml.visualization --failures
```

Training defaults: `--data data/dataset_train.csv`, `--ontology data/apu.ttl`,
`--output-dir ml/models`, `--chunksize 150000`.
Detection defaults: the same data/chunk size, compressor model, and
`--output-dir ml/results/compressor`. Both commands support `--help`.

## Live MQTT integration

`mqtt_interface.py` loads the saved models once, consumes `metropt/apu/snapshot`,
and publishes one `metropt/ml/anomalies` result per observation, including normal
predictions and warm-up. It uses incremental rolling means and the existing
thresholds and temporal consensus, without batching or custom message queues.

The twin retains one latest ML result with its original timestamp and sequence.
`ml.matches_snapshot` explicitly indicates whether it matches the current sensor
snapshot. The HTML labels predictions from a different snapshot; they are not
silently treated as current. Future and duplicate results are discarded. Physical
state estimation, diagnostics, knowledge graph and drift detection are unchanged.

Start the complete system from the repository root:

```bash
REPLAY_SPEED=10 docker compose up --build -d
```

Open the Streamlit dashboard at http://localhost:8501. The setup service prepares
Parquet data and trains models only if its output markers are missing. It does
not regenerate existing artifacts after code/configuration changes. The twin also
writes `output/student2/live/apu_schematic.html`, an optional standalone preview.

For local execution, run `uv run python src/setup_data.py`, start the broker, then
run `uv run python -m ml.mqtt_interface`, `uv run python -m src.twin_consumer`,
`MQTT_HOST=localhost uv run python -m ml.dv_pressure_drift_consumer`, and
`uv run streamlit run src/dashboard.py` in separate terminals before starting
`REPLAY_SPEED=10 uv run python src/replay.py`. The ML CLI accepts `--models-dir`,
`--host`, and `--port`; broker defaults use `MQTT_HOST` / `MQTT_PORT`.

Missing sequence numbers and MQTT reconnection reset ML rolling/consensus history.
The initial replay clock is sent before the first snapshot; new-run clock messages
reset consumers after a finished/stopped replay. Restarting all services with
`docker compose down` is the simplest clean restart. Restart ML after retraining
because it loads artifacts only at initialization.

`IncrementalRollingMeans.update(frame)` keeps full observation windows across calls
and returns raw columns plus float32 rolling features. `reset()` clears history.
Existing artifacts and batch feature generation remain supported.

The Compose replay default is 30x; the commands here use 10x conservatively. A
previous inference-only benchmark with saved models measured 20.2 snapshots/second
(49.6 ms mean, 53.7 ms p95, 300 observations after 1,800 warm-up observations,
while regression tests were running). This is machine/workload dependent and
excludes MQTT/dashboard overhead; neither 30x nor 60x is guaranteed to keep up.
The dashboard marks lag only above five data-seconds, separately from exact
snapshot matching.

## DV_pressure drift detection

The independent drift service retains the original 10-minute check and adds a
60-minute check for smaller sustained changes. Both subtract the January mean
for the observed `DV_eletric` command, use a threshold calibrated from the 99th
percentile of February 1–20 non-overlapping window means, and require two
consecutive checks one minute apart. Data gaps reset both histories.

Generate both frozen thresholds without using held-out replay data:

```bash
uv run python -m ml.calibrate_dv_pressure_drift
```

The main Compose file includes the drift service. To start it separately:

```bash
docker compose up --build -d drift
```

The existing `drift_detected` output is true when either check triggers.
`triggered_checks` identifies `short` and/or `sustained`; `sustained` contains the
long-window status, mean and threshold. Existing calibration files without the
new section still run the original short check; regenerate them to enable both.
This service reports data drift, not confirmed failures, and does not change the
anomaly models or twin state. The dashboard uses the nested `sustained` result
for its primary drift verdict and shows warm-up again after resets.

## Ontology mappings

`OntologyLoader.load(path, columns)` uses the existing `metro:hasField`,
`metro:csvColumn`, and `metro:hasPart` predicates. `Topology` holds ordinary
component mappings, hierarchy, GPS columns, and the ontology SHA-256.
The small ontology is parsed once per load, without a cache or immutable wrappers.
The RDF file is unchanged and remains the source of component membership.

CSV names take priority. Explicit aliases come from the existing coverage
notebook; no fuzzy matching is used:

| Ontology csvColumn | CSV column |
|---|---|
| TP24 | TP2 |
| TP34 | TP3 |
| H14 | H1 |
| Oil_Temperature | Oil_temperature |
| Motor_Current | Motor_current |
| DV_electric | DV_eletric |
| TOWERS | Towers |
| Oil_Level | Oil_level |

Missing mappings, multiple `csvColumn` values, multiple matching aliases, and
multiple RDF sensors resolving to one column remain errors.

| Component | Direct CSV measurements |
|---|---|
| Compressor_1 | TP2, Oil_temperature, Motor_current, COMP, DV_eletric, MPG, Oil_level |
| AirDryer_1 | DV_pressure, Towers |
| PneumaticPanel_1 | TP3, Flowmeter, Caudal_impulses |
| Reservoirs_1 | Reservoirs |
| APU_1 | H1, LPS, Pressure_switch |
| GPSReceiver_1 | gpsLong, gpsLat, gpsSpeed, gpsQuality (excluded from ML) |

APU selection never traverses its subcomponents. `get_all_data` selects all
non-GPS measurements, including unassigned sensor columns, for system-wide training.

## Historical data access

Shared CSV utilities live in `ml/data_extractor.py`, so inference does not
import training. `iter_data(csv_path, start, end, columns=None, chunksize=150000)`
yields date-filtered chunks; `load_data(...)` concatenates the requested period.
Both use inclusive starts and exclusive ends. Numeric measurements are float32;
CSV feature order is preserved. The loader stops after the first chunk containing
a timestamp at or beyond the end, instead of scanning the entire file.

| Split | Inclusive start | Exclusive end |
|---|---|---|
| train | 2022-01-01 | 2022-02-01 |
| validation | 2022-02-01 | 2022-02-21 |
| test | 2022-02-21 | 2022-07-01 |

For independent access to any split, pass the CSV path to `DataExtractor`:

```python
from ml.data_extractor import DataExtractor, load_data, read_csv_columns
from ml.ontology_loader import OntologyLoader

path = 'data/dataset_train.csv'
topology = OntologyLoader.load('data/apu.ttl', read_csv_columns(path))
extractor = DataExtractor(path, topology)
validation = extractor.get_component_data('Compressor_1', 'validation')
test = extractor.get_all_data('test')

# Or load an arbitrary range, retaining timestamp:
week = load_data(path, '2022-02-01', '2022-02-08', columns=['TP2', 'Motor_current'])
```

`DataExtractor(frame, topology)` also works: it keeps the supplied DataFrame by
reference and selects only the observations present in that frame. A January-only
frame cannot supply February data; use the CSV-backed interface for independent
split loading. Neither mode modifies the source. GPS and timestamp are excluded
from feature matrices; feature order follows the CSV. Split names use the fixed
`DATE_SPLITS` dictionary; the former configurable `access_splits` method is removed.

Training loads January once and shares it between the active model selections. Training is unsupervised: failure labels are not fit targets, and validation/test
observations are not passed to `fit`. There is no automatic hyperparameter search.
CSV chunks limit reading batches, but January is concatenated in memory for training;
this is not incremental/online forest training.
Inference streams each selected split independently, keeping a chunk, its
predictions, and up to 1,799 preceding raw observations in memory. Each split scan rereads the CSV prefix but does not
retain it. Materializing a period temporarily holds its chunks and concatenated
frame; use `iter_data` for large streaming operations.

## Training and artifacts

`train_isolation_forest(X_train)` removes constant features, preserves feature
order, and returns `(model, feature_names)`. It raises an error if no usable
features remain. Parameters stay at 200 trees, `max_samples=1024`,
`contamination='auto'`, `random_state=42`, and `n_jobs=-1`.

`train_models(data, topology, output_dir)` selects January even when the supplied
frame includes later observations. It trains the three fault-associated component models and a system-wide model configured in `ml/config.py`:

- `ml/models/pneumatic_panel_isolation_forest.joblib`
- `ml/models/air_dryer_isolation_forest.joblib`
- `ml/models/compressor_isolation_forest.joblib`
- `ml/models/system_isolation_forest.joblib`

System-wide training is enabled and uses all non-GPS measurements (not only the
APU’s directly assigned fields). Constants are removed using January data.
Sensor membership for each component still comes from the RDF ontology.

To exclude a suspected faulty sensor from every training, use its canonical CSV
name. From `ml/`:

```bash
uv run python train.py --exclude-features DV_pressure
uv run python anomaly_detector.py --all-components
uv run python visualization.py --failures
uv run python visualization.py
```

The exclusion is optional; ordinary training still includes `DV_pressure`.
It removes the feature from both air-dryer and system training; the other two
models do not use it. The air-dryer model is omitted entirely from training,
consensus, and visualization when `DV_pressure` is excluded. `Towers` remains
available to the system-wide model. Multiple CSV
names can follow `--exclude-features`. Exclusions apply before constant removal;
training still fails if a model has no usable features left. Saved feature lists
ensure inference also omits excluded sensors. Regenerate predictions and plots
after retraining to avoid displaying older decisions. The commands above replace
the default model artifacts and prediction outputs.

Each artifact retains `model`, `feature_names`, `rolling_features`, `training_period`
(start/end plus `end_exclusive`), `component_identifier`, and `ontology`
(containing `sha256`). Each artifact identifies its trained component. Hyperparameters
remain available through `artifact['model'].get_params()`. No feature scaling is applied.
`max_samples=1024` is the sample size per tree (bounded by the available rows),
not the size of the full January training dataset. With `contamination='auto'`,
scikit-learn uses its default score offset; this project then applies the custom
`-0.2` decision cutoff. Numeric contamination changes the offset, not the learned
forest structure, and is not the final consensus alert percentage.

Extra training metadata and runtime save/reload prediction checks were removed;
unit tests verify persistence and inference. Existing richer artifacts remain
readable: artifacts without `rolling_features` continue to use raw features only.
Model artifacts and prediction outputs remain ignored by Git.

### Rolling mean features

`train_models` now adds rolling means after selecting January component/system
measurements and applying exclusions, before fitting. Raw values remain included.
`ml/config.py` defines windows of **60, 300, and 1,800 observations**, not elapsed
seconds, for `TP2`, `TP3`, `H1`, `DV_pressure`, `Reservoirs`, `Oil_temperature`,
`Motor_current`, `Flowmeter`, `DV_eletric`, `COMP`, and `LPS`. `DV_eletric` is the
canonical CSV spelling. Each component only receives features from its own
sensors; the system model receives all applicable sensors.

Columns are named like `TP2_mean_60`. Means include the current and preceding
observations, require a full window, and never use future rows. Rows without
complete features are skipped (the first 1,799 rows when using a 1,800-row
window). Models with no applicable rolling sensors do not need this warm-up.
Excluded sensors produce no rolling features. Constant columns are then removed.

Artifacts store the retained rolling-feature definitions. Detection reconstructs
those features from raw measurements. CSV detection carries history across
chunks and resets at each split boundary; observation-count windows do not reset
merely because timestamps cross a recording gap. Live ML resets on missing sequence
numbers, while the independent drift monitor resets on non-one-second timestamp gaps; short splits may produce no scored
rows. Direct `detect(frame)` calls treat each frame as a separate sequence, so
supply sufficient preceding rows in the frame. Training and validation/test use
independent histories. Plot percentages count only scored observations.

Retrain to enable rolling features in model artifacts, then regenerate predictions:

```bash
# From ml/, preserving the DV_pressure exclusion:
uv run python train.py --exclude-features DV_pressure
uv run python anomaly_detector.py --all-components --splits train validation test
uv run python visualization.py --split full
uv run python visualization.py --failures
```

## Temporal consensus and active models

Training writes `ml/models/model_set.json` with the active models and exclusions.
Excluding `DV_pressure` removes the air-dryer model from this list, even if an old
air-dryer artifact remains on disk. Existing artifacts without a manifest default
to all four models: retrain with the exclusion to record the new configuration.

`anomaly_detector.py --all-components` scores active models together and adds
`ml/results/consensus/<split>_predictions.csv`. Each split also gets
`<split>_models.json`, which controls the plotted columns. Combining splits with
different active models raises an error; regenerate them together. Old inactive
artifacts/results are ignored, not deleted.

For every timestamp shared by all active models:

```python
rates = flags.rolling('15min', min_periods=1, closed='right').mean()
abnormal = rates > 0.05
component_count = abnormal.drop(columns='system').sum(axis=1)
consensus_score = component_count + abnormal['system'].astype(int)
final_anomaly = abnormal['system'] & (component_count >= 1)
```

This window uses elapsed time, unlike the observation-count rolling features.
It includes the current timestamp and excludes timestamps exactly 15 minutes
old. Available history is used at the beginning of each split (`min_periods=1`).
Rates are observation fractions, not time-weighted averages. Raw Isolation
Forest flags still use `decision_score < -0.2`. Rate abnormality is strictly
**greater than 5%**, not greater than or equal to it.

Consensus carries 15 minutes of history across CSV chunks and resets between
splits. It emits final decisions only when all active models have a current prediction;
no missing vote is treated as normal. Earlier predictions from faster-warming
models remain in their individual rolling-rate histories. A fresh split also resets feature rolling history. Output
includes each model's raw flag, rate and abnormal status, `component_count`,
`consensus_score`, `final_anomaly`, and the following `status` labels:

| Abnormal components | System abnormal | Status | Final anomaly |
|---|---|---|---|
| 0 | No | Normal | No |
| 0 | Yes | Possible system-level anomaly | No |
| 1 | No | Component warning | No |
| 1 | Yes | Corroborated anomaly | Yes |
| 2 | No | Multi-component anomaly | No |
| 2 | Yes | High-confidence anomaly | Yes |
| 3 | No | Multi-component anomaly | No |
| 3 | Yes | High-confidence system anomaly | Yes |

These are rule-based labels, not calibrated confidence estimates. The final
plot column aggregates saved final decisions; it does not apply the 15-minute
rule to hourly/minute chart bins. Its score axis counts abnormal models, while
the other score axes display Isolation Forest decision scores.

After changing exclusions or enabling this layer, regenerate models and results:

```bash
# From ml/:
uv run python train.py --exclude-features DV_pressure
uv run python anomaly_detector.py --all-components --splits train validation test
uv run python visualization.py --failures
uv run python visualization.py --split full
```

## Inference and visualization

```python
from ml.anomaly_detector import AnomalyDetector

detector = AnomalyDetector('ml/models/compressor_isolation_forest.joblib')
results = detector.detect(observations)
summary = detector.detect_csv_splits('data/dataset_train.csv', 'ml/results/compressor')
```

The detector loads a trusted artifact once and selects saved features in training
order. No custom input or artifact checks are performed; extra columns are
ignored. Detection never refits or modifies the input frame. Results preserve the
index and optional timestamp, with the existing semantics:

- `prediction`: `1` normal, `-1` anomaly.
- `is_anomaly`: boolean flag.
- `decision_score`: lower is more anomalous; the current detector flags scores below `-0.2`.

Use `--all-components` to load each component model and the system-wide model from `--models-dir` (default
`ml/models`) and write separate results under `--results-root` (default `ml/results`):
`pneumatic_panel/`, `air_dryer/`, `compressor/`, and `system/`. Single-model inference remains
available through `--model` and `--output-dir`.

The CSV runner writes `validation_predictions.csv` and `test_predictions.csv`
and returns row/anomaly counts. Timestamps use `%Y-%m-%d %H:%M:%S.%f`, retaining fractional seconds.
It overwrites existing output files; an interrupted/failed run may leave partial
results. Empty splits create header-only CSVs and zero counts.

With `--all-components`, optional `--plot` saves a grid for each selected split
including the final prediction. Single-model scoring does not produce consensus. To plot existing results without inference:

```bash
uv run python -m ml.visualization --split test
```

Plots show hourly score mean/min/max and the percentage flagged. Percentages use the CSV `is_anomaly` column, not a
separate threshold in the plotting code. After changing the detector threshold,
regenerate predictions before plotting; existing CSVs keep their saved decisions. All observations contribute; missing hours remain
gaps. These are baseline model flags, not confirmed failures. Failure timing and severity evaluation are implemented in `evaluation.py`. Isolation Forest
decision/consensus thresholds are fixed configuration, not automatically tuned on validation data.
The separate data-drift thresholds are calibrated from January/February.

Visualization can also be launched directly from the `ml/` directory:

```bash
uv run python visualization.py
```

Its default results root is resolved relative to the script, so both launch
styles use `ml/results`. An explicit `--results-root` remains relative
to your current working directory (or can be an absolute path).

### Training, validation, and test overviews

From `ml/`, score all three splits using the saved models, then plot them:

```bash
uv run python anomaly_detector.py --all-components --splits train validation test
uv run python visualization.py --split train
uv run python visualization.py --split validation
uv run python visualization.py --split test
# Or combine all three in one continuous timeline:
uv run python visualization.py --split full
```

Training predictions score the same January observations used to fit the models;
they are not held-out evaluation. No model is retrained by these commands.
Outputs are `train_components.png`, `validation_components.png`,
`test_components.png`, and `full_components.png` under `ml/results`.
Use `--splits train` alone if validation/test predictions are already current.

### Full-period component grids

From `ml/`, use `uv run python visualization.py` for one continuous validation + test
timeline with all three known failures highlighted, or add `--split test` / `--split validation` for one split.
Each grid shows the active component models, the system-wide model, and a final
prediction column. Model columns show hourly score ranges and saved anomaly
percentages. The final column shows the consensus score and final anomaly percentage. No inference is rerun.
Default output: `ml/results/all_components.png`. Red bars outside the orange
failure intervals indicate flags outside the supplied labels; these are potential
false alarms, not verified false positives. `--split both` saves separate grids.

### Zoom into reported failures

From `ml/`, plot the three user-supplied failure windows separately:

```bash
uv run python train.py
uv run python anomaly_detector.py --all-components
uv run python visualization.py --failures
# Only the air-dryer failure, with 30 minutes of surrounding context:
uv run python visualization.py --failure 2 --context-hours 0.5
```

From the repository root, use `uv run python -m ml.visualization --failures`.
Each failure produces a two-row grid with one column per active model and an
additional final-prediction column. Model columns show score mean/min/max above
and percentage flagged below; the final column shows consensus score and final
anomaly percentage. Every component is shown
for every failure, using its own Isolation Forest predictions. Dates, score
axes, percentage axes, and failure shading are aligned across columns.

Plots use `--results-root` (default `ml/results`) and read active model and
consensus `test_predictions.csv` files:

| Component model | Result subdirectory |
|---|---|
| PneumaticPanel_1 | pneumatic_panel |
| AirDryer_1 (unless DV_pressure excluded) | air_dryer |
| Compressor_1 | compressor |
| System-wide (all non-GPS measurements) | system |
| Final prediction | consensus |

The ontology has no downstream pneumatic system entity; the panel is only a
proxy for that system. Failure labels describe the reported event, not which
model is allowed to detect it. Missing component results raise an error instead
of substituting another model's predictions.

Plots save to `ml/results/failures/failure_1_anomalies.png` through
`failure_3_anomalies.png`.
No model fitting or inference is run and the overview plots are unchanged.

| ID | Start | End | Reported failure |
|---|---|---|---|
| 1 | 2022-02-28 21:53 | 2022-03-01 02:00 | Air leak — downstream pneumatic system |
| 2 | 2022-03-24 14:54 | 2022-03-24 15:24 | Air leak — air dryer |
| 3 | 2022-05-30 12:00 | 2022-06-02 06:18 | Oil leak — compressor |

The shaded interval and dashed boundaries mark the supplied failure dates.
Default context is two hours on either side; default aggregation is one minute
for the zoomed views. Use `--bin-minutes 5` for a coarser
view. Plot percentages use saved anomaly flags over the entire displayed window,
including context; they are not failure-detection accuracy metrics. Missing
observations remain gaps. Dates use the dataset's original naive time convention.

### Score a new CSV using the saved models

From the repository root:

```bash
uv run python -m ml.anomaly_detector --all-components --data data/MetroPT2.csv --results-root ml/results/metropt2 --splits dataset --plot
```

`dataset` scores the entire input timeline without the original train/validation/test
cutoffs. Models are loaded, never retrained. The saved model manifest controls which
components participate (AirDryer remains excluded when DV_pressure was excluded).
CSV sensor names must match the saved models. Fractional-second timestamps are retained.
Rolling feature history and the 15-minute consensus history continue across CSV chunks.
The initial rows without complete rolling features are omitted from predictions.

Results are written under `ml/results/metropt2/<component>/dataset_predictions.csv`,
including `system` and `consensus`, with the overview at `dataset_components.png`.
The dataset overview overlays MetroPT2's F1 (June 4) and F2 (July 11–14) failure intervals.
Use `--split dataset --failures` with visualization.py for zoomed plots of these two intervals.
To redraw the plot without repeating inference:

```bash
uv run python -m ml.visualization --results-root ml/results/metropt2 --split dataset
```


Both visualization and all-component detection commands print three metrics for
saved final consensus predictions on documented failures:

- **Successful detection:** any predicted anomaly overlaps the documented interval.
- **Detection delay:** the first overlapping episode's observed start minus the
  documented onset, in minutes (negative means early).
- **Operational warning timing:** minutes before or after the relevant LPS
  activation, rather than a Yes/No label. The target remains at least 120 minutes
  before LPS. Missing LPS or an associated alert is printed as N/A.

The first overlapping episode is used consistently for all metrics. Earlier,
unrelated episodes that ended before the failure are not credited. False
predictions and observation gaps longer than one minute end an episode. An onset
at a recording boundary is only the first observed alert, not a proven transition.
An event with no predictions is N/A; a covered event without an overlapping alert
is unsuccessful. Missing LPS references produce N/A for operational warning.

`config.py` keeps the documented intervals and verified CSV LPS times.
Original F2 is **March 24, 14:54–15:24**, with no LPS during that interval.
Original F3's LPS activation is **June 2, 06:18:33**, just after its documented
end of 06:18:00; the study reports the same minute. Other LPS times agree with
the minute-resolution references supplied from Jakobs et al. (2026),
https://doi.org/10.1007/s41060-026-01039-3. Evaluation uses the exact CSV seconds.
These reports evaluate saved predictions without retraining. The system model
currently uses LPS features, unlike the cited study's model.


### Count-based severity and independent localization

`ml/config.py` is the authoritative configuration for every dataset:

| Consensus count | Severity |
| --- | --- |
| 0 | Normal |
| 1 | Weak |
| 2 | Medium |
| 3 or 4 | Critical |

Counts are calculated **per observation**, before visualization binning, from
models whose trailing 15-minute anomaly fraction is strictly greater than 5%.
Raw Isolation Forest flags still use `decision_score < -0.2`. The 60/300/1800-row
feature windows, trained forests, and system-required final-anomaly rule are
unchanged. Severity describes agreement; Critical does not override the system
requirement for `final_anomaly`.

Each model CSV independently includes `decision_score`, `anomaly_score` (the
negative of decision_score, so larger means more anomalous), `is_anomaly`, and
`severity`. Since one model contributes one vote, its independent severity is
Normal or Weak. **Medium/Critical are collective counts, not thresholds on an
individual model's continuous score.** Several models can be anomalous at once.
The consensus CSV contains the individual rolling rates and abnormal flags plus
`consensus_score`, `severity`, and `final_anomaly`.

`mqtt_interface.localization_payload` returns a
JSON-safe per-observation object with `schema_version`, ISO `timestamp`, a
`models` mapping and a separate `consensus` object. Each model includes readiness,
raw scores/status/severity and available rolling status. Missing warm-up output
is null, not Normal. This payload-building function does not connect or publish;
the MQTT worker in the same module publishes live payloads with added `seq` and `source` fields.
Use `--export-localization` on all-component inference to write these messages as
`localization/<split>.jsonl`. Export is optional because per-observation JSON for
millions of rows is large. Without export, the CSVs retain the same information
for scored observations.

Inference and visualization print severity evaluation and save two CSV reports
under `evaluation/` for each split:

- `<split>_failure_severity.csv`: each failure/model/threshold, whether reached,
  first detection **within the documented interval**, maximum anomaly score,
  highest severity and observation coverage. Missing events have N/A scores.
- `<split>_outside_failure_alarms.csv`: alarm observations outside the union of
  documented intervals divided by all scored outside observations. It reports
  independent model alarms and cumulative consensus thresholds >=1, >=2, >=3.
  Medium/Critical for individual models are explicitly not applicable. Validation
  has no documented failure intervals, so all scored validation rows enter its
  denominator. This is an outside-label alarm ratio, not proven false-positive
  ground truth; labels can be incomplete.

Failure endpoints are inclusive. No observations are counted for missing data or
rolling warm-up. These severity first-detection times differ from the legacy
failure-timing report, which can trace an overlapping episode before onset.
Consensus plots show severity-colored percentages calculated from individual
rows; hourly mean counts are never thresholded to determine severity.
Each new run saves `<split>_thresholds.json` with the configuration used.

The consistent severity runs are stored separately. From `ml/`:

```bash
uv run python anomaly_detector.py --all-components --splits validation test --results-root results/severity/original --plot
uv run python anomaly_detector.py --all-components --data ../data/MetroPT2.csv --splits dataset --results-root results/severity/metropt2 --plot
uv run python visualization.py --results-root results/severity/original --split test
uv run python visualization.py --results-root results/severity/metropt2 --split dataset
```

Add `--failures` to either visualization command for the documented failure zooms.
