# DTE_Group17
Group 17's public repo for its Digital Twin Engineering project using the MetroPT dataset.

## Prerequisites

Install:
- [Git](https://git-scm.com/)
- [Astral uv](https://docs.astral.sh/uv/)
- [Docker](https://docs.docker.com/engine/install/)

## Setup

Clone the repository:

```bash
git clone <repository-url>
cd DTE_Group17
```

Install Python dependencies:

```bash
uv sync
```

## Running the digital shadow

### One-time preparation
Download the MetroPT dataset from Zenodo (https://doi.org/10.5281/zenodo.6854240). Use the file
`dataset_train.csv` (1.6 GB, January-June 2022), **not** `MetroPT2.csv` (a later period), and put it at
`data/dataset_train.csv`. That's all: on the first `docker compose up`, the `setup` service converts the CSV
to a fast Parquet file and trains the ML models on January data only (duration depends on the machine). Setup skips conversion when the Parquet file exists
and skips training when `ml/models/model_set.json` exists; it does not check whether existing artifacts
match changed data, code or configuration. To retrain explicitly, use the commands below.
The data-drift baseline is already in `config/data_drift/`.

(Without Docker, the same preparation is `uv sync` and then `uv run python src/setup_data.py`.)

### Start everything
```bash
REPLAY_SPEED=10 docker compose up --build
```
(Docker must be running; the first build takes a few minutes.) Besides the one-time `setup`, this starts six services: the MQTT broker (`mosquitto`), the historical replay (`replay`), the twin engine
(`twin`, state machine + ontology), anomaly detection (`ml`), data-drift monitoring (`drift`) and the
dashboard. Then open the dashboard at http://localhost:8501. The default replay shows 28 Feb 2022 21:30 to 23:30
at the configured replay speed: the first reported failure is an air leak in the downstream pneumatic
system, reported from 21:53. The command above uses 10x (~12 minutes plus warm-up/startup);
the Compose default without the override is 30x (~4 minutes plus warm-up/startup). To replay again, leave everything running and restart only the replay:
`REPLAY_SPEED=10 docker compose up replay` after the previous run finishes. Consumers reset on the new
replay clock. For a clean restart, use `docker compose down` followed by the startup command above.
Throughput depends on the machine: start at 10x and watch the dashboard lag indicator. A previous
inference-only benchmark measured about 20 snapshots/second; 30x is not guaranteed to keep up.

Replay settings can be changed from the shell, for example the second reported failure (air leak, 24 Mar 14:54-15:24):
```bash
REPLAY_START=2022-03-24T14:00:00 REPLAY_END=2022-03-24T16:00:00 REPLAY_SPEED=10 docker compose up replay
```
All settings are listed at the top of `src/replay.py`. Non-warm-up readings are scheduled at
t0 + (T - T0) / speed (T0 = the first non-warm-up observation). Warm-up rows are sent immediately;
actual publication may be later if the process falls behind. For demos only, `COMPRESS_GAPS=1` shortens
long stops (the train is off every night 02:00-06:00) to 2 seconds; this deviates from that rule on purpose.

### Sensors
Each sensor is published on its own topic `metropt/apu/sensor/<name>`, one message per reading.
All 16 sensors are **periodic, 1 Hz** (while the train is switched on); the digital ones are on/off
states sampled every second, not events. A combined `metropt/apu/snapshot` message per second is
published as well, so consumers get all values of one moment together.

| Sensor | Type | Measures |
|---|---|---|
| TP2 | analog, bar | pressure on the compressor |
| TP3 | analog, bar | pressure generated at the pneumatic panel |
| H1 | analog, bar | pressure valve, active above the 10.2 bar operating pressure |
| DV_pressure | analog, bar | pressure drop when the air-dryer towers discharge water |
| Reservoirs | analog, bar | pressure inside the air tanks |
| Oil_temperature | analog, °C | temperature of the compressor oil |
| Flowmeter | analog, m³/h | airflow at the pneumatic control panel |
| Motor_current | analog, A | compressor motor current (~0 A off, ~4 A unloaded, ~7 A loaded) |
| COMP | digital 0/1 | air intake valve: 1 when no air is taken in |
| DV_eletric | digital 0/1 | compressor outlet valve command: 1 under load |
| Towers | digital 0/1 | active air-dryer tower |
| MPG | digital 0/1 | intake valve command below 8.2 bar |
| LPS | digital 0/1 | low pressure signal (below 7 bar) |
| Pressure_switch | digital 0/1 | pressure detected at the pilot control valve |
| Oil_level | digital 0/1 | 1 when the oil level is too low |
| Caudal_impulses | digital 0/1 | flowmeter pulses |

### Checks
- Broker reachable? `uv run python src/check_broker.py`
- Sensor & temporal fidelity of a replay: start `uv run python src/fidelity_check.py results/my_run.json`
  first, then start a replay. It prints a report when the replay finishes. Our measurements are in `results/`.

### How the parts talk to each other
Runtime services exchange observations and predictions through MQTT. Topic and replay sensor names
are in `src/contract.py`; ML splits, hyperparameters, thresholds and evaluation intervals are in
`ml/config.py`. The dashboard failure intervals are also listed in `src/contract.py` and must stay aligned.
See [the ML README](ml/README.md) for the full training and evaluation workflow.

## ML training and evaluation

From the repository root, explicitly retrain the four default models and regenerate results:

```bash
uv run python -m ml.train
uv run python -m ml.anomaly_detector --all-components --splits train validation test
uv run python -m ml.visualization --split full
uv run python -m ml.visualization --failures
```

These commands overwrite default model/result files. Training uses January only;
validation is February 1–20 and test starts February 21 (ends exclusively July 1).
Training-period predictions are not held-out evaluation. Restart the ML service
after replacing artifacts: it loads models only at initialization.

- Models: compressor, air dryer, pneumatic panel, and system-wide (all non-GPS measurements).
- Features: raw measurements plus 60/300/1800-observation rolling means for configured sensors;
  January-constant features are removed. No scaling is applied.
- Isolation Forest: 200 trees, `max_samples=1024`, `contamination='auto'`, `random_state=42`, `n_jobs=-1`.
- Raw anomaly: `decision_score < -0.2`. Contamination does not directly set the final alarm rate
  because this custom cutoff and temporal consensus are applied afterwards.
- Consensus: a model is abnormal when more than 5% of its predictions in the last **15 minutes**
  are anomalous. Final anomaly requires the system model and at least one component model.
- Severity counts abnormal models: 0 Normal, 1 Weak, 2 Medium, 3–4 Critical. It does not replace
  the system-required final-anomaly rule. Outside-failure alarms are not verified false positives.

The independent DV_pressure drift detector has separately calibrated 10- and 60-minute checks.
The dashboard foregrounds the 60-minute sustained check, including warm-up and its own threshold;
this is not the Isolation Forest anomaly decision. Recalibrate with:

```bash
uv run python -m ml.calibrate_dv_pressure_drift
```

After dashboard code changes, rebuild just that service:

```bash
docker compose up --build -d --no-deps dashboard
```

## Development

Run Python scripts locally:

```bash
uv run python src/<script>.py
```

Add dependencies:

```bash
uv add <package>
```

## Docker

Build and start all services:

```bash
REPLAY_SPEED=10 docker compose up --build
```

Stop all services:

```bash
docker compose down
```

## Collaboration

Get the latest changes and synchronize dependencies:

```bash
git pull
uv sync
```

Commit dependency changes to both `pyproject.toml` and `uv.lock`.
