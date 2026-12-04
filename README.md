# DTE_Group17
Group 17's public repo for it's Digital Twin Engineering project using the MetroPT dataset.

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
to a fast Parquet file and trains the ML models on January data only (about a minute; skipped afterwards).
The data-drift baseline is already in `config/data_drift/`.

(Without Docker, the same preparation is `uv sync` and then `uv run python src/setup_data.py`.)

### Start everything
```bash
docker compose up --build
```
(Docker must be running; the first build takes a few minutes.) Besides the one-time `setup`, this starts six services: the MQTT broker (`mosquitto`), the historical replay (`replay`), the twin engine
(`twin`, state machine + ontology), anomaly detection (`ml`), data-drift monitoring (`drift`) and the
dashboard. Then open the dashboard at http://localhost:8501. The default replay shows 28 Feb 2022 21:30 to 23:30
at 30x speed (~4 minutes): normal operation, then the first reported failure (air leak in the air dryer,
reported from 21:53). To replay again, leave everything running and restart only the replay:
`docker compose up replay` (all services reset themselves for the new run). Keep the replay speed at 30x or lower: the ML scores at most ~60 snapshots per second, and the dashboard
shows whether it is keeping up.

Replay settings can be changed from the shell, for example the second reported failure (air leak, 23 Mar 14:54-15:24):
```bash
REPLAY_START=2022-03-23T14:00:00 REPLAY_END=2022-03-23T16:00:00 REPLAY_SPEED=30 docker compose up replay
```
All settings are listed at the top of `src/replay.py`. Every reading is published at
t0 + (T - T0) / speed (T0 = start of the chosen window). For demos only, `COMPRESS_GAPS=1` shortens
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
All services communicate only through the MQTT broker. Topic names, sensor names and the train/test split
are defined once in `src/contract.py`, so every service uses the same names.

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
docker compose up --build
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