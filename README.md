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
1. Download the MetroPT dataset (https://doi.org/10.5281/zenodo.6854240) and put the CSV at `data/dataset_train.csv`.
2. Install the Python dependencies: `uv sync`
3. Convert the CSV to a fast Parquet file (~10 s): `uv run python src/prepare_data.py`

### Start everything
```bash
docker compose up --build
```
Then open the dashboard at http://localhost:8501. The default replay shows 28 Feb 2022 18:00 to 1 Mar 02:00
at 60x speed (~8 minutes), including the first reported failure (air leak in the air dryer, 21:53).

Replay settings can be changed from the shell, for example:
```bash
REPLAY_START=2022-03-23T12:00:00 REPLAY_END=2022-03-23T16:00:00 REPLAY_SPEED=120 docker compose up
```
All settings are listed at the top of `src/replay.py`.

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