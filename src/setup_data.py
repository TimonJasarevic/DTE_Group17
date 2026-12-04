"""One-time preparation, so the whole twin runs with just `docker compose up`.

Docker Compose runs this first (the "setup" service). It makes the two things the
other services need but that can't be in git because of their size:
  1. data/metropt.parquet  - the fast copy of the dataset (for the replay)
  2. ml/models/            - the trained ML models, trained on January only (for the ML service)
Each step is skipped if its result already exists, so after the first run this takes a second.

The only thing you need to do yourself: put the MetroPT CSV at data/dataset_train.csv.

Run it without Docker:  uv run python src/setup_data.py
"""
import subprocess
import sys
from pathlib import Path

CSV = Path("data/dataset_train.csv")
PARQUET = Path("data/metropt.parquet")
MODELS = Path("ml/models/model_set.json")  # written by ml.train after all models are saved


def run(description, command):
    print(f"{description} ...", flush=True)
    subprocess.run(command, check=True)  # check=True: stop with an error if the step fails


def main():
    if not CSV.exists():
        sys.exit(f"Missing {CSV}. Download dataset_train.csv from https://doi.org/10.5281/zenodo.6854240 "
                 f"and put it in the data/ folder (see README).")

    if PARQUET.exists():
        print(f"{PARQUET} already exists, skipping.")
    else:
        run("Converting the CSV to Parquet (~10 s)", [sys.executable, "src/prepare_data.py"])

    if MODELS.exists():
        print("Trained ML models already exist, skipping.")
    else:
        run("Training the ML models on January data (~10-30 s)", [sys.executable, "-m", "ml.train"])

    print("Setup done.", flush=True)


if __name__ == "__main__":
    main()
