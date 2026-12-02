
import pandas as pd
from pathlib import Path

DATA = Path("data/dataset_train.csv")

counts = {
    "January": {},
    "February 1-20": {}
}

for chunk in pd.read_csv(
    DATA,
    usecols=[
        "timestamp", "Motor_current",
        "DV_eletric", "COMP", "LPS", "Oil_level"
    ],
    chunksize=100000
):
    chunk["timestamp"] = pd.to_datetime(chunk["timestamp"])

    periods = {
        "January": (
            chunk["timestamp"] < "2022-02-01"
        ),
        "February 1-20": (
            (chunk["timestamp"] >= "2022-02-01")
            & (chunk["timestamp"] < "2022-02-21")
        )
    }

    for name, mask in periods.items():
        subset = chunk.loc[mask]
        if subset.empty:
            continue

        current = subset["Motor_current"]
        loaded_command = subset["DV_eletric"] == 1
        consistent = subset["COMP"] == 0
        healthy_signals = (
            (subset["LPS"] == 0)
            & (subset["Oil_level"] == 0)
        )

        metrics = {
            "total_loaded_command": int(loaded_command.sum()),
            "current_below_1_5": int(
                (loaded_command & (current < 1.5)).sum()
            ),
            "current_1_5_to_5_5": int(
                (loaded_command
                 & (current >= 1.5)
                 & (current < 5.5)).sum()
            ),
            "current_5_5_or_higher": int(
                (loaded_command & (current >= 5.5)).sum()
            ),
            "consistent_healthy_loaded_command": int(
                (loaded_command & consistent
                 & healthy_signals).sum()
            ),
            "lps_during_loaded_command": int(
                (loaded_command & (subset["LPS"] == 1)).sum()
            ),
        }

        for key, value in metrics.items():
            counts[name][key] = (
                counts[name].get(key, 0) + value
            )

for period, metrics in counts.items():
    print(f"\n=== {period} ===")
    for key, value in metrics.items():
        print(f"{key}: {value:,}")
