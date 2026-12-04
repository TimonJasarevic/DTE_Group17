"""One-time step: convert the big MetroPT CSV into a much smaller, faster Parquet file.

Why: the CSV is 1.6 GB of text, so reading even one day from it means scanning
the whole file. Parquet stores the data by column and compressed (~109 MB), and
can read just a time window directly. That makes the replay and ML start in seconds.

Nothing about the values changes: decimals stay full precision (float64), so the
replay sends exactly the numbers in the CSV. The 0/1 sensors are checked to really
be only 0 or 1, and then stored as small integers.

Run it once:  uv run python src/prepare_data.py
(or with other paths: --csv some.csv --out some.parquet)
"""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from contract import ANALOG_CHANNELS, DIGITAL_CHANNELS, TIMESTAMP_COLUMN


def main():
    parser = argparse.ArgumentParser(description="Convert the MetroPT CSV to Parquet")
    parser.add_argument("--csv", default="data/dataset_train.csv")
    parser.add_argument("--out", default="data/metropt.parquet")
    args = parser.parse_args()

    # Tell the reader what type each column is, so nothing gets guessed wrong.
    column_types = {TIMESTAMP_COLUMN: pa.timestamp("s")}
    for name in ANALOG_CHANNELS:
        column_types[name] = pa.float64()
    for name in DIGITAL_CHANNELS:
        column_types[name] = pa.float64()  # read as decimal first, checked + converted below

    # Read the CSV in pieces (64 MB at a time) instead of all 1.6 GB at once.
    reader = pv.open_csv(
        args.csv,
        read_options=pv.ReadOptions(block_size=64 << 20),
        convert_options=pv.ConvertOptions(column_types=column_types),
    )

    writer = None
    rows = 0
    first = last = None
    for batch in reader:
        table = pa.Table.from_batches([batch])

        # The digital sensors must be exactly 0 or 1. If not, stop: the data isn't what we think.
        for name in DIGITAL_CHANNELS:
            values = table[name]
            if not pc.all(pc.is_in(values, pa.array([0.0, 1.0]))).as_py():
                raise ValueError(f"{name} contains values other than 0/1")
            position = table.schema.get_field_index(name)
            table = table.set_column(position, name, pc.cast(values, pa.int8()))

        # Open the output file on the first piece (now we know the column layout).
        if writer is None:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(args.out, table.schema, compression="zstd")
        writer.write_table(table)

        rows += table.num_rows
        if first is None:
            first = table[TIMESTAMP_COLUMN][0].as_py()
        last = table[TIMESTAMP_COLUMN][-1].as_py()

    if writer is not None:
        writer.close()
    print(f"Wrote {rows:,} rows ({first} .. {last}) to {args.out}")


if __name__ == "__main__":
    main()
