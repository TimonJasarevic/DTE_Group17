"""Convert the MetroPT CSV to Parquet once, so replay and ML can load time
windows in seconds instead of re-parsing 1.6 GB of text.

Usage:
    uv run python src/prepare_data.py [--csv data/dataset_train.csv] [--out data/metropt.parquet]

Streams the CSV in batches instead of loading it whole (peak ~2 GB RAM). Analog values
stay float64 so replayed values are bit-identical to the source; digital
channels are stored as int8 (they are exactly 0/1 in the source).
"""
import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pv
import pyarrow.parquet as pq

from contract import ANALOG_CHANNELS, DIGITAL_CHANNELS, TIMESTAMP_COLUMN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default="data/dataset_train.csv")
    parser.add_argument("--out", default="data/metropt.parquet")
    args = parser.parse_args()

    column_types = {TIMESTAMP_COLUMN: pa.timestamp("s")}
    column_types.update({c: pa.float64() for c in ANALOG_CHANNELS})
    column_types.update({c: pa.float64() for c in DIGITAL_CHANNELS})  # cast after check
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
        for column in DIGITAL_CHANNELS:
            values = table[column]
            if not pc.all(pc.is_in(values, pa.array([0.0, 1.0]))).as_py():
                raise ValueError(f"{column} contains values other than 0/1")
            table = table.set_column(
                table.schema.get_field_index(column), column, pc.cast(values, pa.int8())
            )
        if writer is None:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(args.out, table.schema, compression="zstd")
        writer.write_table(table)
        rows += table.num_rows
        first = first or table[TIMESTAMP_COLUMN][0].as_py()
        last = table[TIMESTAMP_COLUMN][-1].as_py()
    if writer is not None:
        writer.close()
    print(f"Wrote {rows:,} rows ({first} .. {last}) to {args.out}")


if __name__ == "__main__":
    main()
