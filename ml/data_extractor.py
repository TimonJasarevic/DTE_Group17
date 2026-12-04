"""Shared date-range loading and ontology-based sensor selection."""
from collections.abc import Iterator, Sequence
from pathlib import Path

import pandas as pd

if __package__:
    from .config import DATE_SPLITS, COMPONENT_MODELS, TIMESTAMP_FORMAT, TIMESTAMP_PARSE_FORMAT, DEFAULT_CHUNKSIZE
    from .ontology_loader import Topology
else:
    from config import DATE_SPLITS, COMPONENT_MODELS, TIMESTAMP_FORMAT, TIMESTAMP_PARSE_FORMAT, DEFAULT_CHUNKSIZE
    from ontology_loader import Topology


def parse_timestamps(values: pd.Series) -> pd.DatetimeIndex:
    """Parse the known MetroPT timestamp format."""
    return pd.DatetimeIndex(pd.to_datetime(values, format=TIMESTAMP_PARSE_FORMAT))


def read_csv_columns(path: str | Path) -> list[str]:
    return pd.read_csv(path, nrows=0).columns.tolist()


def iter_data(
    csv_path: str | Path, start: str | None, end: str | None,
    columns: Sequence[str] | None = None, chunksize: int = DEFAULT_CHUNKSIZE,
) -> Iterator[pd.DataFrame]:
    """Yield float32 observations in [start, end), stopping at the end boundary.

    None bounds include the entire CSV. The CSV must be chronological. Only selected columns and timestamp are read.
    """
    selected = list(columns) if columns is not None else read_csv_columns(csv_path)
    selected = ['timestamp', *(c for c in selected if c != 'timestamp')]
    dtypes = {c: 'float32' for c in selected if c != 'timestamp'}
    start = pd.Timestamp(start) if start is not None else None
    end = pd.Timestamp(end) if end is not None else None
    with pd.read_csv(csv_path, usecols=selected, dtype=dtypes, chunksize=chunksize) as reader:
        for chunk in reader:
            timestamps = parse_timestamps(chunk['timestamp'])
            chunk['timestamp'] = timestamps
            first = timestamps.searchsorted(start) if start is not None else 0
            last = timestamps.searchsorted(end) if end is not None else len(chunk)
            if first < last:
                yield chunk.iloc[first:last]
            if last < len(chunk):
                break


def load_data(
    csv_path: str | Path, start: str, end: str,
    columns: Sequence[str] | None = None, chunksize: int = DEFAULT_CHUNKSIZE,
) -> pd.DataFrame:
    """Materialize one requested period; use iter_data for streaming inference."""
    parts = list(iter_data(csv_path, start, end, columns, chunksize))
    if parts:
        return pd.concat(parts, ignore_index=True)
    selected = list(columns) if columns is not None else read_csv_columns(csv_path)
    return pd.DataFrame({'timestamp': pd.Series(dtype='datetime64[ns]'),
                         **{c: pd.Series(dtype='float32') for c in selected if c != 'timestamp'}})


class DataExtractor:
    """Select splits from a supplied frame or independently load them from a CSV.

    A DataFrame is kept by reference and provides only its own observations.
    Pass a CSV path to access any split without first loading the entire dataset.
    """

    def __init__(self, data: pd.DataFrame | str | Path, topology: Topology):
        self.data = data
        self.topology = topology
        columns = data.columns if isinstance(data, pd.DataFrame) else read_csv_columns(data)
        self._features = [c for c in columns if c != 'timestamp' and c not in topology.gps_columns]
        self._timestamps = parse_timestamps(data['timestamp']) if isinstance(data, pd.DataFrame) else None

    def _select(self, split: str, columns: Sequence[str]) -> pd.DataFrame:
        start, end = DATE_SPLITS[split]
        if isinstance(self.data, pd.DataFrame):
            first, last = self._timestamps.searchsorted([pd.Timestamp(start), pd.Timestamp(end)])
            return self.data.iloc[first:last].loc[:, list(columns)]
        return load_data(self.data, start, end, columns).loc[:, list(columns)]

    def get_all_data(self, split: str) -> pd.DataFrame:
        """All non-GPS measurements in CSV order, including unassigned sensors."""
        return self._select(split, self._features)

    def get_component_data(self, component: str, split: str) -> pd.DataFrame:
        """Directly assigned fields only, without traversing subcomponents."""
        columns = [c for c in self.topology.components[component] if c not in self.topology.gps_columns]
        return self._select(split, columns)
