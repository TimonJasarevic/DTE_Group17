"""Plot saved anomaly predictions without loading a model or running inference."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
from matplotlib.figure import Figure

if __package__:
    from .config import SEVERITY_THRESHOLDS, SEVERITY_COLORS, DECISION_THRESHOLD, FAILURE_WINDOWS, FAILURE_WINDOWS_V2, COMPONENT_MODELS
    from .config import ROOT, DEFAULT_RESULTS_ROOT, DEFAULT_CHUNKSIZE, DEFAULT_PLOT_FREQUENCY, DEFAULT_PLOT_SPLIT, DEFAULT_CONTEXT_HOURS, DEFAULT_BIN_MINUTES
    from .consensus import consensus_severity
    from .evaluation import print_severity_evaluation, print_failure_metrics, events_for_split
    from .utils import load_model_set
    from .data_extractor import parse_timestamps
else:
    from config import SEVERITY_THRESHOLDS, SEVERITY_COLORS, DECISION_THRESHOLD, FAILURE_WINDOWS, FAILURE_WINDOWS_V2, COMPONENT_MODELS
    from config import ROOT, DEFAULT_RESULTS_ROOT, DEFAULT_CHUNKSIZE, DEFAULT_PLOT_FREQUENCY, DEFAULT_PLOT_SPLIT, DEFAULT_CONTEXT_HOURS, DEFAULT_BIN_MINUTES
    from consensus import consensus_severity
    from evaluation import print_severity_evaluation, print_failure_metrics, events_for_split
    from utils import load_model_set
    from data_extractor import parse_timestamps


def aggregate_scores(
    path: str | Path, chunksize: int = DEFAULT_CHUNKSIZE, *, frequency: str = DEFAULT_PLOT_FREQUENCY,
    start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None,
    score_column: str = 'decision_score', flag_column: str = 'is_anomaly',
) -> pd.DataFrame:
    """Aggregate saved decisions in time bins, optionally within [start, end)."""
    if chunksize <= 0:
        raise ValueError('chunksize must be positive')
    start = pd.Timestamp(start) if start is not None else None
    end = pd.Timestamp(end) if end is not None else None
    totals = None
    previous_last = None
    with pd.read_csv(path, usecols=['timestamp', score_column, flag_column], chunksize=chunksize) as reader:
        for chunk in reader:
            if chunk.empty:
                continue
            timestamps = parse_timestamps(chunk['timestamp'])
            if previous_last is not None and timestamps[0] < previous_last:
                raise ValueError('Prediction timestamps must be chronological across chunks')
            previous_last = timestamps[-1]
            first = timestamps.searchsorted(start) if start is not None else 0
            last = timestamps.searchsorted(end) if end is not None else len(chunk)
            reached_end = last < len(chunk)
            if first == last:
                if reached_end:
                    break
                continue
            chunk = chunk.iloc[first:last]
            timestamps = timestamps[first:last]
            scores = pd.to_numeric(chunk[score_column], errors='raise')
            if not np.isfinite(scores.to_numpy()).all():
                raise ValueError('decision_score must contain finite numeric values')
            frame = pd.DataFrame({'score': scores.to_numpy(), 'flagged': chunk[flag_column].to_numpy()},
                                 index=timestamps.floor(frequency))
            aggregation = dict(count=('score', 'size'), total=('score', 'sum'),
                               minimum=('score', 'min'), maximum=('score', 'max'), flagged=('flagged', 'sum'))
            if score_column == 'consensus_score':
                levels = consensus_severity(scores.to_numpy())
                for level in SEVERITY_THRESHOLDS:
                    frame[level] = levels == level
                    aggregation[level] = (level, 'sum')
            current = frame.groupby(level=0).agg(**aggregation)
            if totals is None:
                totals = current
            else:
                totals = pd.concat([totals, current]).groupby(level=0).agg(
                    {'count': 'sum', 'total': 'sum', 'minimum': 'min',
                     'maximum': 'max', 'flagged': 'sum',
                     **{level: 'sum' for level in SEVERITY_THRESHOLDS if level in current}})
            if reached_end:
                break
    if totals is None:
        raise ValueError(f'No predictions to plot in {path}')
    totals['mean'] = totals['total'] / totals['count']
    totals['anomaly_percent'] = 100 * totals['flagged'] / totals['count']
    return totals


def hourly_scores(path: str | Path, chunksize: int = DEFAULT_CHUNKSIZE) -> pd.DataFrame:
    """Hourly overview retained for existing callers."""
    return aggregate_scores(path, chunksize)


def _draw_summary(summary, scores_ax, rate_ax, *, frequency, start=None, end=None, failure=None):
    """Draw the same score/rate pair for overview and component-grid plots."""
    # Missing hours remain gaps, not apparent zero-anomaly observations.
    bins = (pd.date_range(start.floor(frequency), end, freq=frequency, inclusive='left')
            if start is not None and end is not None
            else pd.date_range(summary.index.min(), summary.index.max(), freq=frequency))
    plotted = summary.reindex(bins)
    bin_label = 'Hourly' if frequency == 'h' else f'{frequency} bin'
    scores_ax.fill_between(plotted.index, plotted['minimum'], plotted['maximum'],
                           color='#7aa6c2', alpha=0.3, label=f'{bin_label} min–max')
    scores_ax.plot(plotted.index, plotted['mean'], color='#22658c', label=f'{bin_label} mean')
    scores_ax.set_ylabel('Decision score\n(lower = more anomalous)')
    width = pd.Timedelta(f'1{frequency}' if frequency == 'h' else frequency) / pd.Timedelta(days=1)
    if all(level in plotted for level in SEVERITY_THRESHOLDS):
        bottom = np.zeros(len(plotted))
        for level in SEVERITY_THRESHOLDS:
            percent = 100 * plotted[level] / plotted['count']
            rate_ax.bar(plotted.index, percent, bottom=bottom, width=width,
                        align='edge', color=SEVERITY_COLORS[level], label=level)
            bottom += percent.fillna(0).to_numpy()
        rate_ax.legend(loc='upper left', fontsize=8, ncols=3)
    else:
        rate_ax.bar(plotted.index, plotted['anomaly_percent'], width=width, align='edge', color='#c43b3b')
    rate_ax.set(ylabel='Observations flagged (%)', xlabel='Timestamp', ylim=(0, 100))
    locator = AutoDateLocator()
    rate_ax.xaxis.set_major_locator(locator)
    rate_ax.xaxis.set_major_formatter(ConciseDateFormatter(locator))
    for axis in (scores_ax, rate_ax):
        axis.grid(axis='y', alpha=0.2)
    if start is not None and end is not None:
        rate_ax.set_xlim(start, end)
    if failure is not None:
        failure_start, failure_end, description = failure
        for axis in (scores_ax, rate_ax):
            axis.axvspan(pd.Timestamp(failure_start), pd.Timestamp(failure_end),
                         color='#e6a23c', alpha=0.18, label='Reported failure interval')
            axis.axvline(pd.Timestamp(failure_start), color='#a56816', linestyle='--', linewidth=0.8, alpha=0.15)
            axis.axvline(pd.Timestamp(failure_end), color='#a56816', linestyle='--', linewidth=0.8, alpha=0.15)
    scores_ax.legend(loc='best', fontsize=8, ncols=2)
    count = int(summary['count'].sum())
    percent = 100 * summary['flagged'].sum() / count
    return count, percent, bin_label


def plot_component_grid(
    results_root: str | Path, output_path: str | Path, *, split: str = 'test',
    frequency: str = DEFAULT_PLOT_FREQUENCY, start=None, end=None, failure=None, title: str = '',
    show_all_failures: bool = False,
) -> Path:
    """Compare each component's saved predictions over a shared period."""
    splits = (('train', 'validation', 'test') if split == 'full' else
              ('validation', 'test') if split == 'all' else (split,))
    models = load_model_set(results_root, filename=f'{splits[0]}_models.json')['models']
    for part in splits[1:]:
        if load_model_set(results_root, filename=f'{part}_models.json')['models'] != models:
            raise ValueError('Splits use different model sets; regenerate predictions together before combining them')
    failure_windows = FAILURE_WINDOWS_V2 if split == 'dataset' else FAILURE_WINDOWS
    panels = {**models, 'consensus': 'Final prediction'}
    figure = Figure(figsize=(6 * len(panels), 7), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, len(panels), sharex=True, squeeze=False)
    for column, (component, component_id) in enumerate(panels.items()):
        is_final = component == 'consensus'
        if column and not is_final:
            axes[0, column].sharey(axes[0, 0])
        if column:
            axes[1, column].sharey(axes[1, 0])
        score_column = 'consensus_score' if is_final else 'decision_score'
        flag_column = 'final_anomaly' if is_final else 'is_anomaly'
        summary = pd.concat([
            aggregate_scores(Path(results_root) / component / f'{part}_predictions.csv',
                             frequency=frequency, start=start, end=end,
                             score_column=score_column, flag_column=flag_column)
            for part in splits
        ]).sort_index()
        scores_ax, rate_ax = axes[:, column]
        count, percent, _ = _draw_summary(
            summary, scores_ax, rate_ax, frequency=frequency,
            start=start, end=end, failure=failure)
        if show_all_failures:
            for number, (left, right, _) in failure_windows.items():
                left, right = pd.Timestamp(left), pd.Timestamp(right)
                if right < summary.index.min() or left > summary.index.max():
                    continue
                for axis in (scores_ax, rate_ax):
                    axis.axvspan(left, right, color='#e6a23c', alpha=0.22)
                    axis.axvline(left, color='#a56816', linestyle='--', linewidth=0.9, alpha=0.15)
                    axis.axvline(right, color='#a56816', linestyle='--', linewidth=0.9, alpha=0.15)
                scores_ax.text(left, 0.98, f' F{number}', transform=scores_ax.get_xaxis_transform(),
                               va='top', fontsize=9, color='#805010')
        scores_ax.set_title(f'{component_id}\n{count:,} observations · {percent:.2f}% {'final flags' if is_final else 'model flags'}', fontsize=11)
        if is_final:
            scores_ax.set_ylabel('Consensus score\n(abnormal models incl. system)')
            scores_ax.set_ylim(-0.1, len(models) + 0.1)
            scores_ax.set_yticks(range(len(models) + 1))
            for level, threshold in SEVERITY_THRESHOLDS.items():
                scores_ax.axhline(threshold, color=SEVERITY_COLORS[level], linestyle=':', linewidth=0.8, alpha=0.7)
            rate_ax.set_ylabel('Consensus severity (%)')
            rate_ax.set_xlabel('Weak=1 · Medium=2 · Critical≥3; final alarm still requires system')
        elif column:
            scores_ax.axhline(DECISION_THRESHOLD, color='#c43b3b', linestyle=':', alpha=0.5)
            scores_ax.set_ylabel('')
            rate_ax.set_ylabel('')
    heading = title or f'{split.title()} · all components · hourly summary'
    if show_all_failures:
        labels = ('MetroPT2: F1 · F2' if split == 'dataset' else
                  'F1 downstream air leak · F2 air-dryer leak · F3 compressor oil leak')
        heading += (f'\nKnown failures (orange): {labels}'
                    '\nRed bars outside these intervals are flags outside the supplied failure labels')
    figure.suptitle(heading, fontsize=12)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150, format='png')
    figure.clear()
    return output


def plot_failure_windows(
    results_root: str | Path, output_dir: str | Path, *, failure_id: int | None = None,
    context_hours: float = DEFAULT_CONTEXT_HOURS, bin_minutes: int = DEFAULT_BIN_MINUTES, split: str = 'test',
) -> list[Path]:
    """Plot every trained component's scores and flags for each failure window."""
    windows = FAILURE_WINDOWS_V2 if split == 'dataset' else FAILURE_WINDOWS
    if failure_id is not None and failure_id not in windows:
        raise ValueError(f'No failure {failure_id} for {split}')
    selected = windows if failure_id is None else {failure_id: windows[failure_id]}
    context = pd.Timedelta(hours=context_hours)
    paths = []
    for number, failure in selected.items():
        failure_start, failure_end, description = failure
        start = pd.Timestamp(failure_start) - context
        end = pd.Timestamp(failure_end) + context
        frequency = f'{bin_minutes}min'
        output = plot_component_grid(
            results_root, Path(output_dir) / f'failure_{number}_anomalies.png',
            frequency=frequency, start=start, end=end, failure=failure, split=split,
            title=f'Failure {number}: {description}\n{failure_start} to {failure_end}\n'
                  f'{bin_minutes}-minute bins · flags over displayed window, including context',
        )
        paths.append(output)
    return paths

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-root', type=Path, default=ROOT / DEFAULT_RESULTS_ROOT,
                        help='Root containing component result directories')
    group = parser.add_mutually_exclusive_group()
    parser.add_argument('--split', choices=('train', 'validation', 'test', 'both', 'all', 'full', 'dataset'), default=DEFAULT_PLOT_SPLIT,
                        help='Overview split: full combines train/validation/test; all combines validation/test (default)')
    group.add_argument('--failures', action='store_true', help='Plot reported failure windows (two for dataset, three for original splits)')
    group.add_argument('--failure', type=int, choices=FAILURE_WINDOWS, help='Plot one failure (dataset: 1 or 2; original: 1, 2 or 3)')
    parser.add_argument('--context-hours', type=float, default=DEFAULT_CONTEXT_HOURS, help='Context before/after each failure (default: 2)')
    parser.add_argument('--bin-minutes', type=int, default=DEFAULT_BIN_MINUTES, help='Failure plot resolution (default: 1 minute)')
    args = parser.parse_args()
    report_splits = (('train', 'validation', 'test') if args.split == 'full' else
                     ('validation', 'test') if args.split in ('all', 'both') else (args.split,))
    for report_split in report_splits:
        if (args.results_root / 'consensus' / f'{report_split}_predictions.csv').exists():
            print_severity_evaluation(args.results_root, report_split)
    timing_split = 'dataset' if args.split == 'dataset' else 'test'
    timing_path = args.results_root / 'consensus' / f'{timing_split}_predictions.csv'
    if timing_path.exists():
        windows, lps_references = events_for_split(timing_split)
        if args.failure is not None:
            if args.failure not in windows:
                parser.error(f'No failure {args.failure} for {timing_split}')
            windows = {args.failure: windows[args.failure]}
        if args.split not in ('train', 'validation') or args.failures or args.failure is not None:
            print_failure_metrics(timing_path, windows, lps_references)
    if args.failures or args.failure is not None:
        for path in plot_failure_windows(
            args.results_root, args.results_root / 'failures',
            failure_id=args.failure, context_hours=args.context_hours, bin_minutes=args.bin_minutes,
            split='dataset' if args.split == 'dataset' else 'test',
        ):
            print(f'Saved {path}')
        return
    splits = ('validation', 'test') if args.split == 'both' else (args.split,)
    for split in splits:
        path = plot_component_grid(args.results_root,
                                   args.results_root / f'{split}_components.png', split=split,
                                   show_all_failures=True,
                                   title=('Full train + validation + test timeline · hourly summary'
                                          if split == 'full' else 'Full validation + test timeline · hourly summary'
                                          if split == 'all' else f'{split.title()} timeline · hourly summary'))
        print(f'Saved {path}')

if __name__ == '__main__':
    main()
