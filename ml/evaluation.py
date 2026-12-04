"""Evaluate documented failures, severity and outside-failure alarm rates from saved predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .config import FAILURE_WINDOWS, FAILURE_WINDOWS_V2, LPS_REFERENCES, LPS_REFERENCES_V2
    from .config import SEVERITY_THRESHOLDS, DECISION_THRESHOLD, DEFAULT_CHUNKSIZE, FAILURE_EPISODE_GAP, EARLY_WARNING_MINUTES
    from .consensus import consensus_severity
    from .data_extractor import parse_timestamps
    from .utils import load_model_set
else:
    from config import FAILURE_WINDOWS, FAILURE_WINDOWS_V2, LPS_REFERENCES, LPS_REFERENCES_V2
    from config import SEVERITY_THRESHOLDS, DECISION_THRESHOLD, DEFAULT_CHUNKSIZE, FAILURE_EPISODE_GAP, EARLY_WARNING_MINUTES
    from consensus import consensus_severity
    from data_extractor import parse_timestamps
    from utils import load_model_set


def evaluate_failures(path, failures, lps_references, chunksize=DEFAULT_CHUNKSIZE):
    """Match each failure to its first overlapping final-anomaly episode.

    False predictions or observation gaps over one minute end an episode.
    Earlier episodes that ended before the failure are not credited as warnings.
    Delay is alert minus documented onset; LPS lead is activation minus alert.
    Only episodes overlapping the documented interval are associated with it.
    """
    episodes = []
    first = last = None
    observed = {number: 0 for number in failures}
    previous_flag = False
    gap = pd.Timedelta(FAILURE_EPISODE_GAP)
    for chunk in pd.read_csv(path, usecols=['timestamp', 'final_anomaly'], chunksize=chunksize):
        if chunk.empty:
            continue
        times = parse_timestamps(chunk.timestamp)
        for number, (start, end, _) in failures.items():
            observed[number] += int(((times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end))).sum())
        if first is None:
            first = times[0]
        flags = chunk.final_anomaly.to_numpy(dtype=bool)
        positions = np.flatnonzero(flags)
        if len(positions):
            breaks = np.flatnonzero((np.diff(positions) > 1) |
                                   ((times[positions[1:]] - times[positions[:-1]]) > gap)) + 1
            for group in np.split(positions, breaks):
                left, right = times[group[0]], times[group[-1]]
                if group[0] == 0 and previous_flag and left - last <= gap:
                    episodes[-1][1] = right
                else:
                    episodes.append([left, right])
        previous_flag = bool(flags[-1])
        last = times[-1]
    results = []
    for number, (start, end, _) in failures.items():
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        match = next(((left, right) for left, right in episodes
                      if left <= end and right >= start), None)
        alert = match[0] if match else None
        lps, note = lps_references.get(number, (None, 'No LPS reference supplied'))
        lps = pd.Timestamp(lps) if lps is not None else None
        lead = (lps - alert).total_seconds() / 60 if lps is not None and alert is not None else None
        success = bool(match) if observed[number] else None
        results.append({
            'failure': number, 'documented_onset': start, 'documented_end': end,
            'model_alert': alert, 'successful_detection': success,
            'detection_delay_minutes': (alert - start).total_seconds() / 60 if match else None,
            'lps_activation': lps, 'lps_note': note, 'lps_lead_minutes': lead,
            'early_operational_warning': (lead >= EARLY_WARNING_MINUTES if lead is not None else False)
                                         if lps is not None and success is not None else None,
        })
    return results


def print_failure_metrics(path, failures, lps_references):
    """Print overlap, onset delay, and >=120-minute warning for documented events."""
    rows = evaluate_failures(Path(path), failures, lps_references)
    print('Failure evaluation — saved final consensus predictions')
    print('Alerts are matched by overlap with the documented interval; gaps >1 minute break an episode.')
    for row in rows:
        def yes_no(value):
            return 'N/A' if value is None else 'Yes' if value else 'No'
        delay = row['detection_delay_minutes']
        lead = row['lps_lead_minutes']
        print(f"F{row['failure']} | documented onset: {row['documented_onset']}")
        print(f"  Successful detection: {yes_no(row['successful_detection'])}")
        print('  Detection delay: ' + (f'{delay:+.2f} min (negative = early)' if delay is not None else 'N/A'))
        print(f"  Model alert: {row['model_alert'] if row['model_alert'] is not None else 'none associated'}")
        print(f"  LPS activation: {row['lps_activation'] if row['lps_activation'] is not None else 'N/A'} — {row['lps_note']}")
        timing = (f"{abs(lead):.2f} min {'before' if lead >= 0 else 'after'} LPS"
                  if lead is not None else 'N/A (no LPS reference or no associated alert)')
        print(f'  Operational warning timing: {timing}', flush=True)
        if row['successful_detection'] is None:
            print('  No predictions within the documented interval; not evaluable.')
    return rows


def events_for_split(split):
    return ((FAILURE_WINDOWS_V2, LPS_REFERENCES_V2) if split == 'dataset'
            else (FAILURE_WINDOWS, LPS_REFERENCES))


def evaluate_severity(results_root, split, chunksize=DEFAULT_CHUNKSIZE):
    root = Path(results_root)
    models = load_model_set(root, filename=f'{split}_models.json')['models']
    failures = {} if split in ('train', 'validation') else events_for_split(split)[0]
    alarm_rows, failure_rows = [], []
    for model in [*models, 'consensus']:
        collective = model == 'consensus'
        score_column = 'consensus_score' if collective else 'decision_score'
        thresholds = SEVERITY_THRESHOLDS if collective else {'Weak': DECISION_THRESHOLD}
        outside_rows = 0
        outside_alarms = dict.fromkeys(thresholds, 0)
        stats = {number: {'rows': 0, 'max_score': None, 'first': dict.fromkeys(thresholds)} for number in failures}
        columns = ['timestamp', score_column]
        for chunk in pd.read_csv(root / model / f'{split}_predictions.csv', usecols=columns, chunksize=chunksize):
            timestamps = parse_timestamps(chunk.timestamp)
            # Larger anomaly_score always means more anomalous. Keep decision_score
            # untouched in model files; negate it only in the evaluation summary.
            scores = chunk[score_column].to_numpy()
            anomaly_scores = scores if collective else -scores
            masks = {level: (scores >= limit if collective else scores < limit)
                     for level, limit in thresholds.items()}
            inside = np.zeros(len(chunk), dtype=bool)
            for number, (start, end, _) in failures.items():
                selected = (timestamps >= pd.Timestamp(start)) & (timestamps <= pd.Timestamp(end))
                inside |= selected
                stat = stats[number]
                stat['rows'] += int(selected.sum())
                if selected.any():
                    value = float(anomaly_scores[selected].max())
                    stat['max_score'] = value if stat['max_score'] is None else max(value, stat['max_score'])
                for level, mask in masks.items():
                    hits = timestamps[selected & mask]
                    if stat['first'][level] is None and len(hits):
                        stat['first'][level] = hits[0]
            outside_rows += int((~inside).sum())
            for level, mask in masks.items():
                outside_alarms[level] += int((~inside & mask).sum())
        for level in SEVERITY_THRESHOLDS:
            applicable = level in thresholds
            numerator = outside_alarms.get(level)
            alarm_rows.append({'split': split, 'model': model, 'severity_threshold': level,
                               'applicable': applicable, 'threshold': thresholds.get(level),
                               'comparison': '>=' if collective else '<',
                               'score_definition': 'consensus_count' if collective else 'decision_score',
                               'outside_observations': outside_rows, 'outside_alarm_observations': numerator,
                               'outside_failure_alarm_ratio': numerator / outside_rows if applicable and outside_rows else None})
        for number, stat in stats.items():
            maximum = stat['max_score']
            reached = ([level for level in thresholds if stat['first'][level] is not None])
            highest = (str(consensus_severity([maximum])[0]) if collective else
                       'Weak' if reached else 'Normal') if maximum is not None else None
            for level in SEVERITY_THRESHOLDS:
                failure_rows.append({'split': split, 'failure': f'F{number}', 'model': model,
                                     'severity_threshold': level, 'applicable': level in thresholds,
                                     'reached': stat['first'].get(level) is not None if level in thresholds and stat['rows'] else None,
                                     'first_detection': stat['first'].get(level),
                                     'highest_severity': highest, 'maximum_anomaly_score': maximum,
                                     'score_definition': 'consensus_count' if collective else '-decision_score',
                                     'observations': stat['rows']})
    alarms, events = pd.DataFrame(alarm_rows), pd.DataFrame(failure_rows)
    output = root / 'evaluation'
    output.mkdir(parents=True, exist_ok=True)
    alarms.to_csv(output / f'{split}_outside_failure_alarms.csv', index=False)
    events.to_csv(output / f'{split}_failure_severity.csv', index=False)
    return alarms, events


def print_severity_evaluation(results_root, split):
    alarms, events = evaluate_severity(results_root, split)
    print(f'\n{split}: outside-failure alarm ratio (alarm observations / scored outside observations)')
    for _, row in alarms.loc[alarms.applicable].iterrows():
        ratio = row.outside_failure_alarm_ratio
        value = f'{100*ratio:.4f}%' if pd.notna(ratio) else 'N/A (no observations)'
        print(f"  {row.model} {row.severity_threshold}: {value}")
    if len(events):
        print('Documented failure severities (first threshold crossing within each interval):')
        for _, row in events.loc[(events.model == 'consensus') & events.applicable].iterrows():
            first = row.first_detection if pd.notna(row.first_detection) else 'not reached'
            print(f"  {row.failure} {row.severity_threshold}: {first}; maximum count={row.maximum_anomaly_score}")
    print('Medium/Critical are collective model-count levels; individual-model entries are N/A.')
    return alarms, events
