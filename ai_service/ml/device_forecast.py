"""Terminal/device isolated forecasting. Only explicitly observed states are targets."""

import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_service.parsers.log_parser import XfsLogParser

DEVICES = {'CDM': 'cash_dispenser', 'IDC': 'card_reader',
           'PTR': 'receipt_printer', 'PIN': 'pinpad', 'CIM': 'cash_acceptor',
           'BCR': 'scanner'}
FEATURE_NAMES = ['event_count', 'error_rate', 'warning_rate', 'recent_error_rate',
                 'latency_mean', 'latency_last', 'latency_delta', 'warning_state']


def utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace('Z', '+00:00'))
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def identity(uid):
    if not uid or not uid.strip() or uid.strip().lower() == 'unknown':
        raise ValueError('A concrete terminal_uid is required')
    return uid.strip()


def observed_state(line):
    """Unknown is intentional: an application error does not prove hardware failure."""
    upper = line.upper()
    if re.search(r'\bWFS_(?:ERR_(?:(?:CDM|CIM)_CASHUNITERROR|IDC_MEDIAJAM|PTR_(?:PAPEROUT|PAPERJAMMED|MEDIAJAMMED)|HARDWARE_ERROR)|(?:STAT|CDM|IDC|PTR|PIN|CIM|BCR)_(?:DEVHWERROR|DEVOFFLINE|DEVPOWEROFF|DEVNODEVICE|MEDIAJAMMED|PAPEROUT))\b', upper):
        return 'failure'
    if re.search(r'\bWFS_(?:PTR_PAPERLOW|CDM_CULOW|CIM_CUHIGH)\b', upper):
        return 'warning'
    if re.search(r'\bWFS_(?:STAT|CDM|IDC|PTR|PIN|CIM|BCR)_DEVONLINE\b', upper):
        return 'normal'
    return 'unknown'


def normalize_lines(lines, terminal_uid, source='real', source_file=None, naive_timezone='Europe/Moscow'):
    from zoneinfo import ZoneInfo
    terminal_uid = identity(terminal_uid)
    parser = XfsLogParser()
    events = []
    for number, line in enumerate(lines, 1):
        event = parser.parse_log_line(line, terminal_uid=terminal_uid)
        if event is None:
            continue
        timestamp = event.timestamp
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=ZoneInfo(naive_timezone))
        latency = re.search(r'\blatency_ms=(\d+(?:\.\d+)?)', line, re.I)
        events.append({
            'timestamp': utc(timestamp).isoformat(), 'terminal_uid': terminal_uid,
            'device_type': event.device_type, 'device_id': event.device_id,
            'severity': event.severity.value, 'event_code': event.event_code,
            'error_code': event.error_code, 'observed_state': observed_state(line),
            'latency_ms': float(latency.group(1)) if latency else None,
            'source': source, 'source_file': source_file, 'source_line': number,
        })
    return events


def read_events(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_events(path, events):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as stream:
        for event in events:
            stream.write(json.dumps(event, ensure_ascii=False) + '\n')


def grouped_events(events):
    groups = defaultdict(list)
    seen = set()
    for event in events:
        identity(event['terminal_uid'])
        key = (event['terminal_uid'], event['device_type'], event['device_id'])
        if event['device_type'] == 'unknown' or not event['device_id']:
            continue
        fingerprint = (*key, event['timestamp'], event.get('event_code'), event.get('source_line'), event.get('source_file'))
        if fingerprint not in seen:
            groups[key].append(event)
            seen.add(fingerprint)
    for group in groups.values():
        group.sort(key=lambda row: utc(row['timestamp']))
    return groups


def features(history):
    if not history:
        raise ValueError('No device history')
    count = len(history)
    recent = history[len(history) // 2:]
    latencies = [e['latency_ms'] for e in history if e.get('latency_ms') is not None]
    return [count,
            sum(e['severity'] in ('error', 'critical') for e in history) / count,
            sum(e['severity'] == 'warning' for e in history) / count,
            sum(e['severity'] in ('error', 'critical') for e in recent) / len(recent),
            sum(latencies) / len(latencies) if latencies else -1,
            latencies[-1] if latencies else -1,
            latencies[-1] - latencies[0] if len(latencies) > 1 else 0,
            int(history[-1]['observed_state'] == 'warning')]


def build_samples(events, window_hours=6, horizon_hours=6, max_gap_hours=2):
    """Past-only features, future-only targets; censor gaps and unfinished horizons."""
    samples = []
    for key, group in grouped_events(events).items():
        for index, event in enumerate(group):
            now = utc(event['timestamp'])
            if event['observed_state'] not in ('normal', 'warning'):
                continue
            start, end = now - timedelta(hours=window_hours), now + timedelta(hours=horizon_hours)
            history = [e for e in group[:index + 1] if utc(e['timestamp']) >= start]
            if len(history) < 3 or utc(history[0]['timestamp']) > start + timedelta(hours=max_gap_hours):
                continue
            future = [e for e in group[index + 1:] if utc(e['timestamp']) <= end]
            # Require an explicit state observation at/after the horizon, not merely an error-free log.
            coverage = next((e for e in group[index + 1:] if utc(e['timestamp']) >= end
                             and e['observed_state'] != 'unknown'), None)
            if coverage is None or utc(coverage['timestamp']) > end + timedelta(hours=max_gap_hours):
                continue
            observed = [event] + [e for e in future if e['observed_state'] != 'unknown'] + [coverage]
            if any(utc(b['timestamp']) - utc(a['timestamp']) > timedelta(hours=max_gap_hours)
                   for a, b in zip(observed, observed[1:])):
                continue
            samples.append({'terminal_uid': key[0], 'device_type': key[1], 'device_id': key[2],
                            'timestamp': event['timestamp'], 'source': event['source'],
                            'features': features(history),
                            'target': int(any(e['observed_state'] == 'failure' for e in future))})
    return samples


def train(events, model_path, window_hours=6, horizon_hours=6):
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.metrics import classification_report, average_precision_score
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline

    samples = build_samples(events, window_hours, horizon_hours)
    terminals = sorted({s['terminal_uid'] for s in samples})
    if len(terminals) < 3:
        raise ValueError('Training requires labelled histories from at least 3 terminals; real unknown states are not labels')
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42).split(
        samples, groups=[s['terminal_uid'] for s in samples]))
    training, testing = [samples[i] for i in train_idx], [samples[i] for i in test_idx]
    for partition in (training, testing):
        if {s['target'] for s in partition} != {0, 1}:
            raise ValueError('Both failure and non-failure examples are required in train and held-out terminals')
    model = make_pipeline(DictVectorizer(sparse=False), RandomForestClassifier(
        n_estimators=120, max_depth=8, min_samples_leaf=8, class_weight='balanced',
        random_state=42, n_jobs=2))
    model.fit([model_features(s) for s in training], [s['target'] for s in training])
    scores = model.predict_proba([model_features(s) for s in testing])[:, 1]
    targets = [s['target'] for s in testing]
    report = {
        'training_sources': sorted({s['source'] for s in training}),
        'evaluation_sources': sorted({s['source'] for s in testing}),
        'validation': 'held_out_terminals', 'window_hours': window_hours,
        'horizon_hours': horizon_hours, 'train_samples': len(training), 'test_samples': len(testing),
        'train_terminals': sorted({s['terminal_uid'] for s in training}),
        'test_terminals': sorted({s['terminal_uid'] for s in testing}),
        'failure_prevalence': sum(targets) / len(targets),
        'average_precision': float(average_precision_score(targets, scores)),
        'classification': classification_report(targets, scores >= 0.5, output_dict=True, zero_division=0),
        'limitation': 'Synthetic evaluation does not establish real-world accuracy. Scores are uncalibrated.',
    }
    artifact = {'model': model, 'report': report, 'version': 1,
                'trained_device_types': sorted({s['device_type'] for s in training})}
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, path)
    path.with_suffix('.report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def model_features(sample):
    # Terminal UID/device ID/provenance/time are deliberately excluded from model inputs.
    return {**dict(zip(FEATURE_NAMES, sample['features'])), 'device_type': sample['device_type']}


def predict(events, artifact, terminal_uid):
    terminal_uid = identity(terminal_uid)
    if any(e['terminal_uid'] != terminal_uid for e in events):
        raise ValueError('Mixed terminal identities in prediction request')
    report = artifact['report']
    results = []
    for key, group in grouped_events(events).items():
        latest = group[-1]
        now = utc(latest['timestamp'])
        history = [e for e in group if utc(e['timestamp']) >= now - timedelta(hours=report['window_hours'])]
        ready = (len(history) >= 3 and key[1] in artifact['trained_device_types']
                 and latest['observed_state'] in ('normal', 'warning')
                 and utc(history[0]['timestamp']) <= now - timedelta(hours=report['window_hours'] - 2)
                 and all(utc(b['timestamp']) - utc(a['timestamp']) <= timedelta(hours=2)
                         for a, b in zip(history, history[1:])))
        score = None
        if ready:
            row = {'features': features(history), 'device_type': key[1]}
            score = float(artifact['model'].predict_proba([model_features(row)])[0, 1])
        results.append({'terminal_uid': key[0], 'device_type': key[1], 'device_id': key[2],
                        'as_of': latest['timestamp'], 'observed_state': latest['observed_state'],
                        'horizon_hours': report['horizon_hours'], 'risk_score': score,
                        'forecast_status': 'available' if ready else 'insufficient_history_or_current_failure',
                        'training_sources': report['training_sources'],
                        'experimental': report['training_sources'] != ['real'],
                        'evidence_codes': sorted({e['error_code'] for e in history if e.get('error_code')})})
    return results
