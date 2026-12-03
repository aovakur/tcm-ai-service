"""Offline data preparation, synthetic XFS generation, training and prediction CLI."""
import argparse
import json
import random
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

from ai_service.ml.device_forecast import normalize_lines, read_events, write_events, train, predict, identity


def generate(output, terminals=24, days=21, seed=42):
    """Simulated state trajectories, never passed off as field observations."""
    rng = random.Random(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    events = []
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for number in range(terminals):
        uid = f'SYNTH-{number + 1:04d}'
        lines = []
        for service, kind, fault in [
            ('CDM', 'cash_dispenser', 'WFS_ERR_CDM_CASHUNITERROR'),
            ('IDC', 'card_reader', 'WFS_ERR_IDC_MEDIAJAM'),
            ('PTR', 'receipt_printer', 'WFS_ERR_PTR_PAPEROUT'),
            ('PIN', 'pinpad', 'WFS_ERR_HARDWARE_ERROR'),
        ]:
            load = rng.uniform(0.7, 1.5)
            baseline = rng.uniform(50, 180)
            phase, remaining = 'normal', rng.randint(16, 60)
            for hour in range(days * 24):
                remaining -= 1
                if remaining <= 0:
                    phase = {'normal': 'degrading', 'degrading': 'failure', 'failure': 'normal'}[phase]
                    remaining = rng.randint(16, 65) if phase == 'normal' else rng.randint(3, 12) if phase == 'degrading' else rng.randint(1, 4)
                timestamp = (start + timedelta(hours=hour)).isoformat()
                latency = max(1, baseline + rng.gauss(0, 30) + (rng.uniform(80, 280) * load if phase == 'degrading' else 0))
                level = 'Info'
                state = f'WFS_{service}_DEVONLINE'
                extra = ''
                if phase == 'degrading':
                    level = 'Warning' if rng.random() < 0.7 else 'Info'
                    if service == 'PTR':
                        extra = 'WFS_PTR_PAPERLOW'
                elif phase == 'failure':
                    level, state, extra = 'Error', f'WFS_{service}_DEVHWERROR', fault
                # Normal slow responses and harmless warnings reduce trivial separation.
                if phase == 'normal' and rng.random() < 0.06:
                    latency += rng.uniform(80, 250)
                    level = 'Warning'
                lines.append(f'{timestamp} [1] [{level}] terminal_uid={uid} device_id={service.lower()}_1 '
                             f'{kind} WFS_INF_{service}_STATUS {state} {extra} latency_ms={latency:.1f}')
        lines.sort()
        path = output / f'{uid}.xfs.txt'
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')
        events.extend(normalize_lines(lines, uid, 'synthetic', path.name))
    write_events(output / 'events.jsonl', events)
    manifest = {'source': 'synthetic', 'seed': seed, 'terminals': terminals, 'days': days,
                'events': len(events), 'generator_version': 1,
                'notice': 'Invented XFS-like trace format; not a vendor trace or real failure dataset.'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def prepare(directory, uid, output, timezone_name):
    identity(uid)
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError('Log directory does not exist')
    if any(part.lower() == 'gcsmonitoring' for part in directory.parts) or (directory / 'GCSMonitoring').exists():
        raise ValueError('Shared GCSMonitoring logs cannot be assigned one UID. Use a directory belonging to one terminal, with an explicitly verified terminal UID')
    events, files = [], []
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.suffix.lower() not in ('.txt', '.log', '.0'):
            continue
        content = path.read_bytes()
        try:
            lines = content.decode('utf-8-sig').splitlines()
        except UnicodeDecodeError:
            lines = content.decode('cp1251').splitlines()
        # Shell dates are local DD.MM.YYYY; preserve the line number and normalize the date.
        import re
        def shell_date(match):
            return datetime.strptime(match.group(1), '%d.%m.%Y %H:%M:%S').isoformat(' ')
        lines = [re.sub(r'^\[(\d{2}\.\d{2}\.\d{4} \d{2}:\d{2}:\d{2})\]', shell_date, line) for line in lines]
        parsed = normalize_lines(lines, uid, 'real', str(path.relative_to(directory)), timezone_name)
        events.extend(parsed)
        files.append({'file': str(path.relative_to(directory)), 'lines': len(lines), 'parsed': len(parsed)})
    write_events(output, events)
    report = {'terminal_uid': uid, 'files': files, 'events': len(events),
              'devices': dict(Counter(e['device_type'] for e in events)),
              'states': dict(Counter(e['observed_state'] for e in events)),
              'naive_timestamp_timezone': timezone_name,
              'notice': 'Unknown states are not healthy labels; UID supplied by operator, not inferred.'}
    Path(output).with_suffix('.report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    gen = commands.add_parser('generate')
    gen.add_argument('--output', default='data/synthetic-xfs')
    gen.add_argument('--terminals', type=int, default=24)
    gen.add_argument('--days', type=int, default=21)
    gen.add_argument('--seed', type=int, default=42)
    prep = commands.add_parser('prepare')
    prep.add_argument('--log-dir', required=True)
    prep.add_argument('--terminal-uid', required=True)
    prep.add_argument('--output', default='data/real-events.jsonl')
    prep.add_argument('--timezone', default='Europe/Moscow')
    fit = commands.add_parser('train')
    fit.add_argument('--events', required=True)
    fit.add_argument('--model', default='models/device_forecast.joblib')
    fit.add_argument('--window-hours', type=int, default=6)
    fit.add_argument('--horizon-hours', type=int, default=6)
    pred = commands.add_parser('predict')
    pred.add_argument('--events', required=True)
    pred.add_argument('--terminal-uid', required=True)
    pred.add_argument('--model', default='models/device_forecast.joblib')
    args = parser.parse_args()
    if args.command == 'generate':
        if args.terminals < 1 or args.days < 1:
            parser.error('terminals and days must be positive')
        result = generate(args.output, args.terminals, args.days, args.seed)
    elif args.command == 'prepare':
        result = prepare(args.log_dir, args.terminal_uid, args.output, args.timezone)
    elif args.command == 'train':
        if args.window_hours < 2 or args.horizon_hours < 1:
            parser.error('window must be >= 2 hours and horizon >= 1 hour')
        result = train(read_events(args.events), args.model, args.window_hours, args.horizon_hours)
    else:
        import joblib
        events = [e for e in read_events(args.events) if e['terminal_uid'] == args.terminal_uid]
        result = predict(events, joblib.load(args.model), args.terminal_uid)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
