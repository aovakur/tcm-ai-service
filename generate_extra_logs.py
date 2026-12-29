"""Generate synthetic XFS logs for terminals 600000-600050 (~1000 logs each)."""
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path


def generate(output_dir, start_uid=600000, count=51, logs_per_terminal=1000, seed=123):
    rng = random.Random(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    devices = [
        ('CDM', 'cash_dispenser', 'WFS_ERR_CDM_CASHUNITERROR'),
        ('IDC', 'card_reader', 'WFS_ERR_IDC_MEDIAJAM'),
        ('PTR', 'receipt_printer', 'WFS_ERR_PTR_PAPEROUT'),
        ('PIN', 'pinpad', 'WFS_ERR_HARDWARE_ERROR'),
    ]

    all_events = []
    start = datetime(2025, 6, 1, tzinfo=timezone.utc)

    for i in range(count):
        uid = f'{start_uid + i}'
        lines = []

        for service, kind, fault in devices:
            baseline = rng.uniform(40, 150)
            error_rate = rng.uniform(0.02, 0.15)
            warning_rate = rng.uniform(0.05, 0.12)

            for _ in range(logs_per_terminal // len(devices)):
                offset_seconds = rng.randint(0, 30 * 24 * 3600)
                timestamp = start + timedelta(seconds=offset_seconds)

                roll = rng.random()
                if roll < error_rate:
                    level = 'Error'
                    state = f'WFS_{service}_DEVHWERROR'
                    extra = fault
                elif roll < error_rate + warning_rate:
                    level = 'Warning'
                    state = f'WFS_{service}_DEVONLINE'
                    extra = 'WFS_PTR_PAPERLOW' if service == 'PTR' else ''
                else:
                    level = 'Info'
                    state = f'WFS_{service}_DEVONLINE'
                    extra = ''

                latency = max(1, baseline + rng.gauss(0, 25))
                ts_str = timestamp.isoformat()

                line = (
                    f'{ts_str} [1] [{level}] terminal_uid={uid} '
                    f'device_id={service.lower()}_1 {kind} '
                    f'WFS_INF_{service}_STATUS {state} {extra} '
                    f'latency_ms={latency:.1f}'
                )
                lines.append((timestamp, line))

        lines.sort(key=lambda x: x[0])
        lines = [l for _, l in lines]

        path = output / f'{uid}.xfs.txt'
        path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

        for idx, line in enumerate(lines):
            import re
            m = re.search(r'\[(Info|Warning|Error)\]', line)
            level = m.group(1) if m else 'Info'
            parts = line.split()
            timestamp_str = parts[0]

            terminal_uid = ''
            device_id = ''
            device_type = ''
            event_code = None
            error_code = None
            latency_ms = None

            for part in parts:
                if part.startswith('terminal_uid='):
                    terminal_uid = part.split('=', 1)[1]
                elif part.startswith('device_id='):
                    device_id = part.split('=', 1)[1]
                elif part.startswith('latency_ms='):
                    latency_ms = float(part.split('=', 1)[1])

            if 'cdm' in line.lower():
                device_type = 'cash_dispenser'
            elif 'idc' in line.lower() or 'card_reader' in line.lower():
                device_type = 'card_reader'
            elif 'ptr' in line.lower() or 'receipt_printer' in line.lower():
                device_type = 'receipt_printer'
            elif 'pin' in line.lower() or 'pinpad' in line.lower():
                device_type = 'pinpad'
            else:
                device_type = 'unknown'

            inf_codes = [p for p in parts if p.startswith('WFS_INF_')]
            err_codes = [p for p in parts if p.startswith('WFS_ERR_')]
            if inf_codes:
                event_code = inf_codes[0]
            if err_codes:
                error_code = err_codes[0]

            observed_state = 'offline' if level == 'Error' else ('warning' if level == 'Warning' else 'online')

            event = {
                'timestamp': timestamp_str,
                'terminal_uid': terminal_uid,
                'device_type': device_type,
                'device_id': device_id,
                'severity': level.lower(),
                'event_code': event_code,
                'error_code': error_code,
                'observed_state': observed_state,
                'latency_ms': latency_ms,
                'source': 'synthetic',
                'source_file': f'{uid}.xfs.txt',
                'source_line': idx + 1,
            }
            all_events.append(event)

    events_path = output / 'events_600000.jsonl'
    with open(events_path, 'w', encoding='utf-8') as f:
        for event in all_events:
            f.write(json.dumps(event, ensure_ascii=False) + '\n')

    manifest = {
        'source': 'synthetic',
        'seed': seed,
        'terminals': count,
        'uid_range': [start_uid, start_uid + count - 1],
        'logs_per_terminal': logs_per_terminal,
        'events': len(all_events),
        'generator_version': 2,
        'notice': 'Invented XFS-like trace format for terminals 600000-600050; not a vendor trace or real failure dataset.',
    }
    (output / 'manifest_600000.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

    print(f"Generated {count} terminals ({start_uid}-{start_uid + count - 1})")
    print(f"Total events: {len(all_events)}")
    print(f"Output: {output}")
    return manifest


if __name__ == '__main__':
    generate('data/synthetic-xfs', start_uid=600000, count=51, logs_per_terminal=1000, seed=123)
