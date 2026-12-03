"""Run the production forecast route locally, or exercise it over real HTTP.

    python demo_forecast.py --serve
    python demo_forecast.py --base-url http://127.0.0.1:8051

All demonstration cases use invented synthetic terminal histories.
"""
import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def create_demo_app():
    from fastapi import FastAPI
    from ai_service.api.routes.device_forecast import router
    app = FastAPI(title='TCM AI Forecast Demo', description=(
        'Production forecast endpoint with the saved model. '
        'Standalone demonstration: database, uploads and live terminal collection are not started.'))
    app.include_router(router, prefix='/api/v1/devices', tags=['device-forecast'])

    @app.get('/api/v1/health')
    def health():
        return {'status': 'healthy', 'mode': 'forecast_demo', 'database_enabled': False}

    return app


def make_cases(uid):
    sample = ROOT / 'data/synthetic-xfs/SYNTH-0001.xfs.txt'
    if not sample.exists():
        raise ValueError('Generate demo logs first: python device_forecast.py generate')
    groups = {}
    for line in sample.read_text(encoding='utf-8').splitlines():
        device = re.search(r'\bdevice_id=(\S+)', line)
        if device:
            groups.setdefault(device[1], []).append(line)

    def history(device, end_index=-1):
        lines = groups[device]
        end_index = end_index if end_index >= 0 else len(lines) - 1
        selected = lines[max(0, end_index - 6):end_index + 1]
        original_end = datetime.fromisoformat(selected[-1].split()[0])
        end = datetime.now(timezone.utc).replace(microsecond=0)
        result = []
        for line in selected:
            original, content = line.split(' ', 1)
            timestamp = end + (datetime.fromisoformat(original) - original_end)
            result.append(timestamp.isoformat() + ' ' + re.sub(r'terminal_uid=\S+', f'terminal_uid={uid}', content))
        return result

    failure_index = max(index for index, line in enumerate(groups['ptr_1']) if 'WFS_PTR_DEVHWERROR' in line)
    cases = [
        ('normal_history', 'synthetic', history('cdm_1')),
        ('degrading_history', 'synthetic', history('pin_1')),
        ('already_failed', 'synthetic', history('ptr_1', failure_index)),
        ('insufficient_history', 'synthetic', history('cdm_1')[-1:]),
    ]
    return [(name, source, {'terminal_uid': uid, 'timezone': 'Europe/Moscow', 'messages': lines})
            for name, source, lines in cases]


def call(base, endpoint, payload=None):
    data = json.dumps(payload).encode('utf-8') if payload is not None else None
    request = Request(base.rstrip('/') + endpoint, data=data,
                      headers={'Content-Type': 'application/json'} if data is not None else {})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f'HTTP {error.code}: {error.read().decode("utf-8", errors="replace")}') from error
    except URLError as error:
        raise RuntimeError(f'Cannot reach {base}. Start python demo_forecast.py --serve in another terminal. {error.reason}') from error


def run(base, uid, output):
    health = call(base, '/api/v1/health')
    print('Health:', json.dumps(health))
    print('SYNTHETIC cases are invented histories, NOT live terminal measurements.')
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for name, source, request in make_cases(uid):
        response = call(base, '/api/v1/devices/forecast', request)
        (output / f'{name}.request.json').write_text(json.dumps(request, indent=2, ensure_ascii=False), encoding='utf-8')
        (output / f'{name}.response.json').write_text(json.dumps(response, indent=2, ensure_ascii=False), encoding='utf-8')
        devices = response['devices']
        summary = {'case': name, 'source': source, 'terminal_uid': uid,
                   'parsed_events': response['parsed_events'],
                   'forecast_status': response['forecast_status'],
                   'devices': [{key: device[key] for key in ('device_id', 'observed_state', 'risk_score', 'forecast_status')}
                               for device in devices]}
        results.append(summary)
        print(json.dumps(summary, ensure_ascii=False))
    # Behavioral assertions exercise the live endpoint, rather than assuming expected scores.
    by_name = {row['case']: row for row in results}
    normal = by_name['normal_history']['devices'][0]
    degrading = by_name['degrading_history']['devices'][0]
    assert normal['risk_score'] is not None and degrading['risk_score'] is not None
    assert degrading['risk_score'] > normal['risk_score'], 'Demo histories no longer demonstrate risk ordering'
    failed = by_name['already_failed']['devices'][0]
    assert failed['observed_state'] == 'failure' and failed['risk_score'] is None
    assert by_name['insufficient_history']['devices'][0]['risk_score'] is None
    (output / 'summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'PASS: HTTP demonstration completed. Requests and responses: {output}')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8051)
    parser.add_argument('--base-url', default='http://127.0.0.1:8051')
    parser.add_argument('--terminal-uid', default='SYNTH-DEMO-0001')
    parser.add_argument('--output', type=Path, default=ROOT / 'data/demo-forecast')
    args = parser.parse_args()
    if args.serve:
        import uvicorn
        uvicorn.run(create_demo_app(), host=args.host, port=args.port)
    else:
        run(args.base_url, args.terminal_uid, args.output)


if __name__ == '__main__':
    main()
