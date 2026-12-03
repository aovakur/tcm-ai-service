import asyncio
import tempfile
import unittest
from io import BytesIO
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, patch

from ai_service.ml.device_forecast import (
    normalize_lines, observed_state, build_samples, features, predict, train, read_events,
)
from ai_service.parsers.log_parser import XfsLogParser
from device_forecast import generate, prepare


class ForecastTests(unittest.TestCase):
    def line(self, hour=0, uid='ATM-1', state='WFS_PTR_DEVONLINE'):
        timestamp = (datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(hours=hour)).isoformat()
        return f'{timestamp} [Info] terminal_uid={uid} device_id=receipt_1 WFS_INF_PTR_STATUS {state}'

    def test_binding_and_service_identity(self):
        event = normalize_lines([self.line()], 'ATM-1')[0]
        self.assertEqual((event['terminal_uid'], event['device_type'], event['device_id']),
                         ('ATM-1', 'receipt_printer', 'receipt_1'))
        with self.assertRaises(ValueError):
            normalize_lines([self.line()], 'ATM-2')

    def test_hardware_not_inferred_from_application_exception(self):
        self.assertEqual(observed_state('Fatal BadImageFormatException'), 'unknown')
        self.assertEqual(observed_state('WFS_ERR_PTR_SEQUENCEINVALID'), 'unknown')
        self.assertEqual(observed_state('WFS_PTR_PAPERLOW WFS_PTR_DEVONLINE'), 'warning')
        self.assertEqual(observed_state('WFS_ERR_PTR_PAPEROUT'), 'failure')

    def test_explicit_info_level_not_error_substring(self):
        event = XfsLogParser().parse_log_line(self.line() + ' encryption_errors=0')
        self.assertEqual(event.severity.value, 'info')

    def test_legacy_timezone_and_encoding(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'legacy.txt'
            path.write_bytes('2025-01-01 12:00:00 [Info] устройство'.encode('cp1251'))
            self.assertEqual(len(XfsLogParser().parse_log_file(path, 'ATM-1')), 1)
            normalized = normalize_lines(['2025-01-01 12:00:00 [Info]'], 'ATM-1')
            self.assertEqual(normalized[0]['timestamp'], '2025-01-01T09:00:00+00:00')

    def test_future_target_and_censored_tail(self):
        events = normalize_lines([self.line(i, state='WFS_PTR_DEVHWERROR' if i == 10 else 'WFS_PTR_DEVONLINE')
                                  for i in range(20)], 'ATM-1')
        samples = build_samples(events)
        early = next(s for s in samples if s['timestamp'] == events[4]['timestamp'])
        self.assertEqual(early['target'], 1)
        self.assertEqual(early['features'][1], 0)
        self.assertLessEqual(max(s['timestamp'] for s in samples), events[13]['timestamp'])

    def test_unknown_future_and_gaps_are_not_healthy_labels(self):
        events = normalize_lines([self.line(i) for i in range(20)], 'ATM-1')
        for event in events[7:]:
            event['observed_state'] = 'unknown'
        self.assertEqual(build_samples(events), [])
        events = normalize_lines([self.line(i) for i in [0, 1, 2, 3, 4, 12, 13, 14]], 'ATM-1')
        self.assertEqual(build_samples(events), [])

    def test_devices_and_terminals_do_not_mix(self):
        events = normalize_lines([self.line(i) for i in range(20)], 'ATM-1')
        other = normalize_lines([self.line(i, uid='ATM-2') for i in range(20)], 'ATM-2')
        self.assertEqual(len(build_samples(events + other)), 2 * len(build_samples(events)))
        with self.assertRaises(ValueError):
            predict(events + other, {}, 'ATM-1')

    def test_synthetic_train_holdout_and_predict(self):
        import joblib
        with tempfile.TemporaryDirectory() as folder:
            generate(folder, terminals=8, days=5)
            events = read_events(Path(folder) / 'events.jsonl')
            path = Path(folder) / 'forecast.joblib'
            report = train(events, path)
            self.assertFalse(set(report['train_terminals']) & set(report['test_terminals']))
            self.assertEqual(report['training_sources'], ['synthetic'])
            uid = report['test_terminals'][0]
            results = predict([e for e in events if e['terminal_uid'] == uid], joblib.load(path), uid)
            self.assertEqual(len(results), 4)
            self.assertTrue(all(r['experimental'] for r in results))

    def test_unlabelled_logs_prepare_without_invented_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'input'
            source.mkdir()
            (source / 'synthetic.txt').write_text(
                '2025-01-01 12:00:00 [Error] BadImageFormatException', encoding='utf-8')
            report = prepare(source, 'SYNTH-TEST', Path(folder) / 'events.jsonl', 'UTC')
            self.assertEqual(len(report['files']), 1)
            self.assertGreater(report['events'], 0)
            self.assertEqual(report['states'].get('normal', 0), 0)

    def test_shared_monitoring_directory_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / 'GCSMonitoring').mkdir()
            with self.assertRaises(ValueError):
                prepare(Path(folder),
                        'ATM-1', Path(folder) / 'events.jsonl', 'Europe/Moscow')

    def test_api_preserves_errors_and_rejects_mixed_uid(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from ai_service.api.routes import log_upload, device_forecast
        app = FastAPI()
        app.include_router(log_upload.router)
        app.include_router(device_forecast.router)
        client = TestClient(app)
        with patch.object(log_upload, '_store_events', new_callable=AsyncMock) as store:
            response = client.post('/analyze', json={'terminal_uid': 'ATM-1', 'log_type': 'xfs',
                                                    'messages': [self.line()]})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['events'][0]['device_id'], 'receipt_1')
            store.assert_awaited_once()
            self.assertEqual(client.post('/analyze', json={'terminal_uid': 'ATM-2', 'log_type': 'xfs',
                             'messages': [self.line()]}).status_code, 400)
            self.assertEqual(client.post('/analyze', json={'terminal_uid': 'ATM-1', 'log_type': 'bad',
                             'messages': [self.line()]}).status_code, 400)
            response = client.post('/upload', data={'terminal_uid': 'ATM-1', 'log_type': 'xfs'},
                                   files={'file': ('../../unsafe.log', self.line().encode())})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['terminal_uid'], 'ATM-1')
        with patch.object(device_forecast, 'MODEL_PATH', Path('missing-test-model.joblib')):
            self.assertEqual(client.post('/forecast', json={'terminal_uid': 'ATM-1',
                             'messages': [self.line()]}).status_code, 503)

    def test_async_database_storage_preserves_device_binding(self):
        from ai_service.api.routes.log_upload import _store_events
        session = AsyncMock()
        from unittest.mock import MagicMock
        session.add = MagicMock()
        context = MagicMock()
        context.__aenter__ = AsyncMock(return_value=session)
        context.__aexit__ = AsyncMock(return_value=False)
        with patch('ai_service.database.init_db.get_session_factory', return_value=lambda: context):
            event = XfsLogParser().parse_log_line(self.line())
            asyncio.run(_store_events('ATM-1', 'xfs', [event]))
            session.commit.assert_awaited_once()
            row = session.add.call_args.args[0]
            self.assertEqual(row.terminal_uid, 'ATM-1')
            self.assertEqual(row.event_metadata['device_id'], 'receipt_1')


if __name__ == '__main__':
    unittest.main()
