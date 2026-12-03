"""Regression tests with a real SQL database and HTTP dependency overrides."""
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ai_service.api.routes import predictions, xfs_events
from ai_service.database.init_db import get_db_session
from ai_service.database.models import Base, XfsDeviceMetric, Prediction
from ai_service.ml.model_manager import ModelManager
from ai_service.utils.config import AppConfig


class AsyncSessionAdapter:
    def __init__(self, session):
        self.session = session
    async def execute(self, *args, **kwargs):
        return self.session.execute(*args, **kwargs)
    def add(self, row):
        self.session.add(row)
    async def flush(self):
        self.session.flush()
    async def commit(self):
        self.session.commit()
    async def __aenter__(self):
        return self
    async def __aexit__(self, *args):
        if args[0]:
            self.session.rollback()


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine('sqlite://', connect_args={'check_same_thread': False},
                                    poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)
        self.adapter = AsyncSessionAdapter(self.session)
        app = FastAPI()
        app.state.model_manager = ModelManager(AppConfig())
        app.include_router(predictions.router, prefix='/predictions')
        app.include_router(xfs_events.router, prefix='/xfs')
        async def db():
            yield self.adapter
        app.dependency_overrides[get_db_session] = db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        self.session.close()
        self.engine.dispose()

    def seed(self, uid='A', device='pinpad', device_id='p1', count=10):
        for i in range(count):
            self.session.add(XfsDeviceMetric(
                timestamp=datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(hours=i, minutes=1 if device_id == 'p2' else 0),
                terminal_uid=uid, device_type=device, device_id=device_id,
                pinpad_battery_level=80-i, cash_dispenser_fill_level=20+i,
                card_reader_error_count=2, card_reader_transaction_count=100))
        self.session.commit()

    def test_create_persist_read_filter(self):
        self.seed()
        result = self.client.post('/predictions/predict', json={
            'terminal_uid': 'A', 'device_type': 'pinpad', 'horizon_hours': 12})
        self.assertEqual(result.status_code, 200, result.text)
        prediction = result.json()
        self.assertAlmostEqual(prediction['predicted_value'], 59)
        self.assertIsNone(prediction['confidence'])
        self.assertEqual(prediction['device_id'], 'p1')
        rows = self.client.get('/predictions/terminals/A').json()
        self.assertEqual(rows, [prediction])
        self.assertEqual(self.client.get('/predictions/all?terminal_uid=A&device_type=pinpad&prediction_type=battery').json(), rows)
        self.assertEqual(self.client.get('/predictions/all?terminal_uid=B').json(), [])

    def test_missing_insufficient_and_unsupported(self):
        for payload in [{'terminal_uid': '605007', 'device_type': 'pinpad'},
                        {'terminal_uid': 'A', 'device_type': 'scanner'}]:
            self.assertEqual(self.client.post('/predictions/predict', json=payload).status_code, 422)
        self.seed(count=9)
        self.assertEqual(self.client.post('/predictions/predict', json={
            'terminal_uid': 'A', 'device_type': 'pinpad'}).status_code, 422)
        self.assertEqual(self.session.query(Prediction).count(), 0)

    def test_device_and_terminal_isolation(self):
        self.seed(count=5)
        self.seed(uid='B')
        self.seed(device_id='p2', count=5)
        response = self.client.post('/predictions/predict', json={'terminal_uid': 'A', 'device_type': 'pinpad'})
        self.assertIn('specify device_id', response.json()['detail'])
        response = self.client.post('/predictions/predict', json={'terminal_uid': 'A', 'device_type': 'pinpad', 'device_id': 'p1'})
        self.assertEqual(response.status_code, 422)

    def test_forecast_horizon_no_write_and_limits(self):
        self.seed()
        result = self.client.get('/predictions/terminals/A/forecast?device_type=pinpad&horizon_hours=24')
        self.assertEqual(result.status_code, 200, result.text)
        self.assertAlmostEqual(result.json()['data'][0]['predicted_value'], 47)
        self.assertEqual(self.session.query(Prediction).count(), 0)
        for url in ['/predictions/all?limit=-1', '/predictions/terminals/A?limit=0',
                    '/predictions/terminals/A/forecast?device_type=pinpad&horizon_hours=0']:
            self.assertEqual(self.client.get(url).status_code, 422)

    def test_card_reader_uses_errors_not_measurement_count(self):
        self.seed(device='card_reader')
        response = self.client.post('/predictions/predict', json={'terminal_uid': 'A', 'device_type': 'card_reader'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertAlmostEqual(response.json()['predicted_value'], 2.2)

    def test_metrics_batch_automatically_saves_prediction(self):
        metrics = [{'timestamp': f'2026-11-01T{i:02}:00:00Z', 'terminal_uid': 'BATCH',
                    'device_type': 'pinpad', 'device_id': 'p1', 'pinpad_battery_level': 80-i}
                   for i in range(10)]
        with patch('ai_service.database.init_db.get_session_factory', return_value=lambda: self.adapter):
            response = self.client.post('/xfs/metrics/batch', json={'metrics': metrics})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['predictions_created'], 1)
        self.assertEqual(len(self.client.get('/predictions/terminals/BATCH').json()), 1)

    def test_no_model_returns_503(self):
        self.client.app.state.model_manager = None
        result = self.client.post('/predictions/predict', json={'terminal_uid': 'A', 'device_type': 'pinpad'})
        self.assertEqual(result.status_code, 503)

    def test_qr_and_display_trends_are_calculated_and_saved_from_metrics(self):
        for device, rate_field in [('scanner', 'scanner_scan_failure_rate'), ('display', None), ('nfc_reader', None)]:
            metrics = []
            for hour in range(10):
                row = {'terminal_uid': 'TREND', 'device_id': device + '_1', 'device_type': device,
                       'timestamp': f'2026-11-01T{hour:02}:00:00Z'}
                if rate_field:
                    row[rate_field] = .01 + hour * .001
                elif device == 'display':
                    row['raw_metrics'] = {'display_error_count': 10 + hour,
                                          'display_sample_count': 1000, 'synthetic': True}
                else:
                    row['raw_metrics'] = {'nfc_error_count': 10 + hour,
                                          'nfc_transaction_count': 1000, 'synthetic': True}
                metrics.append(row)
            with patch('ai_service.database.init_db.get_session_factory', return_value=lambda: self.adapter):
                response = self.client.post('/xfs/metrics/batch', json={'metrics': metrics})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['predictions_created'], 1, response.text)
            response = self.client.get(f'/predictions/terminals/TREND/forecast?device_type={device}&horizon_hours=24')
            self.assertEqual(response.status_code, 200, response.text)
            row = response.json()['data'][0]
            self.assertAlmostEqual(row['current_value'], 1.9)
            self.assertAlmostEqual(row['predicted_value'], 4.3)
            self.assertIsNone(row['confidence'])
            saved = self.client.get(f'/predictions/all?terminal_uid=TREND&device_type={device}').json()
            self.assertEqual(len(saved), 1)

    def test_display_missing_counters_and_qr_insufficient_history_are_rejected(self):
        for i in range(9):
            for device in ('scanner', 'display', 'nfc_reader'):
                self.session.add(XfsDeviceMetric(timestamp=datetime(2026, 11, 1)+timedelta(hours=i),
                    terminal_uid='INVALID', device_type=device, device_id='d1',
                    scanner_scan_failure_rate=.02,
                    raw_metrics={'display_error_count': 2, 'display_sample_count': 0}))
        self.session.commit()
        for device in ('scanner', 'display', 'nfc_reader'):
            response = self.client.post('/predictions/predict', json={'terminal_uid':'INVALID', 'device_type':device})
            self.assertEqual(response.status_code, 422, response.text)
        self.assertEqual(self.session.query(Prediction).count(), 0)


if __name__ == '__main__':
    unittest.main()
