"""Database-backed forecasts; histories are isolated by terminal and device."""
from dataclasses import asdict
from datetime import datetime, timezone
from uuid import uuid4
import math

import pandas as pd
from sqlalchemy import select
from ai_service.database.models import Prediction, XfsDeviceMetric

METRICS = {
    'pinpad': ('pinpad_battery_level', 'battery_level', 'battery'),
    'cash_dispenser': ('cash_dispenser_fill_level', 'fill_level', 'fill_level'),
    'card_reader': ('card_reader_error_count', 'error_count', 'read_failure_rate'),
    'scanner': ('scanner_scan_failure_rate', 'error_rate', 'scan_failure_rate'),
    'display': ('raw_metrics', 'error_rate', 'display_error_rate'),
    'nfc_reader': ('raw_metrics', 'error_rate', 'nfc_read_failure_rate'),
}


def metric_value(row, source):
    value = getattr(row, source)
    if row.device_type in ('display', 'nfc_reader'):
        raw = value if isinstance(value, dict) else {}
        prefix = 'display' if row.device_type == 'display' else 'nfc'
        errors = raw.get(f'{prefix}_error_count')
        samples = raw.get('display_sample_count' if prefix == 'display' else 'nfc_transaction_count')
        if (type(errors) is not int or type(samples) is not int
                or samples <= 0 or not 0 <= errors <= samples):
            return None
        value = errors / samples
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if row.device_type in ('scanner', 'display', 'nfc_reader') and not 0 <= value <= 1:
        return None
    return value


def prediction_response(row):
    forecast_timestamp = row.forecast_timestamp
    if forecast_timestamp is not None and forecast_timestamp.tzinfo is None:
        forecast_timestamp = forecast_timestamp.replace(tzinfo=timezone.utc)
    return dict(prediction_id=row.id, terminal_uid=row.terminal_uid,
                device_type=row.device_type, device_id=row.device_id,
                prediction_type=row.prediction_type, predicted_value=row.predicted_value,
                confidence=row.confidence, forecast_timestamp=forecast_timestamp,
                explanation=row.explanation,
                risk_level=(row.prediction_data or {}).get('risk_level'),
                current_value=(row.prediction_data or {}).get('current_value'),
                source_timestamp=(row.prediction_data or {}).get('source_timestamp'),
                method=(row.prediction_data or {}).get('method'),
                recommendation=(row.prediction_data or {}).get('recommendation'))


async def calculate_prediction(session, manager, terminal_uid, device_type,
                               device_id=None, horizon_hours=168, persist=True):
    terminal_uid = terminal_uid.strip()
    if not terminal_uid or terminal_uid.lower() == 'unknown':
        raise ValueError('A concrete terminal_uid is required')
    if device_type not in METRICS:
        raise ValueError('Supported device types: ' + ', '.join(METRICS))
    query = select(XfsDeviceMetric).where(
        XfsDeviceMetric.terminal_uid == terminal_uid,
        XfsDeviceMetric.device_type == device_type)
    if device_id is None:
        ids = (await session.execute(select(XfsDeviceMetric.device_id).where(
            XfsDeviceMetric.terminal_uid == terminal_uid,
            XfsDeviceMetric.device_type == device_type).distinct())).scalars().all()
        if len(ids) > 1:
            raise ValueError('Multiple devices found; specify device_id')
        if not ids:
            raise ValueError(f'No metric history for terminal {terminal_uid}, device {device_type}')
        device_id = ids[0]
    query = query.where(XfsDeviceMetric.device_id == device_id)
    rows = list(reversed((await session.execute(query.order_by(
        XfsDeviceMetric.timestamp.desc()).limit(1000))).scalars().all()))
    source, column, prediction_type = METRICS[device_type]
    valid = [row for row in rows if metric_value(row, source) is not None]
    if device_type in ('pinpad', 'cash_dispenser'):
        valid = [row for row in valid if 0 <= getattr(row, source) <= 100]
    if device_type in ('pinpad', 'cash_dispenser', 'scanner', 'display', 'nfc_reader'):
        if len(valid) < 10 or valid[-1].timestamp <= valid[0].timestamp:
            raise ValueError(f'Insufficient history for {terminal_uid}/{device_type}/{device_id}: '
                             f'{len(valid)} valid measurements; need at least 10 over a nonzero time span')
    elif (not valid or (valid[-1].card_reader_transaction_count or 0) <= 0
          or not 0 <= valid[-1].card_reader_error_count <= valid[-1].card_reader_transaction_count):
        raise ValueError('Card reader requires observed error_count and a positive transaction_count')
    history = pd.DataFrame([{'timestamp': row.timestamp, column: metric_value(row, source)}
                            for row in valid])
    latest = valid[-1]
    metrics = {'transaction_count': latest.card_reader_transaction_count,
               'error_count': latest.card_reader_error_count,
               'magnetic_head_hours': latest.card_reader_magnetic_head_hours or 0}
    result = manager.predict(terminal_uid, device_type, device_id,
                             historical_data=history, metrics=metrics,
                             forecast_hours=horizon_hours, use_cache=False)
    if result is None:
        raise ValueError('Unable to calculate forecast from the available measurements')
    details = asdict(result)
    details['forecast_date'] = result.forecast_date.isoformat()
    details['device_id'] = device_id or ''
    details['source_timestamp'] = latest.timestamp.isoformat()
    details['method'] = 'rule_based'
    row = Prediction(id=str(uuid4()), timestamp=datetime.now(timezone.utc),
                     terminal_uid=terminal_uid, device_type=device_type,
                     device_id=device_id or '', prediction_type=prediction_type,
                     predicted_value=float(result.predicted_value), confidence=None,
                     forecast_timestamp=result.forecast_date,
                     explanation=result.explanation, prediction_data=details, status='active')
    if persist:
        session.add(row)
        await session.flush()
    return row
