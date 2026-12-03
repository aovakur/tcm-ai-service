"""
XFS Events API routes - Receive events from server
"""

from fastapi import APIRouter, HTTPException, Depends, Request
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime, timedelta

from loguru import logger

router = APIRouter()


async def get_app_state(request: Request):
    """Dependency to access FastAPI app state"""
    return request.app.state


class XfsMetricBatch(BaseModel):
    """Batch of XFS metrics"""
    metrics: List[Dict[str, Any]]


class XfsEventBatch(BaseModel):
    """Batch of XFS events"""
    events: List[Dict[str, Any]]


@router.post("/metrics/batch")
async def receive_metrics(
    batch: XfsMetricBatch,
    state = Depends(get_app_state),
):
    """
    Receive batch of XFS device metrics from server
    """
    try:
        from ai_service.database.models import XfsDeviceMetric
        from ai_service.database.init_db import get_session_factory
        from ai_service.ml.model_manager import ModelManager

        session_factory = get_session_factory()
        model_manager: Optional[ModelManager] = getattr(state, 'model_manager', None)

        async with session_factory() as session:
            for metric_data in batch.metrics:
                metric = XfsDeviceMetric(
                    timestamp=datetime.fromisoformat(metric_data['timestamp'].replace('Z', '+00:00')),
                    terminal_uid=metric_data['terminal_uid'],
                    device_type=metric_data['device_type'],
                    device_id=metric_data.get('device_id', ''),
                    status=metric_data.get('status'),
                    health_score=metric_data.get('health_score'),
                    pinpad_battery_level=metric_data.get('pinpad_battery_level'),
                    pinpad_battery_voltage=metric_data.get('pinpad_battery_voltage'),
                    pinpad_encryption_errors=metric_data.get('pinpad_encryption_errors', 0),
                    pinpad_button_errors=metric_data.get('pinpad_button_errors', 0),
                    pinpad_temperature=metric_data.get('pinpad_temperature'),
                    cash_dispenser_fill_level=metric_data.get('cash_dispenser_fill_level'),
                    cash_dispenser_cassette_count=metric_data.get('cash_dispenser_cassette_count'),
                    cash_dispenser_cassette_levels=metric_data.get('cash_dispenser_cassette_levels'),
                    cash_dispenser_jam_count=metric_data.get('cash_dispenser_jam_count', 0),
                    cash_dispenser_transaction_count=metric_data.get('cash_dispenser_transaction_count', 0),
                    cash_dispenser_sensor_errors=metric_data.get('cash_dispenser_sensor_errors', 0),
                    cash_dispenser_temperature=metric_data.get('cash_dispenser_temperature'),
                    card_reader_error_count=metric_data.get('card_reader_error_count', 0),
                    card_reader_jam_count=metric_data.get('card_reader_jam_count', 0),
                    card_reader_transaction_count=metric_data.get('card_reader_transaction_count', 0),
                    card_reader_read_failure_rate=metric_data.get('card_reader_read_failure_rate'),
                    card_reader_magnetic_head_hours=metric_data.get('card_reader_magnetic_head_hours'),
                    card_reader_temperature=metric_data.get('card_reader_temperature'),
                    receipt_printer_paper_level=metric_data.get('receipt_printer_paper_level'),
                    receipt_printer_print_count=metric_data.get('receipt_printer_print_count', 0),
                    receipt_printer_temperature=metric_data.get('receipt_printer_temperature'),
                    receipt_printer_head_wear=metric_data.get('receipt_printer_head_wear'),
                    receipt_printer_motor_errors=metric_data.get('receipt_printer_motor_errors', 0),
                    scanner_error_count=metric_data.get('scanner_error_count', 0),
                    scanner_transaction_count=metric_data.get('scanner_transaction_count', 0),
                    scanner_scan_failure_rate=metric_data.get('scanner_scan_failure_rate'),
                    scanner_laser_hours=metric_data.get('scanner_laser_hours'),
                    scanner_temperature=metric_data.get('scanner_temperature'),
                    raw_metrics=metric_data.get('raw_metrics'),
                    event_log=metric_data.get('event_log'),
                )
                session.add(metric)

            await session.commit()

        predictions_created = 0
        prediction_warnings = []
        if model_manager:
            from ai_service.ml.prediction_service import calculate_prediction
            devices = {(m['terminal_uid'], m['device_type'], m.get('device_id', ''))
                       for m in batch.metrics}
            for terminal_uid, device_type, device_id in sorted(devices):
                try:
                    async with session_factory() as session:
                        await calculate_prediction(session, model_manager, terminal_uid,
                                                   device_type, device_id)
                        await session.commit()
                    predictions_created += 1
                except ValueError as exc:
                    prediction_warnings.append({'terminal_uid': terminal_uid,
                                                'device_type': device_type,
                                                'device_id': device_id, 'reason': str(exc)})
                except Exception:
                    logger.exception('Metrics saved but prediction could not be persisted')
                    prediction_warnings.append({'terminal_uid': terminal_uid,
                                                'device_type': device_type,
                                                'device_id': device_id,
                                                'reason': 'Prediction failed; retry POST /api/v1/predictions/predict'})
        else:
            prediction_warnings.append({'reason': 'Prediction models are unavailable'})

        logger.info(f"Received {len(batch.metrics)} metrics")

        return {
            "status": "success",
            "received": len(batch.metrics),
            "predictions_created": predictions_created,
            "prediction_warnings": prediction_warnings,
        }

    except Exception as e:
        logger.error(f"Error receiving metrics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/events/batch")
async def receive_events(batch: XfsEventBatch):
    """
    Receive batch of XFS device events from server
    """
    try:
        from ai_service.database.models import XfsDeviceEvent
        from ai_service.database.init_db import get_session_factory

        session_factory = get_session_factory()

        async with session_factory() as session:
            for event_data in batch.events:
                event = XfsDeviceEvent(
                    timestamp=datetime.fromisoformat(event_data['timestamp'].replace('Z', '+00:00')),
                    terminal_uid=event_data['terminal_uid'],
                    device_type=event_data['device_type'],
                    device_id=event_data.get('device_id', ''),
                    event_type=event_data.get('event_type', 'unknown'),
                    event_code=event_data.get('event_code'),
                    severity=event_data.get('severity'),
                    event_data=event_data.get('event_data'),
                    description=event_data.get('description'),
                    transaction_type=event_data.get('transaction_type'),
                    amount=event_data.get('amount'),
                    currency=event_data.get('currency'),
                )
                session.add(event)

            await session.commit()

        logger.info(f"Received {len(batch.events)} events")

        return {
            "status": "success",
            "received": len(batch.events),
        }

    except Exception as e:
        logger.error(f"Error receiving events: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/devices/{terminal_uid}/{device_type}/history")
async def get_device_history(
    terminal_uid: str,
    device_type: str,
    device_id: Optional[str] = None,
    hours: int = 24,
    limit: int = 1000,
):
    """
    Get historical metrics for a device from database
    """
    try:
        from ai_service.database.models import XfsDeviceMetric
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import desc, text

        session_factory = get_session_factory()

        async with session_factory() as session:
            query = text("""
                SELECT timestamp, terminal_uid, device_type, device_id,
                       status, health_score,
                       pinpad_battery_level, pinpad_battery_voltage,
                       pinpad_encryption_errors, pinpad_button_errors, pinpad_temperature,
                       cash_dispenser_fill_level, cash_dispenser_cassette_count,
                       cash_dispenser_jam_count, cash_dispenser_transaction_count,
                       card_reader_error_count, card_reader_jam_count,
                       card_reader_transaction_count, card_reader_read_failure_rate,
                       receipt_printer_paper_level, receipt_printer_print_count,
                       scanner_error_count, scanner_transaction_count
                FROM xfs_device_metrics
                WHERE terminal_uid = :terminal_uid
                  AND device_type = :device_type
                  AND timestamp >= NOW() - (CAST(:hours AS INTEGER) * INTERVAL '1 hour')
                ORDER BY timestamp DESC
                LIMIT :limit
            """)

            result = await session.execute(query, {
                'terminal_uid': terminal_uid,
                'device_type': device_type,
                'hours': hours,
                'limit': limit,
            })

            rows = result.fetchall()
            history = []
            for row in rows:
                history.append({
                    'timestamp': row[0].isoformat() if row[0] else None,
                    'terminal_uid': row[1],
                    'device_type': row[2],
                    'device_id': row[3],
                    'status': row[4],
                    'health_score': row[5],
                    'pinpad_battery_level': row[6],
                    'pinpad_battery_voltage': row[7],
                    'pinpad_encryption_errors': row[8],
                    'pinpad_button_errors': row[9],
                    'pinpad_temperature': row[10],
                    'cash_dispenser_fill_level': row[11],
                    'cash_dispenser_cassette_count': row[12],
                    'cash_dispenser_jam_count': row[13],
                    'cash_dispenser_transaction_count': row[14],
                    'card_reader_error_count': row[15],
                    'card_reader_jam_count': row[16],
                    'card_reader_transaction_count': row[17],
                    'card_reader_read_failure_rate': row[18],
                    'receipt_printer_paper_level': row[19],
                    'receipt_printer_print_count': row[20],
                    'scanner_error_count': row[21],
                    'scanner_transaction_count': row[22],
                })

        return {
            "terminal_uid": terminal_uid,
            "device_type": device_type,
            "device_id": device_id,
            "hours": hours,
            "records": len(history),
            "data": history,
        }

    except Exception as e:
        logger.error(f"Error getting device history: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/devices/{terminal_uid}/all")
async def get_all_device_history(
    terminal_uid: str,
    device_type: Optional[str] = None,
    hours: int = 24,
    limit: int = 1000,
):
    """
    Get historical metrics for all devices of a terminal
    """
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()

        async with session_factory() as session:
            if device_type:
                query = text("""
                    SELECT timestamp, terminal_uid, device_type, device_id,
                           status, health_score
                    FROM xfs_device_metrics
                    WHERE terminal_uid = :terminal_uid
                      AND device_type = :device_type
                      AND timestamp >= NOW() - (CAST(:hours AS INTEGER) * INTERVAL '1 hour')
                    ORDER BY timestamp DESC
                    LIMIT :limit
                """)
                params = {'terminal_uid': terminal_uid, 'device_type': device_type, 'hours': hours, 'limit': limit}
            else:
                query = text("""
                    SELECT timestamp, terminal_uid, device_type, device_id,
                           status, health_score
                    FROM xfs_device_metrics
                    WHERE terminal_uid = :terminal_uid
                      AND timestamp >= NOW() - (CAST(:hours AS INTEGER) * INTERVAL '1 hour')
                    ORDER BY timestamp DESC
                    LIMIT :limit
                """)
                params = {'terminal_uid': terminal_uid, 'hours': hours, 'limit': limit}

            result = await session.execute(query, params)
            rows = result.fetchall()

            history = []
            for row in rows:
                history.append({
                    'timestamp': row[0].isoformat() if row[0] else None,
                    'terminal_uid': row[1],
                    'device_type': row[2],
                    'device_id': row[3],
                    'status': row[4],
                    'health_score': row[5],
                })

        return {
            "terminal_uid": terminal_uid,
            "device_type": device_type,
            "hours": hours,
            "records": len(history),
            "data": history,
        }

    except Exception as e:
        logger.error(f"Error getting device history: {e}")
        raise HTTPException(status_code=500, detail=str(e))
