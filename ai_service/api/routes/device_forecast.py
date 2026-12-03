"""Forecast from a terminal's timestamped XFS history, without trusting a caller model path."""
from functools import lru_cache
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from ai_service.ml.device_forecast import normalize_lines, predict

router = APIRouter()
MODEL_PATH = Path(__file__).resolve().parents[3] / 'models' / 'device_forecast.joblib'


class ForecastRequest(BaseModel):
    terminal_uid: str = Field(..., min_length=1, max_length=100)
    messages: List[str] = Field(..., min_length=1, max_length=20000)
    timezone: str = 'Europe/Moscow'


@lru_cache(maxsize=1)
def load_artifact(path, modified_ns):
    import joblib
    return joblib.load(path)


@router.post('/forecast')
def forecast(request: ForecastRequest):
    try:
        events = normalize_lines(request.messages, request.terminal_uid, naive_timezone=request.timezone)
        if not events:
            raise ValueError('No timestamped XFS events found')
        model_path = MODEL_PATH if MODEL_PATH.exists() else MODEL_PATH.parent.parent / 'model_defaults' / MODEL_PATH.name
        if not model_path.exists():
            raise HTTPException(status_code=503, detail='Train device_forecast.py first')
        artifact = load_artifact(str(model_path), model_path.stat().st_mtime_ns)
        devices = predict(events, artifact, request.terminal_uid)
        return {'terminal_uid': request.terminal_uid, 'devices': devices,
                'parsed_events': len(events),
                'unassigned_events': sum(e['device_type'] == 'unknown' for e in events),
                'forecast_status': 'device_results' if devices else 'no_identified_device_history',
                'notice': artifact['report']['limitation']}
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
