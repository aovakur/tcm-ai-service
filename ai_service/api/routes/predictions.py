"""Calculate forecasts from device history and retrieve persisted predictions."""
from datetime import datetime
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from ai_service.database.init_db import get_db_session
from ai_service.database.models import Prediction
from ai_service.ml.prediction_service import calculate_prediction, prediction_response

router = APIRouter()


async def get_app_state(request: Request):
    return request.app.state


class PredictionRequest(BaseModel):
    terminal_uid: str = Field(min_length=1, max_length=100)
    device_type: str
    device_id: Optional[str] = Field(default=None, max_length=100)
    horizon_hours: int = Field(default=168, ge=1, le=8760)


class PredictionResponse(BaseModel):
    prediction_id: str
    terminal_uid: str
    device_type: str
    device_id: str
    prediction_type: str
    predicted_value: float
    # Rule-based forecasts do not provide a calibrated probability.
    confidence: Optional[float] = None
    forecast_timestamp: Optional[datetime] = None
    explanation: str
    recommendation: Optional[str] = None
    risk_level: Optional[str] = None
    current_value: Optional[float] = None
    source_timestamp: Optional[datetime] = None
    method: Optional[str] = None


async def list_predictions(session, terminal_uid=None, device_type=None,
                           prediction_type=None, limit=50):
    query = select(Prediction)
    for field, value in [('terminal_uid', terminal_uid), ('device_type', device_type),
                         ('prediction_type', prediction_type)]:
        if value is not None:
            query = query.where(getattr(Prediction, field) == value)
    rows = (await session.execute(query.order_by(
        Prediction.timestamp.desc(), Prediction.id.desc()).limit(limit))).scalars().all()
    return [prediction_response(row) for row in rows]


@router.get('/terminals/{terminal_uid}', response_model=List[PredictionResponse])
async def get_terminal_predictions(
    terminal_uid: str, response: Response,
    device_type: Optional[str] = None, prediction_type: Optional[str] = None,
    limit: int = Query(10, ge=1, le=1000), session=Depends(get_db_session),
):
    """Read saved predictions. POST /predict calculates and saves a forecast."""
    results = await list_predictions(session, terminal_uid, device_type, prediction_type, limit)
    if not results:
        response.headers['X-Prediction-Status'] = 'no_saved_predictions'
    return results


@router.post('/predict', response_model=PredictionResponse)
async def create_prediction(request: PredictionRequest, state=Depends(get_app_state),
                            session=Depends(get_db_session)):
    """Calculate and save. Returns 422 for missing history or ambiguous devices."""
    manager = getattr(state, 'model_manager', None)
    if manager is None:
        raise HTTPException(503, 'Prediction models are unavailable')
    try:
        row = await calculate_prediction(session, manager, request.terminal_uid,
                                         request.device_type, request.device_id,
                                         request.horizon_hours)
        await session.commit()
        return prediction_response(row)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get('/terminals/{terminal_uid}/forecast')
async def get_forecast(
    terminal_uid: str, device_type: str, device_id: Optional[str] = None,
    horizon_hours: int = Query(168, ge=1, le=8760),
    state=Depends(get_app_state), session=Depends(get_db_session),
):
    """Calculate at the requested horizon without persisting a new prediction."""
    manager = getattr(state, 'model_manager', None)
    if manager is None:
        raise HTTPException(503, 'Prediction models are unavailable')
    try:
        row = await calculate_prediction(session, manager, terminal_uid, device_type,
                                         device_id, horizon_hours, persist=False)
        return {'terminal_uid': terminal_uid, 'device_type': device_type,
                'horizon_hours': horizon_hours, 'data': [prediction_response(row)]}
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get('/all', response_model=List[PredictionResponse])
async def get_all_predictions(
    terminal_uid: Optional[str] = None, device_type: Optional[str] = None,
    prediction_type: Optional[str] = None, limit: int = Query(50, ge=1, le=1000),
    session=Depends(get_db_session),
):
    return await list_predictions(session, terminal_uid, device_type, prediction_type, limit)
