"""
FastAPI application with all API endpoints for AI predictions and health scoring
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
from enum import Enum

from loguru import logger


class DeviceType(str, Enum):
    PINPAD = "pinpad"
    CASH_DISPENSER = "cash_dispenser"
    CARD_READER = "card_reader"
    RECEIPT_PRINTER = "receipt_printer"
    SCANNER = "scanner"


class PredictionType(str, Enum):
    BATTERY = "battery"
    FILL_LEVEL = "fill_level"
    JAM = "jam"
    HEALTH_SCORE = "health_score"


class PredictionResponse(BaseModel):
    prediction_id: str
    terminal_uid: str
    device_type: DeviceType
    device_id: str
    prediction_type: PredictionType
    predicted_value: float
    confidence: float
    forecast_timestamp: Optional[datetime]
    explanation: str
    recommendation: Optional[str]


class HealthScoreResponse(BaseModel):
    terminal_uid: str
    timestamp: datetime
    overall_health_score: float
    component_scores: Dict[str, float]
    active_alerts: int
    critical_alerts: int
    recommendations: List[str]


class TerminalPredictionRequest(BaseModel):
    terminal_uid: str
    device_type: DeviceType
    device_id: Optional[str] = None


class XfsMetric(BaseModel):
    """XFS device metric data point"""
    timestamp: datetime
    terminal_uid: str
    device_type: DeviceType
    device_id: str
    status: Optional[str] = None
    health_score: Optional[float] = None
    raw_metrics: Optional[Dict[str, Any]] = None


class XfsEvent(BaseModel):
    """XFS device event"""
    timestamp: datetime
    terminal_uid: str
    device_type: DeviceType
    device_id: str
    event_type: str
    event_code: Optional[str] = None
    severity: Optional[str] = None
    event_data: Optional[Dict[str, Any]] = None
    description: Optional[str] = None


def create_app(lifespan=None):
    """
    Create and configure FastAPI application

    Args:
        lifespan: Application lifespan context manager

    Returns:
        FastAPI application instance
    """
    app = FastAPI(
        title="TCM AI Service",
        description="AI-powered monitoring and prediction service for ATM/XFS devices",
        version="1.0.0",
        lifespan=lifespan,
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Import routers
    from ai_service.api.routes import predictions, health, xfs_events, error_classification, log_upload
    from ai_service.api.routes import device_forecast

    app.include_router(predictions.router, prefix="/api/v1/predictions", tags=["predictions"])
    app.include_router(health.router, prefix="/api/v1/health", tags=["health"])
    app.include_router(xfs_events.router, prefix="/api/v1/xfs", tags=["xfs-events"])
    app.include_router(error_classification.router, prefix="/api/v1/errors", tags=["error-classification"])
    app.include_router(log_upload.router, prefix="/api/v1/logs", tags=["log-upload"])
    app.include_router(device_forecast.router, prefix="/api/v1/devices", tags=["device-forecast"])

    @app.get("/api/v1/health")
    async def health_check():
        """Health check endpoint"""
        return {
            "status": "healthy",
            "service": "TCM AI Service",
            "version": "1.0.0",
            "timestamp": datetime.now().isoformat(),
        }

    @app.get("/")
    async def root():
        """Root endpoint with API info"""
        return {
            "service": "TCM AI Service",
            "description": "AI-powered monitoring and prediction for ATM devices",
            "endpoints": {
                "predictions": "/api/v1/predictions",
                "health": "/api/v1/health",
                "xfs_events": "/api/v1/xfs",
                "docs": "/docs",
            },
        }

    return app
