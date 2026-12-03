"""
Error Classification API Routes
Accepts terminal ID and error message, classifies the error, stores in DB
"""

from fastapi import APIRouter, HTTPException, Body
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime

from loguru import logger

from ai_service.classifiers.error_classifier import ErrorClassifier, ErrorClassification

router = APIRouter()
classifier = ErrorClassifier()


class ErrorClassificationRequest(BaseModel):
    """Request body for error classification"""
    terminal_uid: str = Field(..., description="Terminal unique identifier (tid)")
    message: str = Field(..., description="Error message to classify")
    device_type: Optional[str] = Field(None, description="Expected device type (optional)")


class ErrorClassificationResponse(BaseModel):
    """Response with classification results"""
    error_id: str
    terminal_uid: str
    raw_message: str
    category: str
    severity: str
    component: str
    device_type: str
    description: str
    recommendation: str
    confidence: float
    keywords: List[str]
    timestamp: str


class BatchErrorClassificationRequest(BaseModel):
    """Request body for batch error classification"""
    terminal_uid: str = Field(..., description="Terminal unique identifier (tid)")
    messages: List[str] = Field(..., description="List of error messages to classify")


@router.post("/classify", response_model=ErrorClassificationResponse)
async def classify_error(request: ErrorClassificationRequest):
    """
    Classify a single error message

    This endpoint accepts terminal ID (tid) and error message,
    classifies the error by type and severity, and stores it for ML training.

    Args:
        request: Error classification request with terminal_uid and message

    Returns:
        ErrorClassificationResponse with classification results
    """
    try:
        # Classify the error
        result = classifier.classify(
            terminal_uid=request.terminal_uid,
            message=request.message,
        )

        # Store in database
        _store_classification(result)

        logger.info(
            f"Error classified for {request.terminal_uid}: "
            f"category={result.category.value}, severity={result.severity.value}"
        )

        return ErrorClassificationResponse(**result.to_dict())

    except Exception as e:
        logger.error(f"Error classifying error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/classify/batch", response_model=List[ErrorClassificationResponse])
async def classify_errors_batch(request: BatchErrorClassificationRequest):
    """
    Classify multiple error messages at once
    """
    try:
        results = classifier.batch_classify(
            terminal_uid=request.terminal_uid,
            messages=request.messages,
        )

        for result in results:
            _store_classification(result)

        logger.info(
            f"Batch classified {len(results)} errors for {request.terminal_uid}"
        )

        return [ErrorClassificationResponse(**r.to_dict()) for r in results]

    except Exception as e:
        logger.error(f"Error in batch classification: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/categories")
async def get_error_categories():
    """
    Get all available error categories and their descriptions
    """
    from ai_service.classifiers.error_classifier import ErrorCategory

    categories = {}
    for cat in ErrorCategory:
        categories[cat.value] = {
            "name": cat.value,
            "description": cat.name.replace("_", " ").title(),
        }

    return {"categories": categories}


@router.get("/statistics/{terminal_uid}")
async def get_error_statistics(terminal_uid: str, hours: int = 24):
    """
    Get error statistics for a terminal
    """
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()
        session = session_factory()

        result = session.execute(text("""
            SELECT
                category,
                severity,
                COUNT(*) as count
            FROM error_classifications
            WHERE terminal_uid = :terminal_uid
              AND timestamp >= NOW() - INTERVAL '%s hours'
            GROUP BY category, severity
            ORDER BY count DESC
        """), {"terminal_uid": terminal_uid, "hours": hours})

        rows = result.fetchall()
        if rows:
            columns = ["category", "severity", "count"]
            stats = [dict(zip(columns, row)) for row in rows]
        else:
            stats = []

        session.close()

        return {
            "terminal_uid": terminal_uid,
            "hours": hours,
            "total_errors": sum(s["count"] for s in stats),
            "by_category": stats,
        }

    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def _store_classification(result: ErrorClassification):
    """Store error classification in database"""
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()
        session = session_factory()

        session.execute(text("""
            INSERT INTO error_classifications
                (error_id, terminal_uid, raw_message, category, severity,
                 component, device_type, description, recommendation,
                 confidence, keywords, timestamp)
            VALUES
                (:error_id, :terminal_uid, :raw_message, :category, :severity,
                 :component, :device_type, :description, :recommendation,
                 :confidence, :keywords, :timestamp)
            ON CONFLICT (error_id) DO NOTHING
        """), {
            "error_id": result.error_id,
            "terminal_uid": result.terminal_uid,
            "raw_message": result.raw_message,
            "category": result.category.value,
            "severity": result.severity.value,
            "component": result.component,
            "device_type": result.device_type,
            "description": result.description,
            "recommendation": result.recommendation,
            "confidence": result.confidence,
            "keywords": result.keywords,
            "timestamp": result.timestamp.isoformat(),
        })
        session.commit()
        session.close()

    except Exception as e:
        logger.warning(f"Failed to store classification: {e}")
