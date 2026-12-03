"""
API routes for health scores
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import datetime

router = APIRouter()


class HealthScoreResponse(BaseModel):
    terminal_uid: str
    timestamp: datetime
    overall_health_score: float
    component_scores: Dict[str, float]
    active_alerts: int
    critical_alerts: int
    recommendations: List[str]


@router.get("/terminals/{terminal_uid}", response_model=HealthScoreResponse)
async def get_terminal_health(terminal_uid: str):
    """
    Get current health score for a terminal from database
    """
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()

        async with session_factory() as session:
            query = text("""
                SELECT terminal_uid, timestamp, overall_health_score,
                       pinpad_health, cash_dispenser_health, card_reader_health,
                       receipt_printer_health, scanner_health,
                       active_alerts, critical_alerts, health_data, recommendation
                FROM terminal_health
                WHERE terminal_uid = :terminal_uid
                ORDER BY timestamp DESC
                LIMIT 1
            """)

            result = await session.execute(query, {'terminal_uid': terminal_uid})
            row = result.fetchone()

            if not row:
                raise HTTPException(status_code=404, detail=f"Terminal {terminal_uid} not found")

            health_data = row[10] if row[10] else {}
            recommendation = row[11] if row[11] else "No recommendations"

            health = {
                "terminal_uid": row[0],
                "timestamp": row[1],
                "overall_health_score": row[2],
                "component_scores": {
                    "pinpad": row[3] or 0.0,
                    "cash_dispenser": row[4] or 0.0,
                    "card_reader": row[5] or 0.0,
                    "receipt_printer": row[6] or 0.0,
                    "scanner": row[7] or 0.0,
                },
                "active_alerts": row[8] or 0,
                "critical_alerts": row[9] or 0,
                "recommendations": [recommendation] if recommendation else [],
            }

        return health

    except HTTPException:
        raise
    except Exception as e:
        from loguru import logger
        logger.error(f"Error getting health score: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/terminals", response_model=List[HealthScoreResponse])
async def get_all_terminals_health(limit: int = 100):
    """
    Get health scores for all terminals from database
    """
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()

        async with session_factory() as session:
            query = text("""
                SELECT terminal_uid, timestamp, overall_health_score,
                       pinpad_health, cash_dispenser_health, card_reader_health,
                       receipt_printer_health, scanner_health,
                       active_alerts, critical_alerts, health_data, recommendation
                FROM terminal_health
                ORDER BY overall_health_score ASC
                LIMIT :limit
            """)

            result = await session.execute(query, {'limit': limit})
            rows = result.fetchall()

            health_list = []
            for row in rows:
                recommendation = row[11] if row[11] else "No recommendations"
                health_list.append({
                    "terminal_uid": row[0],
                    "timestamp": row[1],
                    "overall_health_score": row[2],
                    "component_scores": {
                        "pinpad": row[3] or 0.0,
                        "cash_dispenser": row[4] or 0.0,
                        "card_reader": row[5] or 0.0,
                        "receipt_printer": row[6] or 0.0,
                        "scanner": row[7] or 0.0,
                    },
                    "active_alerts": row[8] or 0,
                    "critical_alerts": row[9] or 0,
                    "recommendations": [recommendation],
                })

        return health_list

    except Exception as e:
        from loguru import logger
        logger.error(f"Error getting all terminals health: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/terminals/{terminal_uid}/components")
async def get_terminal_component_health(terminal_uid: str):
    """
    Get detailed component health for a terminal
    """
    try:
        from ai_service.database.init_db import get_session_factory
        from sqlalchemy import text

        session_factory = get_session_factory()

        async with session_factory() as session:
            query = text("""
                SELECT terminal_uid, overall_health_score,
                       pinpad_health, cash_dispenser_health, card_reader_health,
                       receipt_printer_health, scanner_health,
                       active_alerts, critical_alerts, recommendation
                FROM terminal_health
                WHERE terminal_uid = :terminal_uid
                ORDER BY timestamp DESC
                LIMIT 1
            """)

            result = await session.execute(query, {'terminal_uid': terminal_uid})
            row = result.fetchone()

            if not row:
                raise HTTPException(status_code=404, detail=f"Terminal {terminal_uid} not found")

            return {
                "terminal_uid": row[0],
                "overall_health_score": row[1],
                "components": {
                    "pinpad": {"health": row[2], "status": "good" if (row[2] or 0) > 70 else "warning" if (row[2] or 0) > 50 else "critical"},
                    "cash_dispenser": {"health": row[3], "status": "good" if (row[3] or 0) > 70 else "warning" if (row[3] or 0) > 50 else "critical"},
                    "card_reader": {"health": row[4], "status": "good" if (row[4] or 0) > 70 else "warning" if (row[4] or 0) > 50 else "critical"},
                    "receipt_printer": {"health": row[5], "status": "good" if (row[5] or 0) > 70 else "warning" if (row[5] or 0) > 50 else "critical"},
                    "scanner": {"health": row[6], "status": "good" if (row[6] or 0) > 70 else "warning" if (row[6] or 0) > 50 else "critical"},
                },
                "alerts": {
                    "active": row[7] or 0,
                    "critical": row[8] or 0,
                },
                "recommendation": row[9] if row[9] else "No recommendations",
            }

    except HTTPException:
        raise
    except Exception as e:
        from loguru import logger
        logger.error(f"Error getting component health: {e}")
        raise HTTPException(status_code=500, detail=str(e))
