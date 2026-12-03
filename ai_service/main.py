"""
AI Service - Main entry point for TCM AI monitoring system
Provides log analysis, time-series prediction, and health scoring for ATM devices
"""

import signal
import sys
import asyncio
from contextlib import asynccontextmanager
from loguru import logger

from ai_service.api.app import create_app
from ai_service.database.init_db import init_database
from ai_service.ml.model_manager import ModelManager
from ai_service.utils.config import load_config


# Configure loguru
logger.remove()
logger.add(
    sys.stdout,
    format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
    level="INFO",
)
logger.add(
    "logs/ai_service_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="7 days",
    level="DEBUG",
    encoding="utf-8",
)


@asynccontextmanager
async def lifespan(app):
    """Application lifespan context manager"""
    config = load_config()

    logger.info("=" * 80)
    logger.info("TCM AI Service starting up...")
    logger.info("=" * 80)

    # Initialize database
    logger.info("Initializing database...")
    try:
        if not config.database.user or not config.database.password:
            raise ValueError("Set DB_USER and DB_PASSWORD to enable database storage")
        await init_database(config)
        logger.info("Database initialized successfully")
    except Exception as e:
        logger.warning(f"Database initialization warning: {e}")
        logger.info("Continuing without database...")

    # Initialize model manager
    logger.info("Loading ML models...")
    try:
        model_manager = ModelManager(config)
        model_manager.initialize()
        logger.info("ML models loaded")
    except Exception as e:
        logger.warning(f"Model manager initialization warning: {e}")
        model_manager = None

    # Store in app state
    app.state.config = config
    app.state.model_manager = model_manager

    logger.info("AI Service started successfully")

    yield

    # Shutdown
    logger.info("AI Service shutting down...")
    if model_manager:
        model_manager.cleanup()
    logger.info("AI Service stopped")


def create_application():
    """Create FastAPI application"""
    app = create_app(lifespan=lifespan)
    return app


if __name__ == "__main__":
    import uvicorn

    config = load_config()

    uvicorn.run(
        "ai_service.main:create_application",
        host=config.server.host,
        port=config.server.port,
        workers=1,
        reload=False,
        log_level="info",
    )
