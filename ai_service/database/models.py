"""
Database models and initialization for XFS time-series data
Uses SQLAlchemy ORM with PostgreSQL/TimescaleDB
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, Float, DateTime, Integer, Text, JSON, Index
from datetime import datetime, timezone
from typing import Optional
import uuid

from ai_service.utils.config import AppConfig


class Base(DeclarativeBase):
    pass


# ============================================================================
# XFS Device Metrics - Time-series table for storing device measurements
# ============================================================================

class XfsDeviceMetric(Base):
    """
    Time-series table for XFS device metrics.
    Stores measurements from all ATM components:
    - PIN pad (battery level, encryption errors)
    - Cash dispenser (fill level, jam count, transaction count)
    - Card reader (read errors, jam count, transaction count)
    - Receipt printer (paper level, temperature, print count)
    - Scanner (scan errors, transaction count)
    """
    __tablename__ = "xfs_device_metrics"

    # Use timestamp as part of primary key for time-series partitioning
    timestamp = Column(DateTime(timezone=True), primary_key=True, index=True)
    terminal_uid = Column(String(100), primary_key=True, index=True)

    # Device type: pinpad, cash_dispenser, card_reader, receipt_printer, scanner
    device_type = Column(String(50), primary_key=True, index=True)
    device_id = Column(String(100), index=True)

    # Common metrics
    status = Column(String(50), index=True)  # online, offline, error, maintenance
    health_score = Column(Float)  # 0-100

    # PIN pad specific metrics
    pinpad_battery_level = Column(Float)  # 0-100%
    pinpad_battery_voltage = Column(Float)  # Volts
    pinpad_encryption_errors = Column(Integer, default=0)
    pinpad_button_errors = Column(Integer, default=0)
    pinpad_temperature = Column(Float)  # Celsius

    # Cash dispenser specific metrics
    cash_dispenser_fill_level = Column(Float)  # 0-100%
    cash_dispenser_cassette_count = Column(Integer)  # Number of cassettes
    cash_dispenser_cassette_levels = Column(JSON)  # {cassette_id: fill_level}
    cash_dispenser_jam_count = Column(Integer, default=0)
    cash_dispenser_transaction_count = Column(Integer, default=0)
    cash_dispenser_sensor_errors = Column(Integer, default=0)
    cash_dispenser_temperature = Column(Float)

    # Card reader specific metrics
    card_reader_error_count = Column(Integer, default=0)
    card_reader_jam_count = Column(Integer, default=0)
    card_reader_transaction_count = Column(Integer, default=0)
    card_reader_read_failure_rate = Column(Float)  # 0-1
    card_reader_magnetic_head_hours = Column(Float)  # Usage hours for wear prediction
    card_reader_temperature = Column(Float)

    # Receipt printer specific metrics
    receipt_printer_paper_level = Column(Float)  # 0-100%
    receipt_printer_print_count = Column(Integer, default=0)
    receipt_printer_temperature = Column(Float)
    receipt_printer_head_wear = Column(Float)  # 0-100%
    receipt_printer_motor_errors = Column(Integer, default=0)

    # Scanner specific metrics
    scanner_error_count = Column(Integer, default=0)
    scanner_transaction_count = Column(Integer, default=0)
    scanner_scan_failure_rate = Column(Float)  # 0-1
    scanner_laser_hours = Column(Float)
    scanner_temperature = Column(Float)

    # Raw data
    raw_metrics = Column(JSON)  # Store all raw metrics for flexibility
    event_log = Column(Text)  # Recent events/errors

    # Metadata
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    # Indexes for efficient querying
    __table_args__ = (
        Index('idx_terminal_device_time', 'terminal_uid', 'device_type', 'timestamp'),
        Index('idx_device_type_status', 'device_type', 'status'),
        Index('idx_health_score', 'health_score'),
    )


# ============================================================================
# XFS Events - Store individual device events
# ============================================================================

class XfsDeviceEvent(Base):
    """
    Stores individual XFS device events.
    Used for log analysis and pattern recognition.
    """
    __tablename__ = "xfs_device_events"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)
    terminal_uid = Column(String(100), index=True, nullable=False)

    device_type = Column(String(50), index=True, nullable=False)
    device_id = Column(String(100), nullable=False)

    event_type = Column(String(50), nullable=False)  # transaction, error, warning, status_change
    event_code = Column(String(50))  # XFS event code (e.g., WFJ_DEVICESTATUS)
    severity = Column(String(20))  # info, warning, error, critical

    event_data = Column(JSON)  # Full event payload
    description = Column(Text)

    # Context
    transaction_type = Column(String(50))  # cash_in, cash_out, card_read, pin_entry
    amount = Column(Float)  # For cash transactions
    currency = Column(String(10))

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index('idx_terminal_device_events', 'terminal_uid', 'device_type', 'timestamp'),
        Index('idx_event_severity', 'severity'),
    )


# ============================================================================
# Predictions - Store AI predictions
# ============================================================================

class Prediction(Base):
    """
    Stores AI predictions for device states.
    """
    __tablename__ = "predictions"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)
    terminal_uid = Column(String(100), index=True, nullable=False)

    device_type = Column(String(50), nullable=False)
    device_id = Column(String(100), nullable=False)

    prediction_type = Column(String(50), nullable=False)  # battery, fill_level, jam, health_score
    predicted_value = Column(Float)  # Predicted value
    confidence = Column(Float)  # 0-1 confidence level
    forecast_timestamp = Column(DateTime(timezone=True))  # When prediction becomes critical

    # Prediction details
    prediction_data = Column(JSON)  # Full prediction details
    explanation = Column(Text)  # Human-readable explanation

    # Status
    status = Column(String(20), default="active")  # active, acknowledged, resolved
    acknowledged_at = Column(DateTime(timezone=True))
    acknowledged_by = Column(String(100))

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index('idx_terminal_predictions', 'terminal_uid', 'device_type', 'prediction_type'),
        Index('idx_forecast_timestamp', 'forecast_timestamp'),
    )


# ============================================================================
# Terminal Health - Aggregated health scores
# ============================================================================

# ============================================================================
# Log Events - Store parsed log events for ML training
# ============================================================================

class LogEvent(Base):
    """
    Stores parsed log events from various log sources.
    Used for error pattern recognition and ML training.
    """
    __tablename__ = "log_events"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)
    terminal_uid = Column(String(100), index=True, nullable=False)

    # Log source
    log_type = Column(String(50), nullable=False)  # gcs_monitoring, gcs_terminal, shell, xfs
    module = Column(String(200))  # Source module/path
    raw_line = Column(Text)  # Original log line

    # Parsed data
    severity = Column(String(20), index=True)  # info, warning, error, critical
    event_type = Column(String(50))  # transaction, error, warning, status_change, connection, system

    message = Column(Text)  # Parsed message
    error_code = Column(String(50))  # Extracted error code

    # Metadata
    event_metadata = Column("metadata", JSON)  # Additional parsed data
    features = Column(JSON)  # Extracted features for ML

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index('idx_terminal_log_events', 'terminal_uid', 'log_type', 'timestamp'),
        Index('idx_log_severity', 'severity'),
        Index('idx_log_type', 'log_type'),
    )


# ============================================================================
# Terminal Health - Aggregated health scores
# ============================================================================

class TerminalHealth(Base):
    """
    Aggregated health score for each terminal.
    Updated periodically by health score engine.
    """
    __tablename__ = "terminal_health"

    terminal_uid = Column(String(100), primary_key=True, index=True)
    timestamp = Column(DateTime(timezone=True), index=True, nullable=False)

    overall_health_score = Column(Float)  # 0-100

    # Component health scores
    pinpad_health = Column(Float)
    cash_dispenser_health = Column(Float)
    card_reader_health = Column(Float)
    receipt_printer_health = Column(Float)
    scanner_health = Column(Float)

    # Alerts
    active_alerts = Column(Integer, default=0)
    critical_alerts = Column(Integer, default=0)

    # Metadata
    health_data = Column(JSON)  # Detailed health breakdown
    recommendation = Column(Text)  # AI recommendation

    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


async def init_database(config: AppConfig):
    """
    Initialize database tables and connection pool

    Args:
        config: Application configuration
    """
    engine = create_async_engine(
        config.database.async_url,
        pool_size=config.database.pool_size,
        max_overflow=config.database.max_overflow,
        pool_pre_ping=True,
        echo=False,
    )

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    return engine, session_factory
