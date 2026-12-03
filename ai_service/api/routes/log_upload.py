"""
Log Upload API Routes - Accept log files for parsing and analysis
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, Request
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from loguru import logger

router = APIRouter()


async def get_app_state(request: Request):
    """Dependency to access FastAPI app state"""
    return request.app.state


class LogUploadResponse(BaseModel):
    """Response with upload results"""
    status: str
    terminal_uid: str
    file_name: str
    log_type: str
    total_lines: int
    parsed_events: int
    errors: int
    warning: int
    info: int
    features: Dict[str, Any]
    message: str


class LogAnalysisRequest(BaseModel):
    """Request body for log analysis"""
    terminal_uid: str = Field(..., description="Terminal unique identifier")
    log_type: str = Field(..., description="Log type: gcs_monitoring, gcs_terminal, shell, xfs")
    messages: List[str] = Field(..., description="List of log lines to analyze")


class LogAnalysisResponse(BaseModel):
    """Response with analysis results"""
    terminal_uid: str
    log_type: str
    total_lines: int
    parsed_events: int
    events: List[Dict[str, Any]]
    features: Dict[str, Any]
    error_summary: Dict[str, Any]
    recommendations: List[str]


@router.post("/upload", response_model=LogUploadResponse)
async def upload_log_file(
    file: UploadFile = File(...),
    terminal_uid: str = Form(...),
    log_type: str = Form(...),
    state = Depends(get_app_state),
):
    """
    Upload a log file for parsing and analysis

    This endpoint accepts log files, parses them based on type,
    extracts features, and stores results for ML training.

    Args:
        file: Log file to upload
        terminal_uid: Terminal unique identifier
        log_type: Type of log (gcs_monitoring, gcs_terminal, shell, xfs)

    Returns:
        LogUploadResponse with parsing results
    """
    try:
        from ai_service.ml.device_forecast import identity
        identity(terminal_uid)
        # Validate log type
        valid_types = ['gcs_monitoring', 'gcs_terminal', 'shell', 'xfs']
        if log_type not in valid_types:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid log_type. Must be one of: {valid_types}"
            )

        # Save uploaded file temporarily
        temp_dir = Path("uploads")
        temp_dir.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=temp_dir, delete=False) as handle:
            temp_file = Path(handle.name)

        content = await file.read()
        temp_file.write_bytes(content)

        # Parse based on log type
        events = []
        features = {}

        if log_type == 'gcs_monitoring':
            from ai_service.parsers.gcs_monitoring_parser import GcsMonitoringParser
            parser = GcsMonitoringParser()
            events = parser.parse_log_file(str(temp_file))
            features = parser.extract_features(events)

        elif log_type == 'gcs_terminal':
            from ai_service.parsers.gcs_terminal_parser import GcsTerminalParser
            parser = GcsTerminalParser()
            events = parser.parse_log_file(str(temp_file))
            features = parser.extract_features(events)

        elif log_type == 'shell':
            from ai_service.parsers.shell_log_parser import ShellLogParser
            parser = ShellLogParser()
            events = parser.parse_log_file(str(temp_file))
            features = parser.extract_features(events)

        elif log_type == 'xfs':
            from ai_service.parsers.log_parser import XfsLogParser
            parser = XfsLogParser()
            events = parser.parse_log_file(str(temp_file), terminal_uid=terminal_uid)
            features = parser.extract_features(events)

        # Count by severity
        error_count = sum(1 for e in events if e.severity.value in ['error', 'critical'])
        warning_count = sum(1 for e in events if e.severity.value == 'warning')
        info_count = sum(1 for e in events if e.severity.value == 'info')

        # Store events in database for ML training
        await _store_events(terminal_uid, log_type, events)

        # Clean up temp file
        temp_file.unlink(missing_ok=True)

        logger.info(
            f"Uploaded {file.filename}: {len(events)} events parsed "
            f"({error_count} errors, {warning_count} warnings)"
        )

        return LogUploadResponse(
            terminal_uid=terminal_uid,
            status="success",
            file_name=file.filename,
            log_type=log_type,
            total_lines=len(content.decode('utf-8', errors='replace').splitlines()),
            parsed_events=len(events),
            errors=error_count,
            warning=warning_count,
            info=info_count,
            features=features,
            message=f"Successfully parsed {len(events)} events from {file.filename}",
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error uploading log file: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if 'temp_file' in locals():
            temp_file.unlink(missing_ok=True)


@router.post("/analyze", response_model=LogAnalysisResponse)
async def analyze_log_lines(request: LogAnalysisRequest):
    """
    Analyze log lines without uploading a file

    This endpoint accepts log lines directly, parses them,
    and returns analysis results for ML training.

    Args:
        request: Log analysis request with terminal_uid, log_type, and messages

    Returns:
        LogAnalysisResponse with analysis results
    """
    try:
        from ai_service.ml.device_forecast import identity
        identity(request.terminal_uid)
        events = []
        features = {}

        if request.log_type == 'gcs_monitoring':
            from ai_service.parsers.gcs_monitoring_parser import GcsMonitoringParser
            parser = GcsMonitoringParser()
            events = parser.parse_log_lines(request.messages)
            features = parser.extract_features(events)

        elif request.log_type == 'gcs_terminal':
            from ai_service.parsers.gcs_terminal_parser import GcsTerminalParser
            parser = GcsTerminalParser()
            events = parser.parse_log_lines(request.messages)
            features = parser.extract_features(events)

        elif request.log_type == 'shell':
            from ai_service.parsers.shell_log_parser import ShellLogParser
            parser = ShellLogParser()
            events = parser.parse_log_lines(request.messages)
            features = parser.extract_features(events)

        elif request.log_type == 'xfs':
            from ai_service.parsers.log_parser import XfsLogParser
            parser = XfsLogParser()
            events = parser.parse_log_lines(request.messages, terminal_uid=request.terminal_uid)
            features = parser.extract_features(events)
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid log_type. Must be one of: gcs_monitoring, gcs_terminal, shell, xfs"
            )

        # Generate error summary
        error_summary = _generate_error_summary(events)

        # Generate recommendations
        recommendations = _generate_recommendations(events, features)

        # Store events for ML training
        await _store_events(request.terminal_uid, request.log_type, events)

        # Convert events to dict for response
        events_dict = []
        for event in events:
            event_dict = {
                'terminal_uid': request.terminal_uid,
                'device_type': getattr(event, 'device_type', None),
                'device_id': getattr(event, 'device_id', None),
                'timestamp': event.timestamp.isoformat(),
                'severity': event.severity.value,
                'event_type': event.event_type.value,
                'message': event.message if hasattr(event, 'message') else getattr(event, 'description', ''),
                'error_code': event.error_code,
                'module': event.module if hasattr(event, 'module') else None,
            }
            events_dict.append(event_dict)

        return LogAnalysisResponse(
            terminal_uid=request.terminal_uid,
            log_type=request.log_type,
            total_lines=len(request.messages),
            parsed_events=len(events),
            events=events_dict,
            features=features,
            error_summary=error_summary,
            recommendations=recommendations,
        )

    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error analyzing logs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/types")
async def get_log_types():
    """
    Get available log types and their descriptions
    """
    return {
        "log_types": {
            "gcs_monitoring": {
                "description": "GCSMonitoring C# logs",
                "format": "{timestamp} {LEVEL} [{module}] {message}",
                "example": "2024-11-28 00:53:29.4480 DEBUG [TerminalMonitoring.TcpModule.DisconnectClient] DisconnectClient()",
            },
            "gcs_terminal": {
                "description": "GcsTerminal .NET service logs",
                "format": "{timestamp} [thread] [{LEVEL}] {MODULE}::{message}",
                "example": "2025-01-01 12:06:38 [0] [INF] SERVICE::GcsTerminal started",
            },
            "shell": {
                "description": "GcsTerminal shell logs (Russian text)",
                "format": "[DD.MM.YYYY HH:MM:SS] {message}",
                "example": "[28.04.2025 11:38:21] GcsTerminalShell version: 1.2016.0513",
            },
            "xfs": {
                "description": "XFS device logs",
                "format": "{timestamp} [thread] [{LEVEL}] [{module}] {message}",
                "example": "2025-01-01 11:40:34.8388 [1] [Trace] [BufferManipulation] Buffer 065 created",
            },
        }
    }


async def _store_events(terminal_uid: str, log_type: str, events):
    """Store parsed events in database for ML training"""
    try:
        from ai_service.database.init_db import get_session_factory
        from ai_service.database.models import LogEvent

        if not terminal_uid.strip() or terminal_uid.lower() == 'unknown':
            raise ValueError('A concrete terminal_uid is required')
        async with get_session_factory()() as session:
            for event in events:
                if event.terminal_uid not in ('unknown', '', terminal_uid):
                    raise ValueError('Log terminal UID conflicts with supplied terminal UID')
                event.terminal_uid = terminal_uid
                session.add(LogEvent(
                    terminal_uid=terminal_uid, log_type=log_type,
                    timestamp=event.timestamp, severity=event.severity.value,
                    event_type=event.event_type.value,
                    message=getattr(event, 'message', getattr(event, 'description', '')),
                    error_code=event.error_code, module=getattr(event, 'module', None),
                    raw_line=getattr(event, 'raw_line', getattr(event, 'raw_data', {}).get('raw_line', '')),
                    event_metadata={
                        **getattr(event, 'metadata', {}),
                        'device_type': getattr(event, 'device_type', None),
                        'device_id': getattr(event, 'device_id', None),
                    },
                ))
            await session.commit()

    except Exception as e:
        logger.error(f"Failed to store events: {e}")
        raise


def _generate_error_summary(events) -> Dict[str, Any]:
    """Generate error summary from events"""
    errors = [e for e in events if e.severity.value in ['error', 'critical']]

    if not errors:
        return {
            "total_errors": 0,
            "by_severity": {},
            "by_module": {},
        }

    by_severity = {}
    by_module = {}

    for error in errors:
        sev = error.severity.value
        by_severity[sev] = by_severity.get(sev, 0) + 1

        module = error.module if hasattr(error, 'module') else 'unknown'
        by_module[module] = by_module.get(module, 0) + 1

    return {
        "total_errors": len(errors),
        "by_severity": by_severity,
        "by_module": by_module,
    }


def _generate_recommendations(events, features) -> List[str]:
    """Generate recommendations based on analysis"""
    recommendations = []

    if not features:
        return recommendations

    # Check error rate
    total = features.get('total_events', 0)
    errors = features.get('error_count', 0)

    if total > 0:
        error_rate = errors / total
        if error_rate > 0.3:
            recommendations.append(
                f"High error rate detected: {error_rate:.1%} of events are errors. "
                "Investigate root cause immediately."
            )
        elif error_rate > 0.1:
            recommendations.append(
                f"Elevated error rate: {error_rate:.1%} of events are errors. "
                "Monitor closely and schedule maintenance."
            )

    # Check for critical errors
    critical = features.get('critical_count', 0)
    if critical > 0:
        recommendations.append(
            f"{critical} critical errors detected. "
            "Immediate attention required."
        )

    # Check for connection issues
    connection_events = features.get('connection_events', 0)
    if connection_events > 10:
        recommendations.append(
            f"High number of connection events ({connection_events}). "
            "Check network stability and TCP settings."
        )

    return recommendations
