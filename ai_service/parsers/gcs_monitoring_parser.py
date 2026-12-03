"""
GCSMonitoring Log Parser - Parses C# GCSMonitoring logs
Format: 2024-11-28 00:53:29.4480 DEBUG [TerminalMonitoring.TcpModule.DisconnectClient] DisconnectClient()
"""

import re
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from enum import Enum

from loguru import logger


class EventSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class DeviceEventType(str, Enum):
    TRANSACTION = "transaction"
    ERROR = "error"
    WARNING = "warning"
    STATUS_CHANGE = "status_change"
    MAINTENANCE = "maintenance"
    CONNECTION = "connection"


@dataclass
class GcsMonitoringEvent:
    """Parsed GCSMonitoring event"""
    timestamp: datetime
    terminal_uid: str
    module: str
    level: str
    message: str
    severity: EventSeverity
    event_type: DeviceEventType
    raw_line: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class GcsMonitoringParser:
    """
    Parser for GCSMonitoring logs (C# format).

    Format: {timestamp} {LEVEL} [{module.path}] {message}
    Example: 2024-11-28 00:53:29.4480 DEBUG [TerminalMonitoring.TcpModule.DisconnectClient] DisconnectClient()
    """

    # Regex patterns
    LOG_PATTERN = re.compile(
        r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+'
        r'(DEBUG|INFO|WARN|WARNING|ERROR|CRITICAL|FATAL)\s+'
        r'\[([^\]]+)\]\s+'
        r'(.+)'
    )

    # Module to device type mapping
    MODULE_TO_DEVICE = {
        'TcpModule': 'communication',
        'TerminalMonitoring': 'terminal',
        'CashModule': 'cash_dispenser',
        'CardModule': 'card_reader',
        'PrinterModule': 'receipt_printer',
        'PinpadModule': 'pinpad',
        'ScannerModule': 'scanner',
        'XfsModule': 'xfs',
        'DisconnectClient': 'communication',
        'ConnectCallback': 'communication',
        'GetConnect': 'communication',
    }

    # Keywords for event classification
    ERROR_KEYWORDS = ['error', 'fail', 'exception', 'fatal', 'critical', 'отказ', 'ошибка']
    WARNING_KEYWORDS = ['warn', 'warning', 'предупреждение', 'attention']
    CONNECTION_KEYWORDS = ['connect', 'disconnect', 'connection', 'timeout', 'соединение']
    TRANSACTION_KEYWORDS = ['transaction', 'dispense', 'withdraw', 'deposit', 'транзакц']

    def __init__(self):
        self.compiled_pattern = self.LOG_PATTERN

    def parse_log_line(self, line: str) -> Optional[GcsMonitoringEvent]:
        """
        Parse a single log line

        Args:
            line: Log line string

        Returns:
            GcsMonitoringEvent if successful, None otherwise
        """
        try:
            match = self.compiled_pattern.match(line.strip())
            if not match:
                return None

            timestamp_str, level, module, message = match.groups()

            # Parse timestamp
            timestamp = self._parse_timestamp(timestamp_str)

            # Normalize level
            level = level.upper()
            if level == 'WARN':
                level = 'WARNING'

            # Determine severity
            severity = self._detect_severity(level, message)

            # Determine event type
            event_type = self._classify_event(level, message, module)

            # Extract device type from module
            device_type = self._extract_device_type(module, message)

            # Extract error code if present
            error_code = self._extract_error_code(message)

            # Extract terminal UID if present
            terminal_uid = self._extract_terminal_uid(message, module)

            return GcsMonitoringEvent(
                timestamp=timestamp,
                terminal_uid=terminal_uid,
                module=module,
                level=level,
                message=message,
                severity=severity,
                event_type=event_type,
                raw_line=line.strip(),
                error_code=error_code,
                error_message=message if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL] else None,
                metadata={
                    'device_type': device_type,
                    'module_path': module,
                }
            )

        except Exception as e:
            logger.debug(f"Failed to parse GCSMonitoring log line: {e}")
            return None

    def parse_log_file(self, filepath: str) -> List[GcsMonitoringEvent]:
        """
        Parse an entire log file

        Args:
            filepath: Path to log file

        Returns:
            List of parsed events
        """
        events = []
        try:
            with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
                for line in f:
                    event = self.parse_log_line(line)
                    if event:
                        events.append(event)

            logger.info(f"Parsed {len(events)} events from {filepath}")
            return events

        except Exception as e:
            logger.error(f"Error parsing file {filepath}: {e}")
            return []

    def parse_log_lines(self, lines: List[str]) -> List[GcsMonitoringEvent]:
        """
        Parse multiple log lines

        Args:
            lines: List of log lines

        Returns:
            List of parsed events
        """
        events = []
        for line in lines:
            event = self.parse_log_line(line)
            if event:
                events.append(event)

        logger.info(f"Parsed {len(events)} events from {len(lines)} lines")
        return events

    def extract_features(self, events: List[GcsMonitoringEvent]) -> Dict[str, Any]:
        """
        Extract features from parsed events for ML models

        Args:
            events: List of parsed events

        Returns:
            Feature dictionary
        """
        if not events:
            return {}

        features = {
            'total_events': len(events),
            'error_count': sum(1 for e in events if e.severity in [EventSeverity.ERROR, EventSeverity.CRITICAL]),
            'warning_count': sum(1 for e in events if e.severity == EventSeverity.WARNING),
            'info_count': sum(1 for e in events if e.severity == EventSeverity.INFO),
            'connection_events': sum(1 for e in events if e.event_type == DeviceEventType.CONNECTION),
        }

        # Time-based features
        if len(events) >= 2:
            time_span = (events[-1].timestamp - events[0].timestamp).total_seconds()
            if time_span > 0:
                features['events_per_hour'] = len(events) / (time_span / 3600)
                features['errors_per_hour'] = features['error_count'] / (time_span / 3600)

        # Module distribution
        module_counts = {}
        for event in events:
            module = event.module.split('.')[0] if '.' in event.module else event.module
            module_counts[module] = module_counts.get(module, 0) + 1
        features['module_distribution'] = module_counts

        return features

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse timestamp string to datetime"""
        formats = [
            '%Y-%m-%d %H:%M:%S.%f',
            '%Y-%m-%d %H:%M:%S',
        ]

        for fmt in formats:
            try:
                return datetime.strptime(timestamp_str, fmt)
            except ValueError:
                continue

        return datetime.now()

    def _detect_severity(self, level: str, message: str) -> EventSeverity:
        """Detect event severity from log level and message"""
        level_upper = level.upper()
        message_lower = message.lower()

        if level_upper in ['CRITICAL', 'FATAL']:
            return EventSeverity.CRITICAL

        if level_upper == 'ERROR':
            return EventSeverity.ERROR

        if level_upper == 'WARNING':
            return EventSeverity.WARNING

        return EventSeverity.INFO

    def _classify_event(self, level: str, message: str, module: str) -> DeviceEventType:
        """Classify event type"""
        message_lower = message.lower()
        module_lower = module.lower()

        # Connection events
        if any(kw in message_lower or kw in module_lower for kw in self.CONNECTION_KEYWORDS):
            return DeviceEventType.CONNECTION

        # Transaction events
        if any(kw in message_lower for kw in self.TRANSACTION_KEYWORDS):
            return DeviceEventType.TRANSACTION

        # Error or warning based on level
        if level in ['ERROR', 'CRITICAL', 'FATAL']:
            return DeviceEventType.ERROR

        if level == 'WARNING':
            return DeviceEventType.WARNING

        # Status changes from monitoring modules
        if 'monitoring' in module_lower or 'status' in message_lower:
            return DeviceEventType.STATUS_CHANGE

        return DeviceEventType.STATUS_CHANGE  # Default

    def _extract_device_type(self, module: str, message: str) -> str:
        """Extract device type from module path or message"""
        module_lower = module.lower()

        for key, device in self.MODULE_TO_DEVICE.items():
            if key.lower() in module_lower:
                return device

        return 'unknown'

    def _extract_error_code(self, message: str) -> Optional[str]:
        """Extract error code from message"""
        patterns = [
            r'ERROR[=_](\d{3,4})',
            r'Code:\s*(\d+)',
            r'0x[0-9A-Fa-f]+',
        ]

        for pattern in patterns:
            match = re.search(pattern, message)
            if match:
                return match.group(1)

        return None

    def _extract_terminal_uid(self, message: str, module: str) -> str:
        """Extract terminal UID from message or module"""
        patterns = [
            r'terminal[=_](\S+)',
            r'uid[=:]\s*(\S+)',
            r'(\d{10,})',  # Long numeric UID
        ]

        for pattern in patterns:
            match = re.search(pattern, message + ' ' + module)
            if match:
                return match.group(1)

        return "unknown"
