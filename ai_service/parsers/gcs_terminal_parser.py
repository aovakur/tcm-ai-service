"""
GcsTerminal Log Parser - Parses .NET GcsTerminal service logs
Format: 2025-01-01 12:06:38 [0] [INF] SERVICE::GcsTerminal started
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
    INITIALIZATION = "initialization"


@dataclass
class GcsTerminalEvent:
    """Parsed GcsTerminal event"""
    timestamp: datetime
    terminal_uid: str
    thread_id: str
    level: str
    module: str
    message: str
    severity: EventSeverity
    event_type: DeviceEventType
    raw_line: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class GcsTerminalParser:
    """
    Parser for GcsTerminal service logs (.NET format).

    Format: {timestamp} [thread] [{LEVEL}] {MODULE}::{message}
    Example: 2025-01-01 12:06:38 [0] [INF] SERVICE::GcsTerminal started
    """

    # Regex patterns
    LOG_PATTERN = re.compile(
        r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+'
        r'\[(\d+)\]\s+'
        r'\[(\w+)\]\s+'
        r'([^:]+)::'
        r'(.+)'
    )

    # Module to device type mapping
    MODULE_TO_DEVICE = {
        'SERVICE': 'terminal',
        'EQUIPMENT': 'xfs',
        'EMV': 'pinpad',
        'PROTOCOL': 'communication',
        'CASH': 'cash_dispenser',
        'CARD': 'card_reader',
        'PRINTER': 'receipt_printer',
        'PINPAD': 'pinpad',
        'SCANNER': 'scanner',
        'XFS': 'xfs',
        'USB': 'communication',
        'NETWORK': 'communication',
    }

    # Keywords for event classification
    ERROR_KEYWORDS = ['error', 'fail', 'exception', 'fatal', 'critical', 'ошибка', 'неудач']
    WARNING_KEYWORDS = ['warn', 'warning', 'предупреждение', 'attention']
    INIT_KEYWORDS = ['init', 'start', 'initialized', 'запущен', 'заверш']
    TRANSACTION_KEYWORDS = ['transaction', 'dispense', 'withdraw', 'deposit', 'транзакц']

    # Level mapping
    LEVEL_MAP = {
        'INF': 'INFO',
        'INFO': 'INFO',
        'DBG': 'DEBUG',
        'DEBUG': 'DEBUG',
        'WRN': 'WARNING',
        'WARN': 'WARNING',
        'ERR': 'ERROR',
        'ERROR': 'ERROR',
        'FTL': 'CRITICAL',
        'FATAL': 'CRITICAL',
    }

    def __init__(self):
        self.compiled_pattern = self.LOG_PATTERN

    def parse_log_line(self, line: str) -> Optional[GcsTerminalEvent]:
        """
        Parse a single log line

        Args:
            line: Log line string

        Returns:
            GcsTerminalEvent if successful, None otherwise
        """
        try:
            match = self.compiled_pattern.match(line.strip())
            if not match:
                return None

            timestamp_str, thread_id, level, module, message = match.groups()

            # Parse timestamp
            timestamp = self._parse_timestamp(timestamp_str)

            # Normalize level
            level = self.LEVEL_MAP.get(level.upper(), level.upper())

            # Determine severity
            severity = self._detect_severity(level, message)

            # Determine event type
            event_type = self._classify_event(level, message, module)

            # Extract device type from module
            device_type = self._extract_device_type(module)

            # Extract error code if present
            error_code = self._extract_error_code(message)

            return GcsTerminalEvent(
                timestamp=timestamp,
                terminal_uid="unknown",  # Would need to be provided externally
                thread_id=thread_id,
                level=level,
                module=module,
                message=message,
                severity=severity,
                event_type=event_type,
                raw_line=line.strip(),
                error_code=error_code,
                error_message=message if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL] else None,
                metadata={
                    'device_type': device_type,
                    'module': module,
                }
            )

        except Exception as e:
            logger.debug(f"Failed to parse GcsTerminal log line: {e}")
            return None

    def parse_log_file(self, filepath: str) -> List[GcsTerminalEvent]:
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

    def parse_log_lines(self, lines: List[str]) -> List[GcsTerminalEvent]:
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

    def extract_features(self, events: List[GcsTerminalEvent]) -> Dict[str, Any]:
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
            'init_events': sum(1 for e in events if e.event_type == DeviceEventType.INITIALIZATION),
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
            module_counts[event.module] = module_counts.get(event.module, 0) + 1
        features['module_distribution'] = module_counts

        return features

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse timestamp string to datetime"""
        try:
            return datetime.strptime(timestamp_str, '%Y-%m-%d %H:%M:%S')
        except ValueError:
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

        # Initialization events
        if any(kw in message_lower for kw in self.INIT_KEYWORDS):
            return DeviceEventType.INITIALIZATION

        # Transaction events
        if any(kw in message_lower for kw in self.TRANSACTION_KEYWORDS):
            return DeviceEventType.TRANSACTION

        # Error or warning based on level
        if level in ['ERROR', 'CRITICAL', 'FATAL']:
            return DeviceEventType.ERROR

        if level == 'WARNING':
            return DeviceEventType.WARNING

        return DeviceEventType.STATUS_CHANGE

    def _extract_device_type(self, module: str) -> str:
        """Extract device type from module"""
        module_upper = module.upper()

        for key, device in self.MODULE_TO_DEVICE.items():
            if key in module_upper:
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
