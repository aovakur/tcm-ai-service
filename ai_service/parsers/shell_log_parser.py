"""
Shell Log Parser - Parses gcsTerminal shell logs with Russian text
Format: [28.04.2025 11:38:21] GcsTerminalShell version: 1.2016.0513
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
    SYSTEM = "system"


@dataclass
class ShellLogEvent:
    """Parsed shell log event"""
    timestamp: datetime
    terminal_uid: str
    message: str
    severity: EventSeverity
    event_type: DeviceEventType
    raw_line: str = ""
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class ShellLogParser:
    """
    Parser for gcsTerminal shell logs (Russian text).

    Format: [DD.MM.YYYY HH:MM:SS] {message}
    Example: [28.04.2025 11:38:21] GcsTerminalShell version: 1.2016.0513
    """

    # Regex patterns
    LOG_PATTERN = re.compile(
        r'\[(\d{2}\.\d{2}\.\d{4}\s+\d{2}:\d{2}:\d{2})\]\s+'
        r'(.+)'
    )

    # Russian error keywords
    RUSSIAN_ERROR_KEYWORDS = [
        'ошибка', 'неудач', 'сбой', 'отказ', 'критич', 'fatal', 'error', 'fail'
    ]
    RUSSIAN_WARNING_KEYWORDS = [
        'предупреждение', 'внимание', 'warn', 'warning'
    ]
    RUSSIAN_SYSTEM_KEYWORDS = [
        'запущен', 'остановлен', 'версия', 'верс', 'тип', 'type', 'version'
    ]

    # Error patterns
    ERROR_PATTERNS = [
        r'(?:ошибка|error|fail)[\s:]+(.+?)(?:\n|$)',
        r'Exception:\s*(.+?)(?:\n|$)',
        r'Access\s+denied',
        r'Запрошенный\s+доступ\s+запрещен',
    ]

    def __init__(self):
        self.compiled_pattern = self.LOG_PATTERN

    def parse_log_line(self, line: str) -> Optional[ShellLogEvent]:
        """
        Parse a single log line

        Args:
            line: Log line string

        Returns:
            ShellLogEvent if successful, None otherwise
        """
        try:
            match = self.compiled_pattern.match(line.strip())
            if not match:
                return None

            timestamp_str, message = match.groups()

            # Parse timestamp
            timestamp = self._parse_timestamp(timestamp_str)

            # Determine severity
            severity = self._detect_severity(message)

            # Determine event type
            event_type = self._classify_event(message, severity)

            # Extract error code/message
            error_code = self._extract_error_code(message)
            error_message = message if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL] else None

            return ShellLogEvent(
                timestamp=timestamp,
                terminal_uid="unknown",  # Would need to be provided externally
                message=message,
                severity=severity,
                event_type=event_type,
                raw_line=line.strip(),
                error_code=error_code,
                error_message=error_message,
                metadata={
                    'language': 'ru',  # Russian text detected
                    'has_exception': 'exception' in message.lower(),
                }
            )

        except Exception as e:
            logger.debug(f"Failed to parse shell log line: {e}")
            return None

    def parse_log_file(self, filepath: str) -> List[ShellLogEvent]:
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

    def parse_log_lines(self, lines: List[str]) -> List[ShellLogEvent]:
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

    def extract_features(self, events: List[ShellLogEvent]) -> Dict[str, Any]:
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
            'system_events': sum(1 for e in events if e.event_type == DeviceEventType.SYSTEM),
            'has_russian_text': True,  # All shell logs have Russian text
        }

        # Time-based features
        if len(events) >= 2:
            time_span = (events[-1].timestamp - events[0].timestamp).total_seconds()
            if time_span > 0:
                features['events_per_hour'] = len(events) / (time_span / 3600)
                features['errors_per_hour'] = features['error_count'] / (time_span / 3600)

        # Error types distribution
        error_types = {}
        for event in events:
            if event.severity in [EventSeverity.ERROR, EventSeverity.CRITICAL]:
                # Categorize by first few words
                first_words = event.message.split()[:3]
                category = ' '.join(first_words).lower()
                error_types[category] = error_types.get(category, 0) + 1
        features['error_types'] = error_types

        return features

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse timestamp string to datetime"""
        try:
            return datetime.strptime(timestamp_str, '%d.%m.%Y %H:%M:%S')
        except ValueError:
            return datetime.now()

    def _detect_severity(self, message: str) -> EventSeverity:
        """Detect event severity from message content"""
        message_lower = message.lower()

        # Check for critical errors
        if any(kw in message_lower for kw in ['fatal', 'критич', 'emergency']):
            return EventSeverity.CRITICAL

        # Check for errors
        if any(kw in message_lower for kw in self.RUSSIAN_ERROR_KEYWORDS + ['error', 'exception', 'fail']):
            return EventSeverity.ERROR

        # Check for warnings
        if any(kw in message_lower for kw in self.RUSSIAN_WARNING_KEYWORDS):
            return EventSeverity.WARNING

        return EventSeverity.INFO

    def _classify_event(self, message: str, severity: EventSeverity) -> DeviceEventType:
        """Classify event type"""
        message_lower = message.lower()

        # System events (version, type, etc.)
        if any(kw in message_lower for kw in self.RUSSIAN_SYSTEM_KEYWORDS):
            return DeviceEventType.SYSTEM

        # Error or warning based on severity
        if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL]:
            return DeviceEventType.ERROR

        if severity == EventSeverity.WARNING:
            return DeviceEventType.WARNING

        return DeviceEventType.STATUS_CHANGE

    def _extract_error_code(self, message: str) -> Optional[str]:
        """Extract error code from message"""
        patterns = [
            r'Code:\s*(\d+)',
            r'0x[0-9A-Fa-f]+',
            r'Exception:\s*(\w+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, message)
            if match:
                return match.group(1)

        return None
