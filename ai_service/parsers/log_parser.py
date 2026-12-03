"""
XFS Log Parser - Parses XFS device logs and extracts features for ML models
"""

import re
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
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


@dataclass
class ParsedEvent:
    """Parsed XFS event"""
    timestamp: datetime
    terminal_uid: str
    device_type: str
    device_id: str
    event_type: DeviceEventType
    event_code: Optional[str]
    severity: EventSeverity
    description: str
    raw_data: Dict[str, Any] = field(default_factory=dict)

    # Transaction context
    transaction_type: Optional[str] = None
    amount: Optional[float] = None
    currency: Optional[str] = None

    # Device-specific context
    battery_level: Optional[float] = None
    fill_level: Optional[float] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class XfsLogParser:
    """
    Parser for XFS device logs.

    XFS (eXtensions for Financial Services) is the standard API for ATM devices.
    Common event codes:
    - WFJ_DEVICESTATUS: Cash jack status
    - WCD_DEVICESTATUS: Cash dispenser status
    - WPD_DEVICESTATUS: PIN pad status
    - WCR_DEVICESTATUS: Card reader status
    - WRP_DEVICESTATUS: Receipt printer status
    - WSC_DEVICESTATUS: Scanner status
    """

    # Regex patterns for common log formats
    PATTERNS = {
        'timestamp': r'(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)',
        'terminal_uid': r'\bterminal(?:_uid)?=(\S+)',
        'device_type': r'(?:PINPAD|CASH_DISPENSER|CARD_READER|RECEIPT_PRINTER|SCANNER|pinpad|cash_dispenser|card_reader|receipt_printer|scanner)',
        'event_code': r'\b(WFS_[A-Z_0-9]+|WFJ_[A-Z_]+|WCD_[A-Z_]+|WPD_[A-Z_]+|WCR_[A-Z_]+|WRP_[A-Z_]+|WSC_[A-Z_]+)',
        'error_code': r'\b(WFS_ERR_[A-Z_0-9]+|ERROR[=_]-?\d+)',
        'amount': r'amount[=_](\d+(?:\.\d+)?)',
        'battery_level': r'battery[=_](\d+(?:\.\d+)?)%',
        'fill_level': r'fill[=_](\d+(?:\.\d+)?)%',
    }

    def __init__(self):
        self.compiled_patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in self.PATTERNS.items()
        }

    def parse_log_line(self, line: str, terminal_uid: Optional[str] = None) -> Optional[ParsedEvent]:
        """
        Parse a single log line

        Args:
            line: Log line string

        Returns:
            ParsedEvent if successful, None otherwise
        """
        try:
            # Extract timestamp
            timestamp_match = self.compiled_patterns['timestamp'].search(line)
            if not timestamp_match:
                return None

            timestamp_str = timestamp_match.group(1)
            timestamp = self._parse_timestamp(timestamp_str)

            # Extract terminal UID
            terminal_match = self.compiled_patterns['terminal_uid'].search(line)
            embedded_uid = terminal_match.group(1) if terminal_match else None
            if terminal_uid and embedded_uid and terminal_uid != embedded_uid:
                raise ValueError("Log terminal UID conflicts with supplied terminal UID")
            terminal_uid = terminal_uid or embedded_uid or "unknown"

            # Extract device type
            device_match = self.compiled_patterns['device_type'].search(line)
            device_type = device_match.group(0).upper() if device_match else "unknown"

            # Map device type to standard names
            device_type = self._normalize_device_type(device_type)
            if device_type == "unknown":
                service = re.search(r'\bWFS_(?:(?:INF|CMD|SRVE|EXEE|USRE|ERR)_)?(CDM|CIM|IDC|PTR|PIN|BCR)_', line, re.I)
                if service:
                    device_type = {'CDM': 'cash_dispenser', 'CIM': 'cash_acceptor',
                                   'IDC': 'card_reader', 'PTR': 'receipt_printer',
                                   'PIN': 'pinpad', 'BCR': 'scanner'}[service.group(1).upper()]
            device_id_match = re.search(r'\b(?:device_id|logical_name)=(\S+)', line, re.I)

            # Extract event code
            event_match = self.compiled_patterns['event_code'].search(line)
            event_code = event_match.group(1) if event_match else None

            # Extract error code
            error_match = self.compiled_patterns['error_code'].search(line)
            error_code = error_match.group(1) if error_match else None

            # Determine severity
            severity = self._detect_severity(line, event_code, error_code)

            # Determine event type
            event_type = self._classify_event(line, event_code, severity)

            # Extract transaction data
            amount_match = self.compiled_patterns['amount'].search(line)
            amount = float(amount_match.group(1)) if amount_match else None

            # Extract battery level
            battery_match = self.compiled_patterns['battery_level'].search(line)
            battery_level = float(battery_match.group(1)) if battery_match else None

            # Extract fill level
            fill_match = self.compiled_patterns['fill_level'].search(line)
            fill_level = float(fill_match.group(1)) if fill_match else None

            # Clean description
            description = self._clean_description(line)

            return ParsedEvent(
                timestamp=timestamp,
                terminal_uid=terminal_uid,
                device_type=device_type,
                device_id=device_id_match.group(1) if device_id_match else device_type,
                event_type=event_type,
                event_code=event_code,
                severity=severity,
                description=description,
                raw_data={"raw_line": line},
                transaction_type=self._detect_transaction_type(line),
                amount=amount,
                battery_level=battery_level,
                fill_level=fill_level,
                error_code=error_code,
                error_message=description if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL] else None,
            )

        except ValueError:
            raise
        except Exception as e:
            logger.debug(f"Failed to parse log line: {e}")
            return None

    def parse_log_file(self, path: str, terminal_uid: Optional[str] = None) -> List[ParsedEvent]:
        from pathlib import Path
        content = Path(path).read_bytes()
        try:
            decoded = content.decode('utf-8-sig')
        except UnicodeDecodeError:
            decoded = content.decode('cp1251')
        return self.parse_log_lines(decoded.splitlines(), terminal_uid=terminal_uid)

    def parse_log_lines(self, lines: List[str], terminal_uid: Optional[str] = None) -> List[ParsedEvent]:
        """
        Parse multiple log lines

        Args:
            lines: List of log lines

        Returns:
            List of parsed events
        """
        events = []
        for line in lines:
            event = self.parse_log_line(line, terminal_uid=terminal_uid)
            if event:
                events.append(event)

        logger.info(f"Parsed {len(events)} events from {len(lines)} lines")
        return events

    def extract_features(self, events: List[ParsedEvent]) -> Dict[str, Any]:
        """
        Extract features from parsed events for ML models

        Args:
            events: List of parsed events

        Returns:
            Feature dictionary
        """
        if not events:
            return {}

        # Group events by device type
        by_device = {}
        for event in events:
            if event.device_type not in by_device:
                by_device[event.device_type] = []
            by_device[event.device_type].append(event)

        features = {}

        for device_type, device_events in by_device.items():
            device_features = {
                'total_events': len(device_events),
                'error_count': sum(1 for e in device_events if e.severity in [EventSeverity.ERROR, EventSeverity.CRITICAL]),
                'warning_count': sum(1 for e in device_events if e.severity == EventSeverity.WARNING),
                'transaction_count': sum(1 for e in device_events if e.event_type == DeviceEventType.TRANSACTION),
            }

            # Time-based features
            if len(device_events) >= 2:
                time_span = (device_events[-1].timestamp - device_events[0].timestamp).total_seconds()
                if time_span > 0:
                    device_features['events_per_hour'] = len(device_events) / (time_span / 3600)
                    device_features['errors_per_hour'] = device_features['error_count'] / (time_span / 3600)

            # Battery trend (if available)
            battery_levels = [e.battery_level for e in device_events if e.battery_level is not None]
            if battery_levels:
                device_features['battery_current'] = battery_levels[-1]
                device_features['battery_min'] = min(battery_levels)
                device_features['battery_max'] = max(battery_levels)
                if len(battery_levels) >= 2:
                    # Calculate trend (simple linear regression slope)
                    device_features['battery_trend'] = self._calculate_trend(battery_levels)

            # Fill level trend (if available)
            fill_levels = [e.fill_level for e in device_events if e.fill_level is not None]
            if fill_levels:
                device_features['fill_current'] = fill_levels[-1]
                device_features['fill_min'] = min(fill_levels)
                device_features['fill_max'] = max(fill_levels)
                if len(fill_levels) >= 2:
                    device_features['fill_trend'] = self._calculate_trend(fill_levels)

            features[device_type] = device_features

        return features

    def _parse_timestamp(self, timestamp_str: str) -> datetime:
        """Parse timestamp string to datetime"""
        # Try multiple formats
        formats = [
            '%Y-%m-%dT%H:%M:%S.%fZ',
            '%Y-%m-%dT%H:%M:%S.%f',
            '%Y-%m-%dT%H:%M:%SZ',
            '%Y-%m-%dT%H:%M:%S',
            '%Y-%m-%d %H:%M:%S.%f',
            '%Y-%m-%d %H:%M:%S',
        ]

        for fmt in formats:
            try:
                return datetime.strptime(timestamp_str, fmt)
            except ValueError:
                continue

        # Fallback: use fromisoformat (Python 3.7+)
        try:
            timestamp_str = timestamp_str.replace('Z', '+00:00')
            return datetime.fromisoformat(timestamp_str)
        except ValueError:
            raise ValueError(f"Invalid log timestamp: {timestamp_str}")

    def _normalize_device_type(self, device_type: str) -> str:
        """Normalize device type to standard names"""
        mapping = {
            'PINPAD': 'pinpad',
            'CASH_DISPENSER': 'cash_dispenser',
            'CASHJACK': 'cash_dispenser',
            'CARD_READER': 'card_reader',
            'RECEIPT_PRINTER': 'receipt_printer',
            'PRINTER': 'receipt_printer',
            'SCANNER': 'scanner',
        }
        return mapping.get(device_type.upper(), device_type.lower())

    def _detect_severity(self, line: str, event_code: Optional[str], error_code: Optional[str]) -> EventSeverity:
        """Detect event severity from log line"""
        line_upper = line.upper()
        level = re.search(r'\[(CRITICAL|FATAL|ERROR|ERR|WARNING|WARN|WRN|INFO|INF|TRACE|TRC|DEBUG)\]', line_upper)
        if level:
            return {'CRITICAL': EventSeverity.CRITICAL, 'FATAL': EventSeverity.CRITICAL,
                    'ERROR': EventSeverity.ERROR, 'ERR': EventSeverity.ERROR,
                    'WARNING': EventSeverity.WARNING, 'WARN': EventSeverity.WARNING,
                    'WRN': EventSeverity.WARNING}.get(level.group(1), EventSeverity.INFO)

        if any(keyword in line_upper for keyword in ['CRITICAL', 'FATAL', 'EMERGENCY', 'EMERG']):
            return EventSeverity.CRITICAL
        if any(keyword in line_upper for keyword in ['ERROR', 'FAIL', 'EXCEPTION', 'FATAL']):
            return EventSeverity.ERROR
        if any(keyword in line_upper for keyword in ['WARNING', 'WARN']):
            return EventSeverity.WARNING

        return EventSeverity.INFO

    def _classify_event(self, line: str, event_code: Optional[str], severity: EventSeverity) -> DeviceEventType:
        """Classify event type"""
        line_upper = line.upper()

        # Check for transaction indicators
        if any(keyword in line_upper for keyword in ['TRANSACTION', 'DISPENSE', 'WITHDRAW', 'DEPOSIT', 'AMOUNT']):
            return DeviceEventType.TRANSACTION

        # Check for status changes
        if event_code and 'STATUS' in event_code:
            return DeviceEventType.STATUS_CHANGE

        # Check for maintenance
        if any(keyword in line_upper for keyword in ['MAINTENANCE', 'REFILL', 'CASH_LOAD', 'PAPER_LOAD']):
            return DeviceEventType.MAINTENANCE

        # Error or warning based on severity
        if severity in [EventSeverity.ERROR, EventSeverity.CRITICAL]:
            return DeviceEventType.ERROR
        if severity == EventSeverity.WARNING:
            return DeviceEventType.WARNING

        return DeviceEventType.TRANSACTION  # Default

    def _detect_transaction_type(self, line: str) -> Optional[str]:
        """Detect transaction type from log line"""
        line_upper = line.upper()

        if any(keyword in line_upper for keyword in ['WITHDRAW', 'DISPENSE', 'CASH_OUT']):
            return 'cash_out'
        if any(keyword in line_upper for keyword in ['DEPOSIT', 'CASH_IN']):
            return 'cash_in'
        if any(keyword in line_upper for keyword in ['CARD_READ', 'READ_CARD']):
            return 'card_read'
        if any(keyword in line_upper for keyword in ['PIN_ENTRY', 'PIN']):
            return 'pin_entry'

        return None

    def _clean_description(self, line: str) -> str:
        """Clean up log line for description"""
        # Remove excessive whitespace
        description = re.sub(r'\s+', ' ', line).strip()
        return description[:500]  # Limit length

    def _calculate_trend(self, values: List[float]) -> float:
        """
        Calculate linear trend (slope) of a series

        Args:
            values: List of values

        Returns:
            Slope of linear regression
        """
        n = len(values)
        if n < 2:
            return 0.0

        # Simple linear regression
        x_values = list(range(n))
        x_mean = sum(x_values) / n
        y_mean = sum(values) / n

        numerator = sum((x - x_mean) * (y - y_mean) for x, y in zip(x_values, values))
        denominator = sum((x - x_mean) ** 2 for x in x_values)

        if denominator == 0:
            return 0.0

        return numerator / denominator
