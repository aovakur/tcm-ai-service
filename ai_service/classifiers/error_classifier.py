"""
Error Classification Module - Classifies ATM errors by type, severity, and component
Stores classified errors for ML model training
"""

import re
from datetime import datetime
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum


class ErrorSeverity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ErrorCategory(str, Enum):
    # PIN Pad errors
    PINPAD_BATTERY = "pinpad_battery"
    PINPAD_ENCRYPTION = "pinpad_encryption"
    PINPAD_BUTTON = "pinpad_button"
    PINPAD_TEMPERATURE = "pinpad_temperature"

    # Cash Dispenser errors
    CASH_JAM = "cash_jam"
    CASH_EMPTY = "cash_empty"
    CASH_FULL = "cash_full"
    CASH_SENSOR = "cash_sensor"
    CASH_TEMPERATURE = "cash_temperature"

    # Card Reader errors
    CARD_READ_ERROR = "card_read_error"
    CARD_JAM = "card_jam"
    CARD_HEAD_WEAR = "card_head_wear"

    # Receipt Printer errors
    PAPER_EMPTY = "paper_empty"
    PRINTER_JAM = "printer_jam"
    PRINTER_TEMPERATURE = "printer_temperature"
    PRINTER_HEAD_WEAR = "printer_head_wear"

    # Scanner errors
    SCANNER_ERROR = "scanner_error"
    SCANNER_LASER = "scanner_laser"

    # Communication errors
    COMM_ERROR = "communication"
    XFS_ERROR = "xfs_error"

    # Unknown
    UNKNOWN = "unknown"


@dataclass
class ErrorClassification:
    """Result of error classification"""
    error_id: str = field(default_factory=lambda: str(datetime.now().timestamp()))
    terminal_uid: str = ""
    raw_message: str = ""
    category: ErrorCategory = ErrorCategory.UNKNOWN
    severity: ErrorSeverity = ErrorSeverity.LOW
    component: str = ""
    device_type: str = ""
    description: str = ""
    recommendation: str = ""
    confidence: float = 0.0
    keywords: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_id": self.error_id,
            "terminal_uid": self.terminal_uid,
            "raw_message": self.raw_message,
            "category": self.category.value,
            "severity": self.severity.value,
            "component": self.component,
            "device_type": self.device_type,
            "description": self.description,
            "recommendation": self.recommendation,
            "confidence": self.confidence,
            "keywords": self.keywords,
            "timestamp": self.timestamp.isoformat(),
        }


class ErrorClassifier:
    """
    Classifies ATM errors based on keyword matching and pattern recognition.

    This is the foundation for ML training - all classified errors are stored
    and can be used to train a more sophisticated model later.
    """

    # Keyword patterns for each error category
    PATTERNS = {
        ErrorCategory.PINPAD_BATTERY: {
            "keywords": ["battery", "batt", "battery_level", "battery_level_low",
                        "battery low", "разрядка", "батарейк", "battery_voltage"],
            "component": "pinpad",
            "device_type": "pinpad",
            "severity_map": {
                "low": ["battery_level_low", "battery low"],
                "high": ["battery_critical", "battery dead", "разрядка"],
            },
        },
        ErrorCategory.PINPAD_ENCRYPTION: {
            "keywords": ["encryption", "encrypt", "pinpad_encrypt", "security",
                        "crypt", "шифрован", "pin_security"],
            "component": "pinpad",
            "device_type": "pinpad",
        },
        ErrorCategory.PINPAD_BUTTON: {
            "keywords": ["button", "key", " keypad", "pinpad_button", "按键",
                        "кнопк", "button_error", "key_error"],
            "component": "pinpad",
            "device_type": "pinpad",
        },
        ErrorCategory.PINPAD_TEMPERATURE: {
            "keywords": ["pinpad_temp", "pinpad_temperature", "pinpad_overheat",
                        "pinpad_temp_high", "pinpad overhea"],
            "component": "pinpad",
            "device_type": "pinpad",
        },
        ErrorCategory.CASH_JAM: {
            "keywords": ["jam", "stick", "clog", "cash_jam", "bill_jam",
                        "note_jam", "замят", "застрев", "jam_detected", "cash_dispenser_jam"],
            "component": "cash_dispenser",
            "device_type": "cash_dispenser",
        },
        ErrorCategory.CASH_EMPTY: {
            "keywords": ["empty", "no_cash", "no_bill", "no_note", "cash_empty",
                        "empty_cassette", "no_money", "пуст", "no_cash_detected"],
            "component": "cash_dispenser",
            "device_type": "cash_dispenser",
        },
        ErrorCategory.CASH_FULL: {
            "keywords": ["full", "cash_full", "cassette_full", "fill_level",
                        "full_cassette", "满", "cash_full_detected"],
            "component": "cash_dispenser",
            "device_type": "cash_dispenser",
        },
        ErrorCategory.CASH_SENSOR: {
            "keywords": ["sensor", "sensor_error", "sensor_fail", "cash_sensor",
                        "sensor_malfunction", "сенсор", "sensor_timeout"],
            "component": "cash_dispenser",
            "device_type": "cash_dispenser",
        },
        ErrorCategory.CASH_TEMPERATURE: {
            "keywords": ["cash_temp", "cash_temperature", "cash_overheat",
                        "cash_temp_high", "cash_overhea"],
            "component": "cash_dispenser",
            "device_type": "cash_dispenser",
        },
        ErrorCategory.CARD_READ_ERROR: {
            "keywords": ["read_error", "read_fail", "card_read", "card_reader_error",
                        "magstripe", "chip_read", "read_failure", "чтан", "card_error"],
            "component": "card_reader",
            "device_type": "card_reader",
        },
        ErrorCategory.CARD_JAM: {
            "keywords": ["card_jam", "card_stuck", "card_insert", "card_eject",
                        "card jam", "卡", "card_insertion"],
            "component": "card_reader",
            "device_type": "card_reader",
        },
        ErrorCategory.CARD_HEAD_WEAR: {
            "keywords": ["head_wear", "magnetic_head", "head_worn", "mag_head",
                        "head_wear_level", "磁头"],
            "component": "card_reader",
            "device_type": "card_reader",
        },
        ErrorCategory.PAPER_EMPTY: {
            "keywords": ["paper_empty", "no_paper", "out_of_paper", "paper_low",
                        "receipt_paper", "empty_paper", "бумаг", "paper_level_low"],
            "component": "receipt_printer",
            "device_type": "receipt_printer",
        },
        ErrorCategory.PRINTER_JAM: {
            "keywords": ["printer_jam", "paper_jam", "paper_stuck", "printer_stuck",
                        "paper path", "printer jam", "замят"],
            "component": "receipt_printer",
            "device_type": "receipt_printer",
        },
        ErrorCategory.PRINTER_TEMPERATURE: {
            "keywords": ["printer_temp", "printer_temperature", "printer_overheat",
                        "thermal_head", "printer_temp_high"],
            "component": "receipt_printer",
            "device_type": "receipt_printer",
        },
        ErrorCategory.PRINTER_HEAD_WEAR: {
            "keywords": ["head_wear", "print_head", "head_worn", "thermal_head_wear",
                        "print_head_wear"],
            "component": "receipt_printer",
            "device_type": "receipt_printer",
        },
        ErrorCategory.SCANNER_ERROR: {
            "keywords": ["scanner_error", "scan_error", "scanner_fail", "barcode",
                        "scanner_timeout", "scanner_malfunction", "сканер"],
            "component": "scanner",
            "device_type": "scanner",
        },
        ErrorCategory.SCANNER_LASER: {
            "keywords": ["laser", "laser_error", "laser_wear", "scanner_laser",
                        "laser_malfunction"],
            "component": "scanner",
            "device_type": "scanner",
        },
        ErrorCategory.COMM_ERROR: {
            "keywords": ["communication", "comm_error", "timeout", "connection",
                        "network", "tcp", "socket", "connection_lost", "通信"],
            "component": "communication",
            "device_type": "communication",
        },
        ErrorCategory.XFS_ERROR: {
            "keywords": ["xfs", "xfSError", "XFS_ERROR", "xfs_error",
                        "xfsm", "XFS_STATE", "XFS_SUCCESS"],
            "component": "xfs",
            "device_type": "xfs",
        },
    }

    # Severity keywords
    SEVERITY_KEYWORDS = {
        ErrorSeverity.CRITICAL: ["critical", "fatal", "emergency", "emerge",
                                 "stop", "down", "ошибка", "error", "fail"],
        ErrorSeverity.HIGH: ["high", "major", "serious", "urgent", "критич"],
        ErrorSeverity.MEDIUM: ["medium", "moderate", "warning", "warn", "предупр"],
        ErrorSeverity.LOW: ["low", "minor", "info", "information", "инфо"],
    }

    def classify(self, terminal_uid: str, message: str) -> ErrorClassification:
        """
        Classify an error message

        Args:
            terminal_uid: Terminal unique identifier
            message: Error message to classify

        Returns:
            ErrorClassification result
        """
        result = ErrorClassification(
            terminal_uid=terminal_uid,
            raw_message=message,
        )

        if not message or not message.strip():
            result.description = "Empty error message"
            return result

        message_lower = message.lower()

        # Find matching category by keyword overlap
        best_match = None
        best_score = 0
        matched_keywords = []

        for category, pattern in self.PATTERNS.items():
            keywords = pattern["keywords"]
            score = 0
            for kw in keywords:
                if kw.lower() in message_lower:
                    score += 1
                    matched_keywords.append(kw)

            if score > best_score:
                best_score = score
                best_match = category

        if best_match:
            result.category = best_match
            result.component = self.PATTERNS[best_match]["component"]
            result.device_type = self.PATTERNS[best_match]["device_type"]
            result.keywords = matched_keywords
            result.confidence = min(0.95, best_score * 0.3)
        else:
            result.category = ErrorCategory.UNKNOWN
            result.description = "No matching category found"
            result.confidence = 0.1

        # Determine severity
        result.severity = self._detect_severity(message)

        # Generate description and recommendation
        result.description, result.recommendation = self._get_description_and_recommendation(result)

        return result

    def _detect_severity(self, message: str) -> ErrorSeverity:
        """Detect error severity from message content"""
        message_lower = message.lower()

        for severity, keywords in self.SEVERITY_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in message_lower:
                    return severity

        return ErrorSeverity.MEDIUM  # Default

    def _get_description_and_recommendation(
        self, result: ErrorClassification
    ) -> tuple:
        """Get human-readable description and recommendation"""
        descriptions = {
            ErrorCategory.PINPAD_BATTERY: (
                "PIN Pad battery issue detected",
                "Check and replace PIN Pad battery if below 20%",
            ),
            ErrorCategory.PINPAD_ENCRYPTION: (
                "PIN Pad encryption error detected",
                "Check PIN Pad security module and encryption keys",
            ),
            ErrorCategory.PINPAD_BUTTON: (
                "PIN Pad button/key error detected",
                "Inspect PIN Pad keypad for stuck or damaged buttons",
            ),
            ErrorCategory.PINPAD_TEMPERATURE: (
                "PIN Pad temperature issue detected",
                "Check PIN Pad ventilation and operating temperature",
            ),
            ErrorCategory.CASH_JAM: (
                "Cash dispenser jam detected",
                "Inspect cash path and clean sensors/mechanisms",
            ),
            ErrorCategory.CASH_EMPTY: (
                "Cash dispenser empty - no bills available",
                "Load cash into cash dispenser cassettes",
            ),
            ErrorCategory.CASH_FULL: (
                "Cash dispenser full - collection needed",
                "Collect cash from cash dispenser",
            ),
            ErrorCategory.CASH_SENSOR: (
                "Cash dispenser sensor error detected",
                "Check and clean cash dispenser sensors",
            ),
            ErrorCategory.CASH_TEMPERATURE: (
                "Cash dispenser temperature issue detected",
                "Check cash dispenser ventilation and cooling",
            ),
            ErrorCategory.CARD_READ_ERROR: (
                "Card reader read error detected",
                "Clean or replace card reader magnetic head/chip reader",
            ),
            ErrorCategory.CARD_JAM: (
                "Card reader jam detected",
                "Remove stuck card and inspect card path",
            ),
            ErrorCategory.CARD_HEAD_WEAR: (
                "Card reader magnetic head wear detected",
                "Schedule magnetic head replacement",
            ),
            ErrorCategory.PAPER_EMPTY: (
                "Receipt printer paper empty",
                "Load receipt paper into printer",
            ),
            ErrorCategory.PRINTER_JAM: (
                "Receipt printer jam detected",
                "Remove jammed paper and inspect printer path",
            ),
            ErrorCategory.PRINTER_TEMPERATURE: (
                "Receipt printer temperature issue detected",
                "Check printer ventilation and thermal head",
            ),
            ErrorCategory.PRINTER_HEAD_WEAR: (
                "Receipt printer head wear detected",
                "Schedule printer head replacement",
            ),
            ErrorCategory.SCANNER_ERROR: (
                "Scanner error detected",
                "Clean scanner lens and check connections",
            ),
            ErrorCategory.SCANNER_LASER: (
                "Scanner laser issue detected",
                "Schedule scanner laser replacement",
            ),
            ErrorCategory.COMM_ERROR: (
                "Communication error detected",
                "Check network connections and TCP/IP settings",
            ),
            ErrorCategory.XFS_ERROR: (
                "XFS interface error detected",
                "Check XFS middleware and device driver status",
            ),
            ErrorCategory.UNKNOWN: (
                "Unclassified error",
                "Review error message and add classification rules if needed",
            ),
        }

        return descriptions.get(
            result.category,
            (result.category.value, "No recommendation available"),
        )

    def batch_classify(
        self, terminal_uid: str, messages: List[str]
    ) -> List[ErrorClassification]:
        """
        Classify multiple error messages

        Args:
            terminal_uid: Terminal unique identifier
            messages: List of error messages

        Returns:
            List of ErrorClassification results
        """
        return [self.classify(terminal_uid, msg) for msg in messages]
