"""
Health Score Engine - Calculates overall and component health scores
"""

import numpy as np
from datetime import datetime
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

from loguru import logger


@dataclass
class ComponentHealth:
    """Health score for a single component"""
    component: str
    score: float  # 0-100
    status: str  # healthy, warning, critical
    metrics: Dict[str, Any] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)


@dataclass
class TerminalHealthScore:
    """Overall health score for a terminal"""
    terminal_uid: str
    timestamp: datetime
    overall_score: float  # 0-100
    components: Dict[str, ComponentHealth] = field(default_factory=dict)
    active_alerts: int = 0
    critical_alerts: int = 0
    recommendations: List[str] = field(default_factory=list)


class HealthScoreEngine:
    """
    Calculates health scores for ATM terminals and components.

    Uses weighted average of component scores with decay factors
    for recent errors and trends.
    """

    # Component weights (must sum to 1.0)
    COMPONENT_WEIGHTS = {
        'pinpad': 0.20,
        'cash_dispenser': 0.30,
        'card_reader': 0.20,
        'receipt_printer': 0.15,
        'scanner': 0.15,
    }

    def calculate_health(
        self,
        terminal_uid: str,
        component_data: Dict[str, Dict[str, Any]],
    ) -> TerminalHealthScore:
        """
        Calculate health scores for all components and overall

        Args:
            terminal_uid: Terminal unique identifier
            component_data: Dictionary with component metrics

            Example:
            {
                'pinpad': {
                    'battery_level': 85.0,
                    'encryption_errors': 2,
                    'button_errors': 0,
                    'temperature': 45.0,
                },
                'cash_dispenser': {
                    'fill_level': 75.0,
                    'jam_count': 3,
                    'transaction_count': 1000,
                    'sensor_errors': 1,
                },
                ...
            }

        Returns:
            TerminalHealthScore
        """
        components = {}
        all_recommendations = []
        active_alerts = 0
        critical_alerts = 0

        # Calculate score for each component
        for component_name, metrics in component_data.items():
            component = self._calculate_component_health(
                component_name,
                metrics,
            )
            components[component_name] = component
            all_recommendations.extend(component.recommendations)

            if component.status == "warning":
                active_alerts += 1
            elif component.status == "critical":
                critical_alerts += 1
                active_alerts += 1

        # Calculate weighted overall score
        overall_score = self._calculate_overall_score(components)

        # Determine overall status
        if critical_alerts > 0:
            overall_status = "critical"
        elif active_alerts > 0:
            overall_status = "warning"
        else:
            overall_status = "healthy"

        # Generate overall recommendations
        if overall_status == "critical":
            all_recommendations.insert(0, "Critical issues detected - immediate attention required")
        elif overall_status == "warning":
            all_recommendations.insert(0, "Warning conditions detected - schedule maintenance")

        return TerminalHealthScore(
            terminal_uid=terminal_uid,
            timestamp=datetime.now(),
            overall_score=overall_score,
            components=components,
            active_alerts=active_alerts,
            critical_alerts=critical_alerts,
            recommendations=all_recommendations,
        )

    def _calculate_component_health(
        self,
        component: str,
        metrics: Dict[str, Any],
    ) -> ComponentHealth:
        """Calculate health score for a single component"""

        if component == 'pinpad':
            return self._calculate_pinpad_health(metrics)
        elif component == 'cash_dispenser':
            return self._calculate_cash_dispenser_health(metrics)
        elif component == 'card_reader':
            return self._calculate_card_reader_health(metrics)
        elif component == 'receipt_printer':
            return self._calculate_receipt_printer_health(metrics)
        elif component == 'scanner':
            return self._calculate_scanner_health(metrics)
        else:
            logger.warning(f"Unknown component: {component}")
            return ComponentHealth(
                component=component,
                score=50.0,
                status="warning",
                metrics=metrics,
                recommendations=["Unknown component type"],
            )

    def _calculate_pinpad_health(self, metrics: Dict[str, Any]) -> ComponentHealth:
        """Calculate PIN pad health score"""
        score = 100.0
        recommendations = []

        # Battery level (weight: 40%)
        battery_level = metrics.get('battery_level', 100.0)
        if battery_level <= 10:
            score -= 40
            recommendations.append("Replace PIN pad battery immediately")
        elif battery_level <= 20:
            score -= 25
            recommendations.append("Schedule battery replacement")
        elif battery_level <= 30:
            score -= 10

        # Encryption errors (weight: 30%)
        encryption_errors = metrics.get('encryption_errors', 0)
        if encryption_errors > 10:
            score -= 30
            recommendations.append("High encryption error rate - check PIN pad security module")
        elif encryption_errors > 5:
            score -= 15
        elif encryption_errors > 0:
            score -= 5

        # Button errors (weight: 20%)
        button_errors = metrics.get('button_errors', 0)
        if button_errors > 5:
            score -= 20
            recommendations.append("PIN pad button matrix showing errors")
        elif button_errors > 0:
            score -= 10

        # Temperature (weight: 10%)
        temperature = metrics.get('temperature', 40.0)
        if temperature > 70:
            score -= 10
            recommendations.append("PIN pad overheating")
        elif temperature > 60:
            score -= 5

        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 50:
            status = "warning"
        else:
            status = "critical"

        return ComponentHealth(
            component="pinpad",
            score=max(0, score),
            status=status,
            metrics=metrics,
            recommendations=recommendations,
        )

    def _calculate_cash_dispenser_health(self, metrics: Dict[str, Any]) -> ComponentHealth:
        """Calculate cash dispenser health score"""
        score = 100.0
        recommendations = []

        # Fill level (weight: 25%)
        fill_level = metrics.get('fill_level', 0)
        if fill_level >= 95:
            score -= 25
            recommendations.append("Cash dispenser nearly full - collect cash immediately")
        elif fill_level >= 85:
            score -= 15
            recommendations.append("Schedule cash collection soon")
        elif fill_level >= 70:
            score -= 5

        # Jam rate (weight: 35%)
        jam_count = metrics.get('jam_count', 0)
        transaction_count = metrics.get('transaction_count', 1)
        jam_rate = jam_count / max(1, transaction_count)

        if jam_rate > 0.05:
            score -= 35
            recommendations.append("High jam rate - inspect and clean mechanisms")
        elif jam_rate > 0.02:
            score -= 20
            recommendations.append("Elevated jam rate - schedule cleaning")
        elif jam_rate > 0.01:
            score -= 10

        # Sensor errors (weight: 25%)
        sensor_errors = metrics.get('sensor_errors', 0)
        if sensor_errors > 5:
            score -= 25
            recommendations.append("Multiple sensor errors - check wiring and sensors")
        elif sensor_errors > 2:
            score -= 15
        elif sensor_errors > 0:
            score -= 5

        # Temperature (weight: 15%)
        temperature = metrics.get('temperature', 35.0)
        if temperature > 60:
            score -= 15
            recommendations.append("Cash dispenser overheating")
        elif temperature > 50:
            score -= 5

        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 50:
            status = "warning"
        else:
            status = "critical"

        return ComponentHealth(
            component="cash_dispenser",
            score=max(0, score),
            status=status,
            metrics=metrics,
            recommendations=recommendations,
        )

    def _calculate_card_reader_health(self, metrics: Dict[str, Any]) -> ComponentHealth:
        """Calculate card reader health score"""
        score = 100.0
        recommendations = []

        # Error rate (weight: 40%)
        error_count = metrics.get('error_count', 0)
        transaction_count = metrics.get('transaction_count', 1)
        error_rate = error_count / max(1, transaction_count)

        if error_rate > 0.05:
            score -= 40
            recommendations.append("High card read error rate - clean or replace head")
        elif error_rate > 0.02:
            score -= 25
            recommendations.append("Elevated error rate - schedule cleaning")
        elif error_rate > 0.01:
            score -= 10

        # Jam count (weight: 30%)
        jam_count = metrics.get('jam_count', 0)
        if jam_count > 5:
            score -= 30
            recommendations.append("Multiple card jams - inspect card path")
        elif jam_count > 2:
            score -= 15
        elif jam_count > 0:
            score -= 5

        # Magnetic head wear (weight: 20%)
        head_hours = metrics.get('magnetic_head_hours', 0)
        head_wear_percent = min(100, (head_hours / 10000) * 100)
        if head_wear_percent > 80:
            score -= 20
            recommendations.append("Magnetic head near end of life - prepare replacement")
        elif head_wear_percent > 60:
            score -= 10
        elif head_wear_percent > 40:
            score -= 5

        # Temperature (weight: 10%)
        temperature = metrics.get('temperature', 35.0)
        if temperature > 55:
            score -= 10
            recommendations.append("Card reader overheating")
        elif temperature > 45:
            score -= 5

        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 50:
            status = "warning"
        else:
            status = "critical"

        return ComponentHealth(
            component="card_reader",
            score=max(0, score),
            status=status,
            metrics=metrics,
            recommendations=recommendations,
        )

    def _calculate_receipt_printer_health(self, metrics: Dict[str, Any]) -> ComponentHealth:
        """Calculate receipt printer health score"""
        score = 100.0
        recommendations = []

        # Paper level (weight: 30%)
        paper_level = metrics.get('paper_level', 100.0)
        if paper_level <= 5:
            score -= 30
            recommendations.append("Receipt paper nearly empty - refill immediately")
        elif paper_level <= 15:
            score -= 15
            recommendations.append("Low receipt paper - refill soon")
        elif paper_level <= 30:
            score -= 5

        # Print count / head wear (weight: 35%)
        head_wear = metrics.get('head_wear', 0)
        if head_wear > 90:
            score -= 35
            recommendations.append("Printer head near end of life - replace soon")
        elif head_wear > 70:
            score -= 20
            recommendations.append("Printer head showing wear")
        elif head_wear > 50:
            score -= 10

        # Motor errors (weight: 20%)
        motor_errors = metrics.get('motor_errors', 0)
        if motor_errors > 3:
            score -= 20
            recommendations.append("Printer motor errors - check mechanism")
        elif motor_errors > 0:
            score -= 10

        # Temperature (weight: 15%)
        temperature = metrics.get('temperature', 40.0)
        if temperature > 70:
            score -= 15
            recommendations.append("Printer overheating")
        elif temperature > 60:
            score -= 5

        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 50:
            status = "warning"
        else:
            status = "critical"

        return ComponentHealth(
            component="receipt_printer",
            score=max(0, score),
            status=status,
            metrics=metrics,
            recommendations=recommendations,
        )

    def _calculate_scanner_health(self, metrics: Dict[str, Any]) -> ComponentHealth:
        """Calculate scanner health score"""
        score = 100.0
        recommendations = []

        # Error rate (weight: 40%)
        error_count = metrics.get('error_count', 0)
        transaction_count = metrics.get('transaction_count', 1)
        error_rate = error_count / max(1, transaction_count)

        if error_rate > 0.05:
            score -= 40
            recommendations.append("High scan error rate - clean lens")
        elif error_rate > 0.02:
            score -= 25
            recommendations.append("Elevated scan errors")
        elif error_rate > 0.01:
            score -= 10

        # Laser hours (weight: 30%)
        laser_hours = metrics.get('laser_hours', 0)
        laser_wear = min(100, (laser_hours / 5000) * 100)
        if laser_wear > 80:
            score -= 30
            recommendations.append("Scanner laser near end of life")
        elif laser_wear > 60:
            score -= 15
        elif laser_wear > 40:
            score -= 5

        # Temperature (weight: 15%)
        temperature = metrics.get('temperature', 35.0)
        if temperature > 55:
            score -= 15
            recommendations.append("Scanner overheating")
        elif temperature > 45:
            score -= 5

        # Additional errors (weight: 15%)
        other_errors = metrics.get('other_errors', 0)
        if other_errors > 5:
            score -= 15
            recommendations.append("Multiple scanner errors - check connections")
        elif other_errors > 0:
            score -= 5

        # Determine status
        if score >= 80:
            status = "healthy"
        elif score >= 50:
            status = "warning"
        else:
            status = "critical"

        return ComponentHealth(
            component="scanner",
            score=max(0, score),
            status=status,
            metrics=metrics,
            recommendations=recommendations,
        )

    def _calculate_overall_score(self, components: Dict[str, ComponentHealth]) -> float:
        """Calculate weighted overall health score"""
        total_weight = 0
        weighted_score = 0

        for component_name, component in components.items():
            weight = self.COMPONENT_WEIGHTS.get(component_name, 0.1)
            weighted_score += component.score * weight
            total_weight += weight

        if total_weight == 0:
            return 50.0

        return round(weighted_score / total_weight, 1)
