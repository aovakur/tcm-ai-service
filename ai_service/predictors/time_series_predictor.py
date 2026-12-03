"""
Time Series Predictors for ATM device monitoring
Uses linear trends and explicit heuristics for metric forecasting.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

from loguru import logger


@dataclass
class ForecastResult:
    """Result of a time-series forecast"""
    device_type: str
    device_id: str
    metric_name: str
    current_value: float
    predicted_value: float
    confidence_lower: Optional[float]
    confidence_upper: Optional[float]
    forecast_date: datetime
    trend: str  # increasing, decreasing, stable
    risk_level: str  # low, medium, high, critical

    explanation: str
    recommendation: str


class ErrorRatePredictor:
    """Extrapolate observed error fractions; this is not a failure probability model."""

    def predict(self, historical_data, device_type, forecast_hours=168):
        if historical_data is None or len(historical_data) < 10:
            return None
        recent = historical_data.tail(24)
        times = (recent['timestamp'] - recent['timestamp'].iloc[0]).dt.total_seconds() / 3600
        if times.iloc[-1] <= 0:
            return None
        values = recent['error_rate'].astype(float).to_numpy() * 100
        slope = float(np.polyfit(times.to_numpy(), values, 1)[0])
        current = float(values[-1])
        predicted = max(0.0, min(100.0, current + slope * forecast_hours))
        rate = max(current, predicted)
        risk = 'critical' if rate >= 10 else 'high' if rate >= 5 else 'medium' if rate >= 1 else 'low'
        return ForecastResult(
            device_type=device_type, device_id='',
            metric_name={'scanner': 'scan_failure_rate', 'display': 'display_error_rate',
                         'nfc_reader': 'nfc_read_failure_rate'}[device_type],
            current_value=current, predicted_value=predicted,
            confidence_lower=None, confidence_upper=None,
            forecast_date=datetime.now(timezone.utc) + timedelta(hours=forecast_hours),
            trend='increasing' if slope > 0.001 else 'decreasing' if slope < -0.001 else 'stable',
            risk_level=risk,
            explanation=f'Linear extrapolation of the latest {len(recent)} observed error rates; not a calibrated failure probability.',
            recommendation={'scanner': 'Check scanner optics, lighting and USB connection',
                            'display': 'Check display power, video cable and backlight',
                            'nfc_reader': 'Check NFC antenna, reader power and connection; try a test contactless card'}[device_type],
        )


class BatteryPredictor:
    """
    Predicts PIN pad battery depletion

    Uses historical battery level data to forecast when battery will reach critical level
    """

    CRITICAL_BATTERY_LEVEL = 10.0  # percent
    WARNING_BATTERY_LEVEL = 20.0  # percent

    def predict(
        self,
        historical_data: pd.DataFrame,
        forecast_hours: int = 168,
    ) -> Optional[ForecastResult]:
        """
        Predict when battery will reach critical level

        Args:
            historical_data: DataFrame with 'timestamp' and 'battery_level' columns
            forecast_hours: Hours to forecast ahead

        Returns:
            ForecastResult or None if insufficient data
        """
        if historical_data is None or len(historical_data) < 10:
            logger.warning("Insufficient data for battery prediction")
            return None

        try:
            # Get latest data
            latest = historical_data.iloc[-1]
            current_battery = latest['battery_level']
            last_timestamp = latest['timestamp']

            # Calculate discharge rate
            if len(historical_data) >= 2:
                first = historical_data.iloc[0]
                time_span_hours = (last_timestamp - first['timestamp']).total_seconds() / 3600
                battery_change = current_battery - first['battery_level']

                if time_span_hours > 0:
                    discharge_rate = max(0, -battery_change / time_span_hours)
                else:
                    discharge_rate = 0.01  # Default small discharge rate
            else:
                discharge_rate = 0.01  # Default assumption

            # Predict time to critical level
            if discharge_rate > 0:
                hours_to_critical = (current_battery - self.CRITICAL_BATTERY_LEVEL) / discharge_rate
                hours_to_warning = (current_battery - self.WARNING_BATTERY_LEVEL) / discharge_rate
            else:
                hours_to_critical = float('inf')
                hours_to_warning = float('inf')

            # Determine risk level
            if current_battery <= self.CRITICAL_BATTERY_LEVEL:
                risk_level = "critical"
            elif current_battery <= self.WARNING_BATTERY_LEVEL:
                risk_level = "high"
            elif hours_to_critical < 168:  # Less than 1 week
                risk_level = "medium"
            else:
                risk_level = "low"

            # Predicted value at forecast horizon
            predicted_battery = max(0, current_battery - discharge_rate * forecast_hours)

            # Explanation
            if risk_level == "critical":
                explanation = f"Battery is critically low ({current_battery:.1f}%)"
                recommendation = "Replace PIN pad battery immediately"
            elif risk_level == "high":
                explanation = f"Battery is low ({current_battery:.1f}%), will reach critical in {hours_to_critical:.0f} hours"
                recommendation = "Schedule battery replacement soon"
            elif risk_level == "medium":
                explanation = f"Battery at {current_battery:.1f}%, estimated {hours_to_critical:.0f} hours until critical"
                recommendation = "Monitor battery levels closely"
            else:
                explanation = f"Battery healthy at {current_battery:.1f}%"
                recommendation = "Continue regular monitoring"

            return ForecastResult(
                device_type="pinpad",
                device_id="",
                metric_name="battery_level",
                current_value=current_battery,
                predicted_value=predicted_battery,
                confidence_lower=max(0, current_battery - discharge_rate * forecast_hours * 0.2),
                confidence_upper=current_battery,
                forecast_date=datetime.now(timezone.utc) + timedelta(hours=forecast_hours),
                trend="decreasing",
                risk_level=risk_level,
                explanation=explanation,
                recommendation=recommendation,
            )

        except Exception as e:
            logger.error(f"Error in battery prediction: {e}")
            return None


class CashDispenserPredictor:
    """
    Predicts cash dispenser fill level and jams
    """

    CRITICAL_FILL_LEVEL = 95.0  # percent
    WARNING_FILL_LEVEL = 85.0  # percent

    def predict_fill_level(
        self,
        historical_data: pd.DataFrame,
        forecast_hours: int = 168,
    ) -> Optional[ForecastResult]:
        """
        Predict when cash dispenser will be full

        Args:
            historical_data: DataFrame with 'timestamp' and 'fill_level' columns
            forecast_hours: Hours to forecast ahead

        Returns:
            ForecastResult or None
        """
        if historical_data is None or len(historical_data) < 10:
            logger.warning("Insufficient data for fill level prediction")
            return None

        try:
            latest = historical_data.iloc[-1]
            current_fill = latest['fill_level']
            last_timestamp = latest['timestamp']

            # Calculate fill rate
            if len(historical_data) >= 2:
                first = historical_data.iloc[0]
                time_span_hours = (last_timestamp - first['timestamp']).total_seconds() / 3600
                fill_change = current_fill - first['fill_level']

                if time_span_hours > 0:
                    fill_rate = fill_change / time_span_hours  # % per hour
                else:
                    fill_rate = 0.5  # Default fill rate
            else:
                fill_rate = 0.5

            # Predict time to full
            if fill_rate > 0:
                hours_to_full = (100.0 - current_fill) / fill_rate
            else:
                hours_to_full = float('inf')

            # Determine risk level
            if current_fill >= self.CRITICAL_FILL_LEVEL:
                risk_level = "critical"
            elif current_fill >= self.WARNING_FILL_LEVEL:
                risk_level = "high"
            elif hours_to_full < 168:
                risk_level = "medium"
            else:
                risk_level = "low"

            # Predicted value
            predicted_fill = max(0, min(100, current_fill + fill_rate * forecast_hours))

            # Explanation
            if risk_level == "critical":
                explanation = f"Cash dispenser nearly full ({current_fill:.1f}%)"
                recommendation = "Schedule cash collection immediately"
            elif risk_level == "high":
                explanation = f"Cash dispenser at {current_fill:.1f}%, will be full in {hours_to_full:.0f} hours"
                recommendation = "Plan cash collection soon"
            elif risk_level == "medium":
                explanation = f"Cash dispenser at {current_fill:.1f}%, estimated {hours_to_full:.0f} hours until full"
                recommendation = "Monitor fill levels"
            else:
                explanation = f"Cash dispenser at normal level ({current_fill:.1f}%)"
                recommendation = "No action needed"

            return ForecastResult(
                device_type="cash_dispenser",
                device_id="",
                metric_name="fill_level",
                current_value=current_fill,
                predicted_value=predicted_fill,
                confidence_lower=current_fill,
                confidence_upper=min(100, current_fill + fill_rate * forecast_hours * 1.2),
                forecast_date=datetime.now(timezone.utc) + timedelta(hours=forecast_hours),
                trend="increasing",
                risk_level=risk_level,
                explanation=explanation,
                recommendation=recommendation,
            )

        except Exception as e:
            logger.error(f"Error in fill level prediction: {e}")
            return None

    def predict_jam_risk(
        self,
        error_history: pd.DataFrame,
        jam_count: int,
        transaction_count: int,
    ) -> Optional[ForecastResult]:
        """
        Predict jam risk based on error patterns

        Args:
            error_history: DataFrame with recent errors
            jam_count: Current jam count
            transaction_count: Total transaction count

        Returns:
            ForecastResult or None
        """
        if transaction_count == 0:
            return None

        try:
            # Calculate jam rate
            jam_rate = jam_count / transaction_count

            # Calculate recent error rate
            if error_history is not None and len(error_history) > 0:
                recent_errors = len(error_history)
                # Assume errors are from last 24 hours
                errors_per_hour = recent_errors / 24.0
            else:
                errors_per_hour = 0.0

            # Determine risk
            if jam_rate > 0.05 or errors_per_hour > 10:
                risk_level = "critical"
            elif jam_rate > 0.02 or errors_per_hour > 5:
                risk_level = "high"
            elif jam_rate > 0.01 or errors_per_hour > 2:
                risk_level = "medium"
            else:
                risk_level = "low"

            jam_percentage = min(100, jam_rate * 1000)

            if risk_level in ["critical", "high"]:
                explanation = f"High jam risk: {jam_count} jams in {transaction_count} transactions"
                recommendation = "Inspect and clean cash dispenser mechanisms"
            elif risk_level == "medium":
                explanation = f"Moderate jam risk: {jam_count} jams in {transaction_count} transactions"
                recommendation = "Schedule preventive maintenance"
            else:
                explanation = f"Low jam risk: {jam_count} jams in {transaction_count} transactions"
                recommendation = "Continue regular monitoring"

            return ForecastResult(
                device_type="cash_dispenser",
                device_id="",
                metric_name="jam_risk",
                current_value=jam_percentage,
                predicted_value=min(100, jam_percentage * 1.2),
                confidence_lower=jam_percentage * 0.8,
                confidence_upper=jam_percentage * 1.5,
                forecast_date=datetime.now() + timedelta(hours=168),
                trend="increasing" if risk_level in ["critical", "high"] else "stable",
                risk_level=risk_level,
                explanation=explanation,
                recommendation=recommendation,
            )

        except Exception as e:
            logger.error(f"Error in jam risk prediction: {e}")
            return None


class CardReaderPredictor:
    """
    Predicts card reader failures
    """

    def predict_read_failure_rate(
        self,
        error_history: pd.DataFrame,
        transaction_count: int,
        magnetic_head_hours: float = 0,
        error_count: Optional[int] = None,
        forecast_hours: int = 168,
    ) -> Optional[ForecastResult]:
        """
        Predict card reader read failure rate

        Args:
            error_history: DataFrame with recent errors
            transaction_count: Total transaction count
            magnetic_head_hours: Usage hours of magnetic head

        Returns:
            ForecastResult or None
        """
        if transaction_count <= 0:
            return None

        try:
            # Calculate current error rate
            if error_count is not None:
                error_count = max(0, error_count)
            elif error_history is not None and len(error_history) > 0:
                error_count = len(error_history)
            else:
                error_count = 0

            error_rate = error_count / transaction_count

            # Magnetic head wear (typical lifespan: 1-2 million cards)
            max_head_lifespan = 1500000  # cards
            head_wear = min(100, (magnetic_head_hours / 10000) * 100)  # Simplified model

            # Determine risk
            if error_rate > 0.05 or head_wear > 80:
                risk_level = "critical"
            elif error_rate > 0.02 or head_wear > 60:
                risk_level = "high"
            elif error_rate > 0.01 or head_wear > 40:
                risk_level = "medium"
            else:
                risk_level = "low"

            # Predicted error rate (assuming slight increase)
            predicted_error_rate = min(1.0, error_rate * (1 + 0.1 * forecast_hours / 168))

            if risk_level in ["critical", "high"]:
                explanation = f"High read failure rate: {error_rate:.2%} errors"
                recommendation = "Clean or replace magnetic head"
            elif risk_level == "medium":
                explanation = f"Moderate error rate: {error_rate:.2%} errors"
                recommendation = "Schedule cleaning"
            else:
                explanation = f"Low error rate: {error_rate:.2%} errors"
                recommendation = "Continue regular monitoring"

            return ForecastResult(
                device_type="card_reader",
                device_id="",
                metric_name="read_failure_rate",
                current_value=error_rate * 100,
                predicted_value=predicted_error_rate * 100,
                confidence_lower=max(0, error_rate * 0.8 * 100),
                confidence_upper=error_rate * 1.3 * 100,
                forecast_date=datetime.now(timezone.utc) + timedelta(hours=forecast_hours),
                trend="increasing",
                risk_level=risk_level,
                explanation=explanation,
                recommendation=recommendation,
            )

        except Exception as e:
            logger.error(f"Error in card reader prediction: {e}")
            return None
