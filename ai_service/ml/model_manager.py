"""
Model Manager - Orchestrates ML models and predictions
"""

import pickle
import os
from datetime import datetime, timedelta
from typing import Dict, Any, Optional, List
from pathlib import Path

import numpy as np
import pandas as pd

from loguru import logger

from ai_service.predictors.time_series_predictor import (
    BatteryPredictor,
    CashDispenserPredictor,
    CardReaderPredictor,
    ForecastResult,
    ErrorRatePredictor,
)
from ai_service.predictors.health_score_engine import HealthScoreEngine, TerminalHealthScore
from ai_service.parsers.log_parser import XfsLogParser
from ai_service.utils.config import AppConfig


class ModelManager:
    """
    Manages ML models, predictions, and model lifecycle.
    """

    def __init__(self, config: AppConfig):
        self.config = config

        # Initialize components
        self.battery_predictor = BatteryPredictor()
        self.cash_dispenser_predictor = CashDispenserPredictor()
        self.card_reader_predictor = CardReaderPredictor()
        self.error_rate_predictor = ErrorRatePredictor()
        self.health_score_engine = HealthScoreEngine()
        self.log_parser = XfsLogParser()

        # Model storage
        self.models: Dict[str, Any] = {}

        # Cache for recent predictions
        self._prediction_cache: Dict[str, Dict[str, Any]] = {}
        self._cache_ttl = timedelta(minutes=10)

        # Last update times
        self._last_updated: Dict[str, datetime] = {}

    def initialize(self):
        """Initialize models and load from disk"""
        logger.info("Initializing ModelManager...")

        # Create models directory if it doesn't exist
        models_dir = Path("./models")
        models_dir.mkdir(exist_ok=True)

        # Load trained models if they exist
        self._load_models()

        logger.info("ModelManager initialized")

    def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up ModelManager...")
        self.models.clear()
        self._prediction_cache.clear()

    def predict(
        self,
        terminal_uid: str,
        device_type: str,
        device_id: Optional[str] = None,
        historical_data: Optional[pd.DataFrame] = None,
        metrics: Optional[Dict[str, Any]] = None,
        forecast_hours: Optional[int] = None,
        use_cache: bool = True,
    ) -> Optional[ForecastResult]:
        """
        Make prediction for a device
        """
        cache_key = f"{terminal_uid}:{device_type}:{device_id or ''}"

        # Check cache
        if use_cache and cache_key in self._prediction_cache:
            cached = self._prediction_cache[cache_key]
            last_update = cached.get('timestamp')
            if last_update and (datetime.now() - last_update) < self._cache_ttl:
                logger.debug(f"Using cached prediction for {cache_key}")
                return cached['result']

        try:
            result = None

            if device_type == 'pinpad':
                result = self.battery_predictor.predict(historical_data, forecast_hours=forecast_hours or self.config.prediction.forecast_horizon_hours)
            elif device_type == 'cash_dispenser':
                result = self.cash_dispenser_predictor.predict_fill_level(historical_data, forecast_hours=forecast_hours or self.config.prediction.forecast_horizon_hours)
            elif device_type == 'card_reader':
                result = self._predict_card_reader(historical_data, metrics, forecast_hours)
            elif device_type in ('scanner', 'display', 'nfc_reader'):
                result = self.error_rate_predictor.predict(
                    historical_data, device_type,
                    forecast_hours=forecast_hours or self.config.prediction.forecast_horizon_hours)
            else:
                logger.warning(f"Unknown device type for prediction: {device_type}")
                return None

            if result and use_cache:
                self._prediction_cache[cache_key] = {
                    'result': result,
                    'timestamp': datetime.now(),
                }
                self._last_updated[cache_key] = datetime.now()

            return result

        except Exception as e:
            logger.error(f"Error making prediction for {cache_key}: {e}")
            return None

    def calculate_health(
        self,
        terminal_uid: str,
        component_data: Dict[str, Dict[str, Any]],
    ) -> TerminalHealthScore:
        """
        Calculate health scores for a terminal
        """
        try:
            health = self.health_score_engine.calculate_health(
                terminal_uid,
                component_data,
            )

            cache_key = f"health:{terminal_uid}"
            self._prediction_cache[cache_key] = {
                'result': health,
                'timestamp': datetime.now(),
            }

            logger.info(
                f"Health score for {terminal_uid}: {health.overall_score:.1f}/100 "
                f"({health.critical_alerts} critical, {health.active_alerts} warnings)"
            )

            return health

        except Exception as e:
            logger.error(f"Error calculating health for {terminal_uid}: {e}")
            raise

    def process_new_metrics(self, metrics_batch: List[Dict[str, Any]]):
        """
        Process new metrics and trigger predictions
        """
        try:
            grouped = {}
            for metric in metrics_batch:
                key = (metric.get('terminal_uid'), metric.get('device_type'))
                if key not in grouped:
                    grouped[key] = []
                grouped[key].append(metric)

            for (terminal_uid, device_type), metrics in grouped.items():
                latest = metrics[-1] if metrics else {}
                self._update_health_if_needed(terminal_uid, latest)
                self._predict_if_needed(terminal_uid, device_type, latest)

            logger.info(f"Processed {len(metrics_batch)} metrics for {len(grouped)} devices")

        except Exception as e:
            logger.error(f"Error processing metrics: {e}")

    def parse_and_analyze_logs(self, logs: List[str]) -> Dict[str, Any]:
        """
        Parse logs and extract features
        """
        try:
            events = self.log_parser.parse_log_lines(logs)
            features = self.log_parser.extract_features(events)

            logger.info(
                f"Parsed {len(events)} events, extracted features for {len(features)} devices"
            )

            return {
                'events': events,
                'features': features,
            }

        except Exception as e:
            logger.error(f"Error parsing logs: {e}")
            return {
                'events': [],
                'features': {},
                'error': str(e),
            }

    def _predict_battery(self, historical_data: pd.DataFrame) -> Optional[ForecastResult]:
        """Predict battery depletion"""
        return self.battery_predictor.predict(
            historical_data,
            forecast_hours=self.config.prediction.forecast_horizon_hours,
        )

    def _predict_cash_dispenser(
        self,
        historical_data: pd.DataFrame,
        metrics: Optional[Dict[str, Any]],
    ) -> Optional[ForecastResult]:
        """Predict cash dispenser fill level"""
        if historical_data is not None and 'fill_level' in historical_data.columns:
            return self.cash_dispenser_predictor.predict_fill_level(
                historical_data,
                forecast_hours=self.config.prediction.forecast_horizon_hours,
            )
        return None

    def _predict_card_reader(
        self,
        historical_data: pd.DataFrame,
        metrics: Optional[Dict[str, Any]],
        forecast_hours: Optional[int] = None,
    ) -> Optional[ForecastResult]:
        """Predict card reader failures"""
        if metrics:
            return self.card_reader_predictor.predict_read_failure_rate(
                historical_data,
                metrics.get('transaction_count', 0),
                metrics.get('magnetic_head_hours', 0),
                error_count=metrics.get('error_count'),
                forecast_hours=forecast_hours or self.config.prediction.forecast_horizon_hours,
            )
        return None

    def _update_health_if_needed(self, terminal_uid: str, metrics: Dict[str, Any]):
        """Update health score if enough time has passed"""
        cache_key = f"health:{terminal_uid}"

        if cache_key in self._prediction_cache:
            last_update = self._prediction_cache[cache_key].get('timestamp')
            if last_update and (datetime.now() - last_update) < timedelta(minutes=30):
                return

        component_data = {
            metrics.get('device_type', 'unknown'): {
                'battery_level': metrics.get('pinpad_battery_level'),
                'encryption_errors': metrics.get('pinpad_encryption_errors', 0),
                'fill_level': metrics.get('cash_dispenser_fill_level'),
                'jam_count': metrics.get('cash_dispenser_jam_count', 0),
                'error_count': metrics.get('card_reader_error_count', 0),
            }
        }

        self.calculate_health(terminal_uid, component_data)

    def _predict_if_needed(self, terminal_uid: str, device_type: str, metrics: Dict[str, Any]):
        """Predict if enough time has passed since last prediction"""
        cache_key = f"{terminal_uid}:{device_type}"

        if cache_key in self._last_updated:
            last_update = self._last_updated[cache_key]
            if (datetime.now() - last_update) < timedelta(hours=1):
                return

        self.predict(
            terminal_uid=terminal_uid,
            device_type=device_type,
            historical_data=None,
            metrics=metrics,
        )

    def _load_models(self):
        """Load trained models from disk"""
        models_dir = Path("./models")

        for model_name in ['battery_prediction', 'cash_dispenser', 'jam_prediction', 'health_score']:
            model_path = models_dir / f"{model_name}.pkl"
            if model_path.exists():
                try:
                    with open(model_path, 'rb') as f:
                        self.models[model_name] = pickle.load(f)
                    logger.info(f"Loaded model: {model_name}")
                except Exception as e:
                    logger.warning(f"Failed to load model {model_name}: {e}")
            else:
                logger.info(f"No pretrained model found for {model_name}, will use rule-based predictions")

    def _save_models(self):
        """Save trained models to disk"""
        models_dir = Path("./models")
        models_dir.mkdir(exist_ok=True)

        for model_name, model in self.models.items():
            model_path = models_dir / f"{model_name}.pkl"
            try:
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                logger.info(f"Saved model: {model_name}")
            except Exception as e:
                logger.error(f"Failed to save model {model_name}: {e}")
