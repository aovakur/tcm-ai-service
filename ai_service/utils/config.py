"""
Configuration loader for AI Service
Loads configuration from YAML files and environment variables
"""

import os
from urllib.parse import quote
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Optional

import yaml
from dotenv import load_dotenv


load_dotenv(Path(__file__).resolve().parents[2] / '.env')


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8050
    workers: int = 2


@dataclass
class DatabaseConfig:
    host: str = "localhost"
    port: int = 5432
    name: str = "tcm_monitoring"
    user: str = ""
    password: str = ""
    pool_size: int = 10
    max_overflow: int = 20

    @property
    def url(self) -> str:
        return f"postgresql://{quote(self.user, safe='')}:{quote(self.password, safe='')}@{self.host}:{self.port}/{self.name}"

    @property
    def async_url(self) -> str:
        return f"postgresql+asyncpg://{quote(self.user, safe='')}:{quote(self.password, safe='')}@{self.host}:{self.port}/{self.name}"


@dataclass
class RabbitMQConfig:
    host: str = "localhost"
    port: int = 5672
    user: str = ""
    password: str = ""
    xfs_events_queue: str = "xfs_events"
    predictions_queue: str = "ai_predictions"

    @property
    def url(self) -> str:
        return f"amqp://{quote(self.user, safe='')}:{quote(self.password, safe='')}@{self.host}:{self.port}/"


@dataclass
class RedisConfig:
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str = ""

    @property
    def redis_url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/{self.db}"
        return f"redis://{self.host}:{self.port}/{self.db}"


@dataclass
class ModelConfig:
    model_path: str = ""
    retrain_interval_hours: int = 24
    min_data_points: int = 100


@dataclass
class PredictionConfig:
    forecast_horizon_hours: int = 168
    confidence_level: float = 0.95
    update_interval_seconds: int = 300


@dataclass
class MlModelsConfig:
    battery_prediction: ModelConfig = field(default_factory=ModelConfig)
    cash_dispenser: ModelConfig = field(default_factory=ModelConfig)
    jam_prediction: ModelConfig = field(default_factory=ModelConfig)
    health_score: ModelConfig = field(default_factory=ModelConfig)


@dataclass
class LogAnalysisConfig:
    batch_size: int = 1000
    processing_interval_seconds: int = 60
    max_log_age_hours: int = 720


@dataclass
class AppConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    rabbitmq: RabbitMQConfig = field(default_factory=RabbitMQConfig)
    redis: RedisConfig = field(default_factory=RedisConfig)
    ml_models: MlModelsConfig = field(default_factory=MlModelsConfig)
    prediction: PredictionConfig = field(default_factory=PredictionConfig)
    log_analysis: LogAnalysisConfig = field(default_factory=LogAnalysisConfig)


def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load configuration from YAML file and override with environment variables

    Args:
        config_path: Path to config.yaml. If None, uses default path

    Returns:
        AppConfig instance
    """
    if config_path is None:
        config_path = str(Path(__file__).parent.parent / "config.yaml")

    config = AppConfig()

    if not os.path.exists(config_path):
        print(f"Warning: Config file not found at {config_path}, using defaults")
        _apply_env_overrides(config)
        return config

    with open(config_path, 'r', encoding='utf-8') as f:
        yaml_config = yaml.safe_load(f)

    if not yaml_config:
        _apply_env_overrides(config)
        return config

    # Server
    if 'server' in yaml_config:
        server_data = yaml_config['server']
        config.server = ServerConfig(
            host=server_data.get('host', config.server.host),
            port=int(server_data.get('port', config.server.port)),
            workers=int(server_data.get('workers', config.server.workers)),
        )

    # Database
    if 'database' in yaml_config:
        db_data = yaml_config['database']
        config.database = DatabaseConfig(
            host=db_data.get('host', config.database.host),
            port=int(db_data.get('port', config.database.port)),
            name=db_data.get('name', config.database.name),
            user=db_data.get('user', config.database.user),
            password=db_data.get('password', config.database.password),
            pool_size=int(db_data.get('pool_size', config.database.pool_size)),
            max_overflow=int(db_data.get('max_overflow', config.database.max_overflow)),
        )

    # RabbitMQ
    if 'rabbitmq' in yaml_config:
        rmq_data = yaml_config['rabbitmq']
        config.rabbitmq = RabbitMQConfig(
            host=rmq_data.get('host', config.rabbitmq.host),
            port=int(rmq_data.get('port', config.rabbitmq.port)),
            user=rmq_data.get('user', config.rabbitmq.user),
            password=rmq_data.get('password', config.rabbitmq.password),
            xfs_events_queue=rmq_data.get('xfs_events_queue', config.rabbitmq.xfs_events_queue),
            predictions_queue=rmq_data.get('predictions_queue', config.rabbitmq.predictions_queue),
        )

    # Redis
    if 'redis' in yaml_config:
        redis_data = yaml_config['redis']
        config.redis = RedisConfig(
            host=redis_data.get('host', config.redis.host),
            port=int(redis_data.get('port', config.redis.port)),
            db=int(redis_data.get('db', config.redis.db)),
            password=redis_data.get('password', config.redis.password),
        )

    # Prediction
    if 'prediction' in yaml_config:
        pred_data = yaml_config['prediction']
        config.prediction = PredictionConfig(
            forecast_horizon_hours=int(pred_data.get('forecast_horizon_hours', config.prediction.forecast_horizon_hours)),
            confidence_level=float(pred_data.get('confidence_level', config.prediction.confidence_level)),
            update_interval_seconds=int(pred_data.get('update_interval_seconds', config.prediction.update_interval_seconds)),
        )

    # Log analysis
    if 'log_analysis' in yaml_config:
        log_data = yaml_config['log_analysis']
        config.log_analysis = LogAnalysisConfig(
            batch_size=int(log_data.get('batch_size', config.log_analysis.batch_size)),
            processing_interval_seconds=int(log_data.get('processing_interval_seconds', config.log_analysis.processing_interval_seconds)),
            max_log_age_hours=int(log_data.get('max_log_age_hours', config.log_analysis.max_log_age_hours)),
        )

    # ML Models
    if 'ml_models' in yaml_config:
        ml_data = yaml_config['ml_models']
        config.ml_models = MlModelsConfig(
            battery_prediction=_parse_model_config(ml_data.get('battery_prediction', {})),
            cash_dispenser=_parse_model_config(ml_data.get('cash_dispenser', {})),
            jam_prediction=_parse_model_config(ml_data.get('jam_prediction', {})),
            health_score=_parse_model_config(ml_data.get('health_score', {})),
        )

    # Override with environment variables
    _apply_env_overrides(config)

    return config


def _parse_model_config(data: Dict) -> ModelConfig:
    """Parse model configuration from dict"""
    return ModelConfig(
        model_path=data.get('model_path', ''),
        retrain_interval_hours=int(data.get('retrain_interval_hours', 24)),
        min_data_points=int(data.get('min_data_points', 100)),
    )


def _apply_env_overrides(config: AppConfig):
    """Override configuration with environment variables"""
    if os.getenv('AI_SERVICE_HOST'):
        config.server.host = os.getenv('AI_SERVICE_HOST')
    if os.getenv('AI_SERVICE_PORT'):
        config.server.port = int(os.getenv('AI_SERVICE_PORT'))
    if os.getenv('DB_HOST'):
        config.database.host = os.getenv('DB_HOST')
    if os.getenv('DB_PORT'):
        config.database.port = int(os.getenv('DB_PORT'))
    if os.getenv('DB_NAME'):
        config.database.name = os.getenv('DB_NAME')
    if os.getenv('DB_USER'):
        config.database.user = os.getenv('DB_USER')
    if os.getenv('DB_PASSWORD'):
        config.database.password = os.getenv('DB_PASSWORD')
    if os.getenv('RABBITMQ_HOST'):
        config.rabbitmq.host = os.getenv('RABBITMQ_HOST')
    if os.getenv('RABBITMQ_PORT'):
        config.rabbitmq.port = int(os.getenv('RABBITMQ_PORT'))
    if os.getenv('RABBITMQ_USER'):
        config.rabbitmq.user = os.getenv('RABBITMQ_USER')
    if os.getenv('RABBITMQ_PASSWORD'):
        config.rabbitmq.password = os.getenv('RABBITMQ_PASSWORD')

    if os.getenv('REDIS_HOST'):
        config.redis.host = os.environ['REDIS_HOST']
    if os.getenv('REDIS_PASSWORD'):
        config.redis.password = os.environ['REDIS_PASSWORD']
