import os
import unittest
from unittest.mock import patch

from ai_service.utils.config import AppConfig, load_config


class ConfigTests(unittest.TestCase):
    def test_no_embedded_credentials(self):
        config = AppConfig()
        self.assertEqual(config.database.user, '')
        self.assertEqual(config.database.password, '')
        self.assertEqual(config.rabbitmq.user, '')
        self.assertEqual(config.rabbitmq.password, '')
        self.assertEqual(config.redis.password, '')

    def test_credentials_from_environment_are_url_encoded(self):
        with patch.dict(os.environ, {'DB_USER': 'example@user', 'DB_PASSWORD': 'a:/#%',
                                     'RABBITMQ_USER': 'example@user', 'RABBITMQ_PASSWORD': 'a:/#%',
                                     'REDIS_PASSWORD': 'local-example'}, clear=True):
            config = load_config('missing-test-config.yaml')
        self.assertIn('example%40user:a%3A%2F%23%25@', config.database.async_url)
        self.assertIn('example%40user:a%3A%2F%23%25@', config.rabbitmq.url)
        self.assertEqual(config.redis.password, 'local-example')
