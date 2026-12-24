"""Check the local client configuration without loading models or sending requests."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from openai import AsyncOpenAI


class ClientSettingsTest(unittest.IsolatedAsyncioTestCase):
    async def test_default_model_and_transport(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "offline-test"}, clear=True):
            from app.core.config import Settings
            settings = Settings(_env_file=None)
            self.assertIn(f'DEFAULT_MODEL="{settings.DEFAULT_MODEL}"',
                          Path(".env.example").read_text().splitlines())
            async with AsyncOpenAI(api_key=settings.OPENROUTER_API_KEY,
                                   base_url=settings.OPENROUTER_BASE_URL) as client:
                self.assertEqual(str(client.base_url).rstrip("/"), settings.OPENROUTER_BASE_URL)
