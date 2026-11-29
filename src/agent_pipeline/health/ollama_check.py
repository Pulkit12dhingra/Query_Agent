"""Ollama service and configured-model health checks."""

import logging

import requests

from ..config import MODEL_NAME, OLLAMA_BASE_URL

logger = logging.getLogger(__name__)


def check_ollama_health(check_model: bool = True, timeout: float = 5.0) -> bool:
    """Check Ollama availability and, optionally, the configured model.

    This checks service/model availability only. It deliberately does not generate
    a test completion, which would add latency and consume model resources on every
    application startup.
    """
    if timeout <= 0:
        raise ValueError("timeout must be positive")

    base_url = OLLAMA_BASE_URL.rstrip("/")
    try:
        response = requests.get(f"{base_url}/api/version", timeout=timeout)
        response.raise_for_status()
        version = response.json().get("version", "unknown")
        logger.info("Ollama service is available (version %s)", version)

        if not check_model:
            return True

        tags_response = requests.get(f"{base_url}/api/tags", timeout=timeout)
        tags_response.raise_for_status()
        available_models = {
            model.get("name", "") for model in tags_response.json().get("models", [])
        }
        if MODEL_NAME not in available_models:
            logger.error("Configured Ollama model %s is not available", MODEL_NAME)
            return False
        return True
    except (requests.exceptions.RequestException, ValueError, KeyError) as exc:
        logger.warning("Ollama health check failed: %s", exc)
        return False
