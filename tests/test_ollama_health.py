"""Tests for Ollama service and model availability checks."""

from unittest.mock import Mock, patch

import pytest
import requests

from agent_pipeline.health.ollama_check import check_ollama_health


def _response(payload, status=200):
    response = Mock()
    response.status_code = status
    response.json.return_value = payload
    response.raise_for_status.return_value = None
    return response


def test_health_check_confirms_service_and_configured_model():
    with patch(
        "agent_pipeline.health.ollama_check.requests.get",
        side_effect=[
            _response({"version": "0.5.0"}),
            _response({"models": [{"name": "qwen2.5-coder:7b"}]}),
        ],
    ) as get:
        assert check_ollama_health() is True

    assert get.call_count == 2
    assert get.call_args_list[0].args[0].endswith("/api/version")
    assert get.call_args_list[1].args[0].endswith("/api/tags")


def test_health_check_can_check_service_without_model_lookup():
    with patch(
        "agent_pipeline.health.ollama_check.requests.get",
        return_value=_response({"version": "0.5.0"}),
    ) as get:
        assert check_ollama_health(check_model=False) is True

    get.assert_called_once()


def test_health_check_returns_false_when_model_is_missing():
    with patch(
        "agent_pipeline.health.ollama_check.requests.get",
        side_effect=[_response({"version": "0.5.0"}), _response({"models": []})],
    ):
        assert check_ollama_health() is False


@pytest.mark.parametrize(
    "error",
    [requests.ConnectionError("offline"), requests.Timeout("timed out")],
)
def test_health_check_returns_false_when_service_is_unavailable(error):
    with patch("agent_pipeline.health.ollama_check.requests.get", side_effect=error):
        assert check_ollama_health() is False


def test_health_check_returns_false_for_http_error():
    response = _response({})
    response.raise_for_status.side_effect = requests.HTTPError("503")
    with patch("agent_pipeline.health.ollama_check.requests.get", return_value=response):
        assert check_ollama_health() is False


def test_health_check_validates_timeout():
    with pytest.raises(ValueError, match="timeout must be positive"):
        check_ollama_health(timeout=0)
