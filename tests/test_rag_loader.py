"""Tests for schema-document path resolution and loading."""

from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
import pytest

from agent_pipeline.rag.loader import load_documents


def test_load_documents_uses_configured_default_path(tmp_path):
    schema_path = tmp_path / "schema.txt"
    schema_path.write_text("schema documentation", encoding="utf-8")
    expected = [Document(page_content="schema documentation")]

    with (
        patch("agent_pipeline.rag.loader.SCHEMA_DOC_PATH", str(schema_path)),
        patch("agent_pipeline.rag.loader.TextLoader") as loader,
    ):
        loader.return_value.load.return_value = expected
        assert load_documents() == expected

    loader.assert_called_once_with(str(schema_path), encoding="utf-8")


def test_load_documents_accepts_custom_path(tmp_path):
    custom_path = tmp_path / "custom.txt"
    custom_path.write_text("custom schema", encoding="utf-8")
    expected = [Document(page_content="custom schema")]

    with patch("agent_pipeline.rag.loader.TextLoader") as loader:
        loader.return_value.load.return_value = expected
        assert load_documents(custom_path) == expected

    loader.assert_called_once_with(str(custom_path), encoding="utf-8")


def test_load_documents_resolves_relative_custom_path_from_project_root(tmp_path):
    relative_path = Path("data") / "schema.txt"
    absolute_path = tmp_path / relative_path
    absolute_path.parent.mkdir()
    absolute_path.write_text("schema", encoding="utf-8")

    with (
        patch("agent_pipeline.rag.loader.PROJECT_ROOT", str(tmp_path)),
        patch("agent_pipeline.rag.loader.TextLoader") as loader,
    ):
        loader.return_value.load.return_value = [Document(page_content="schema")]
        load_documents(relative_path)

    loader.assert_called_once_with(str(absolute_path.resolve()), encoding="utf-8")


def test_load_documents_uses_absolute_fallback_for_missing_default(tmp_path):
    fallback_path = tmp_path / "data" / "data_documentation.txt"
    fallback_path.parent.mkdir()
    fallback_path.write_text("fallback", encoding="utf-8")

    with (
        patch("agent_pipeline.rag.loader.PROJECT_ROOT", str(tmp_path)),
        patch("agent_pipeline.rag.loader.SCHEMA_DOC_PATH", str(tmp_path / "missing.txt")),
        patch("agent_pipeline.rag.loader.TextLoader") as loader,
    ):
        loader.return_value.load.return_value = [Document(page_content="fallback")]
        result = load_documents()

    assert result[0].page_content == "fallback"
    loader.assert_called_once_with(str(fallback_path), encoding="utf-8")


def test_load_documents_raises_for_missing_custom_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="RAG document not found"):
        load_documents(tmp_path / "missing.txt")


def test_load_documents_raises_when_default_and_fallback_are_missing(tmp_path):
    with (
        patch("agent_pipeline.rag.loader.PROJECT_ROOT", str(tmp_path)),
        patch("agent_pipeline.rag.loader.SCHEMA_DOC_PATH", str(tmp_path / "missing.txt")),
        pytest.raises(FileNotFoundError, match="Schema documentation not found"),
    ):
        load_documents()


def test_load_documents_propagates_loader_errors(tmp_path):
    path = tmp_path / "schema.txt"
    path.write_text("schema", encoding="utf-8")

    with patch("agent_pipeline.rag.loader.TextLoader") as loader:
        loader.return_value.load.side_effect = RuntimeError("cannot decode document")
        with pytest.raises(RuntimeError, match="cannot decode document"):
            load_documents(path)
