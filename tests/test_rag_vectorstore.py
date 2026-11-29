"""Tests for vectorstore lifecycle, retriever configuration, and schema retrieval."""

from unittest.mock import Mock, patch

from langchain_core.documents import Document
import pytest

from agent_pipeline.rag import vectorstore as rag


def setup_function():
    rag.reset_rag_cache()


def teardown_function():
    rag.reset_rag_cache()


def test_create_vectorstore_loads_splits_and_embeds_default_documents():
    documents = [Document(page_content="schema")]
    chunks = [Document(page_content="schema chunk")]
    embeddings = object()
    store = Mock()

    with (
        patch("agent_pipeline.rag.vectorstore.load_documents", return_value=documents),
        patch("agent_pipeline.rag.vectorstore.split_documents", return_value=chunks) as split,
        patch("agent_pipeline.rag.vectorstore.create_embeddings", return_value=embeddings),
        patch("agent_pipeline.rag.vectorstore.FAISS.from_documents", return_value=store) as create,
    ):
        assert rag.create_vectorstore() is store

    split.assert_called_once_with(documents)
    create.assert_called_once_with(chunks, embeddings)


def test_create_vectorstore_uses_supplied_documents_without_loading_or_splitting():
    documents = [Document(page_content="provided chunk")]
    embeddings = object()
    store = Mock()

    with (
        patch("agent_pipeline.rag.vectorstore.load_documents") as load,
        patch("agent_pipeline.rag.vectorstore.split_documents") as split,
        patch("agent_pipeline.rag.vectorstore.create_embeddings", return_value=embeddings),
        patch("agent_pipeline.rag.vectorstore.FAISS.from_documents", return_value=store) as create,
    ):
        assert rag.create_vectorstore(documents) is store

    load.assert_not_called()
    split.assert_not_called()
    create.assert_called_once_with(documents, embeddings)


@pytest.mark.parametrize("documents", [[], None])
def test_create_vectorstore_rejects_empty_default_documents(documents):
    with (
        patch("agent_pipeline.rag.vectorstore.load_documents", return_value=documents or []),
        pytest.raises(ValueError, match="no documents were loaded"),
    ):
        rag.create_vectorstore()


def test_create_vectorstore_rejects_empty_chunks():
    with (
        patch(
            "agent_pipeline.rag.vectorstore.load_documents",
            return_value=[Document(page_content="schema")],
        ),
        patch("agent_pipeline.rag.vectorstore.split_documents", return_value=[]),
        pytest.raises(ValueError, match="no chunks"),
    ):
        rag.create_vectorstore()


def test_get_vectorstore_caches_instance():
    store = Mock()
    with patch("agent_pipeline.rag.vectorstore.create_vectorstore", return_value=store) as create:
        assert rag.get_vectorstore() is store
        assert rag.get_vectorstore() is store

    create.assert_called_once()


def test_create_retriever_uses_default_k():
    store = Mock()

    retriever = rag.create_retriever(store)

    assert retriever == store.as_retriever.return_value
    store.as_retriever.assert_called_once_with(search_kwargs={"k": rag.RAG_SEARCH_K})


@pytest.mark.parametrize("k", [0, -1, True, 1.5, "2"])
def test_create_retriever_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        rag.create_retriever(Mock(), k=k)


def test_retrieve_schema_context_joins_document_content():
    retriever = Mock()
    retriever.invoke.return_value = [
        Document(page_content="users table"),
        Document(page_content="departments table"),
    ]
    with patch("agent_pipeline.rag.vectorstore.get_retriever", return_value=retriever):
        result = rag.retrieve_schema_context("list users")

    assert result == "users table\n---\ndepartments table"
    retriever.invoke.assert_called_once_with("list users")


def test_retrieve_schema_context_respects_k():
    retriever = Mock()
    retriever.invoke.return_value = [
        Document(page_content="first"),
        Document(page_content="second"),
    ]
    with patch("agent_pipeline.rag.vectorstore.get_retriever", return_value=retriever):
        assert rag.retrieve_schema_context("query", k=1) == "first"


@pytest.mark.parametrize("query", ["", "   ", None, 123])
def test_retrieve_schema_context_rejects_empty_or_invalid_query(query):
    with pytest.raises(ValueError, match="non-empty string"):
        rag.retrieve_schema_context(query)


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retrieve_schema_context_rejects_invalid_k(k):
    with pytest.raises(ValueError, match="positive integer"):
        rag.retrieve_schema_context("query", k=k)


def test_reset_rag_cache_clears_both_instances():
    rag._vectorstore_instance = Mock()
    rag._retriever_instance = Mock()

    rag.reset_rag_cache()

    assert rag._vectorstore_instance is None
    assert rag._retriever_instance is None
