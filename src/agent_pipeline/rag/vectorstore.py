"""Vector store and retriever utilities for RAG pipeline."""

import logging

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from ..config import RAG_SEARCH_K
from .embeddings import create_embeddings
from .loader import load_documents
from .splitter import split_documents

logger = logging.getLogger(__name__)

# Process-local instances avoid rebuilding embeddings for every query.
_vectorstore_instance: FAISS | None = None
_retriever_instance: VectorStoreRetriever | None = None


def get_vectorstore() -> FAISS:
    """Get the process-local vectorstore, creating it on first use."""
    global _vectorstore_instance
    if _vectorstore_instance is None:
        _vectorstore_instance = create_vectorstore()
    return _vectorstore_instance


def get_retriever() -> VectorStoreRetriever:
    """Get the process-local retriever, creating it on first use."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = create_retriever()
    return _retriever_instance


def create_vectorstore(docs: list[Document] | None = None) -> FAISS:
    """Create a FAISS vectorstore from supplied or configured schema documents."""
    source_docs = load_documents() if docs is None else docs
    if not source_docs:
        raise ValueError("Cannot create the schema vectorstore: no documents were loaded.")

    chunks = split_documents(source_docs) if docs is None else source_docs
    if not chunks:
        raise ValueError(
            "Cannot create the schema vectorstore: document splitting returned no chunks."
        )

    vectorstore = FAISS.from_documents(chunks, create_embeddings())
    logger.info("Created schema vectorstore with %d document chunks", len(chunks))
    return vectorstore


def create_retriever(
    vectorstore: FAISS | None = None, k: int | None = None
) -> VectorStoreRetriever:
    """Create a retriever with a validated number of nearest-neighbour results."""
    if k is None:
        k = RAG_SEARCH_K
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("Retriever k must be a positive integer.")

    if vectorstore is None:
        vectorstore = get_vectorstore()

    return vectorstore.as_retriever(search_kwargs={"k": k})


def retrieve_schema_context(query_text: str, k: int | None = None) -> str:
    """Retrieve and join the most relevant schema chunks for a query."""
    if not isinstance(query_text, str) or not query_text.strip():
        raise ValueError("Schema retrieval query must be a non-empty string.")
    if k is None:
        k = RAG_SEARCH_K
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("Schema retrieval k must be a positive integer.")

    documents = get_retriever().invoke(query_text)
    return "\n---\n".join(doc.page_content for doc in documents[:k])


def reset_rag_cache() -> None:
    """Clear process-local RAG instances, e.g. after changing schema documents."""
    global _vectorstore_instance, _retriever_instance
    _vectorstore_instance = None
    _retriever_instance = None
