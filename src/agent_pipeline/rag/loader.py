"""Document loading utilities for RAG pipeline."""

from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document

from ..config import PROJECT_ROOT, SCHEMA_DOC_PATH


def load_documents(doc_path: str | Path | None = None) -> list[Document]:
    """Load schema documentation, resolving the default path independently of CWD.

    A missing custom path is treated as a configuration error rather than silently
    loading an unrelated fallback document.
    """
    requested_path = Path(doc_path) if doc_path is not None else Path(SCHEMA_DOC_PATH)
    if not requested_path.is_absolute():
        requested_path = (Path(PROJECT_ROOT) / requested_path).resolve()

    if not requested_path.is_file():
        if doc_path is not None:
            raise FileNotFoundError(f"RAG document not found: {requested_path}")

        fallback_path = Path(PROJECT_ROOT) / "data" / "data_documentation.txt"
        if not fallback_path.is_file():
            raise FileNotFoundError(
                "Schema documentation not found. Checked "
                f"'{requested_path}' and fallback '{fallback_path}'."
            )
        requested_path = fallback_path

    return TextLoader(str(requested_path), encoding="utf-8").load()
