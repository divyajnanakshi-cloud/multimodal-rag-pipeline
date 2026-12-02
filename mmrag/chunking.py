"""Chunking helpers."""

from __future__ import annotations

from langchain_core.documents import Document


def split_documents(
    documents: list[Document], chunk_size: int = 300, chunk_overlap: int = 100
) -> list[Document]:
    """Split documents into overlapping character chunks, keeping metadata and a ``start_index``."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    return chunks


def sliding_windows(text: str, chunk_size: int = 500, overlap: int = 400) -> list[str]:
    """Cut ``text`` into windows of ``chunk_size`` characters advancing by ``chunk_size - overlap``.

    This is the windowing used before summarising long pages. ``overlap`` must be smaller than
    ``chunk_size``; empty text gives no windows.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    step = chunk_size - overlap
    return [text[i : i + chunk_size] for i in range(0, len(text), step)]
