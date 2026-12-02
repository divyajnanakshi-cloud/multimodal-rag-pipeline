"""Wrap summaries as LangChain ``Document`` objects.

``page_content`` holds the summary (what is embedded); ``metadata`` keeps the original content
so the answer model sees the full text, plus the source file, page and a unique id.

The earlier notebooks guessed each chunk's source with ``file_paths[idx % len(file_paths)]``,
which mislabels sources whenever the PDFs have different page counts. Here every chunk and image
carries its own source and page from extraction.
"""

from __future__ import annotations

import os
import uuid
from typing import Sequence

from langchain_core.documents import Document

from mmrag.extract import ExtractedImage, PageText


def _new_id() -> str:
    return str(uuid.uuid4())


def make_text_documents(pages: Sequence[PageText], summaries: Sequence[str]) -> list[Document]:
    """One document per page: summary as content, original page text in metadata."""
    if len(pages) != len(summaries):
        raise ValueError(f"{len(pages)} pages but {len(summaries)} summaries")
    return [
        Document(
            page_content=summary,
            metadata={
                "id": _new_id(),
                "type": "text",
                "original_content": page.text,
                "source": page.source,
                "page_number": page.page_number,
            },
        )
        for page, summary in zip(pages, summaries)
    ]


def make_image_documents(images: Sequence[ExtractedImage], summaries: Sequence[str]) -> list[Document]:
    """One document per extracted image; metadata keeps the image file name to reload it later."""
    if len(images) != len(summaries):
        raise ValueError(f"{len(images)} images but {len(summaries)} summaries")
    return [
        Document(
            page_content=str(summary),
            metadata={
                "id": _new_id(),
                "type": "image",
                "original_content": os.path.basename(image.path),
                "source": image.source,
                "page_number": image.page_number,
            },
        )
        for image, summary in zip(images, summaries)
    ]


def split_by_type(documents: Sequence[Document]) -> tuple[list[Document], list[Document]]:
    """Return ``(text_documents, image_documents)``."""
    text = [d for d in documents if d.metadata.get("type") == "text"]
    images = [d for d in documents if d.metadata.get("type") == "image"]
    return text, images
