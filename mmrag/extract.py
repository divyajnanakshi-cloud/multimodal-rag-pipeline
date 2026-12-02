"""Ingestion: read Markdown and PDF files, and pull text and images out of PDFs.

Three extraction back-ends are provided, matching the experiments in ``notebooks/``:

* :func:`load_markdown_documents` / :func:`load_pdf_documents` - plain text for the local pipeline
  (LangChain ``DirectoryLoader`` and PyPDF2).
* :func:`extract_pdf_pages` / :func:`extract_pdf_images` - pdfplumber, page by page, used by the
  multi-PDF multimodal pipelines. Faster than OCR partitioning.
* :func:`partition_pdf_elements` - ``unstructured`` partitioning (Tesseract OCR + Poppler) used by
  the single-PDF pipeline; returns titled text chunks and writes embedded images to disk.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


@dataclass(frozen=True)
class PageText:
    """Text of one PDF page together with where it came from."""

    text: str
    source: str
    page_number: int | None = None


@dataclass(frozen=True)
class ExtractedImage:
    """An image cropped out of a PDF page and saved to disk."""

    path: str
    source: str
    page_number: int | None = None


def list_files(data_dir: str | os.PathLike[str], suffixes: Iterable[str]) -> list[Path]:
    """Return files in ``data_dir`` (non-recursive) whose suffix is in ``suffixes``, sorted by name."""
    wanted = {s.lower() for s in suffixes}
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Data directory not found: {directory}")
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in wanted)


def load_markdown_documents(data_dir: str | os.PathLike[str], glob: str = "*.md") -> list[Document]:
    """Load every Markdown file in ``data_dir`` as one LangChain ``Document``."""
    from langchain_community.document_loaders import DirectoryLoader

    documents = DirectoryLoader(str(data_dir), glob=glob).load()
    print(f"Loaded {len(documents)} Markdown documents.")
    return documents


def load_pdf_documents(data_dir: str | os.PathLike[str]) -> list[Document]:
    """Load every PDF in ``data_dir`` with PyPDF2, one ``Document`` per file (text only)."""
    import PyPDF2

    documents: list[Document] = []
    for pdf_path in list_files(data_dir, [".pdf"]):
        with open(pdf_path, "rb") as fh:
            reader = PyPDF2.PdfReader(fh)
            text = "".join((page.extract_text() or "") for page in reader.pages)
        documents.append(Document(page_content=text, metadata={"source": pdf_path.name}))
    print(f"Loaded {len(documents)} PDF documents.")
    return documents


def load_documents(data_dir: str | os.PathLike[str], file_type: str = "md") -> list[Document]:
    """Load Markdown (``file_type='md'``) or PDF (``file_type='pdf'``) documents from a folder."""
    if file_type == "md":
        return load_markdown_documents(data_dir)
    if file_type == "pdf":
        return load_pdf_documents(data_dir)
    raise ValueError(f"Unsupported file_type {file_type!r}; expected 'md' or 'pdf'.")


def extract_pdf_pages(file_path: str | os.PathLike[str]) -> list[PageText]:
    """Extract text page by page with pdfplumber. Pages without a text layer are skipped."""
    import pdfplumber

    source = str(file_path)
    pages: list[PageText] = []
    with pdfplumber.open(source) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(PageText(text=text, source=source, page_number=page.page_number))
            else:
                print(f"Warning: no text extracted from page {page.page_number} of {source}.")
    print(f"Extracted text from {len(pages)} pages of {source}.")
    return pages


def clamp_bbox(
    x0: float, top: float, x1: float, bottom: float, width: float, height: float
) -> tuple[float, float, float, float]:
    """Clip an image bounding box to the page so pdfplumber can crop it."""
    return (max(x0, 0.0), max(top, 0.0), min(x1, width), min(bottom, height))


def image_filename(pdf_stem: str, page_number: int, image_index: int) -> str:
    """File name for an extracted image. The PDF stem keeps names unique across several PDFs."""
    return f"{pdf_stem}_page_{page_number}_image_{image_index}.png"


def extract_pdf_images(
    file_path: str | os.PathLike[str], output_dir: str | os.PathLike[str]
) -> list[ExtractedImage]:
    """Crop every embedded image out of a PDF with pdfplumber and save it as PNG."""
    import pdfplumber

    source = str(file_path)
    stem = Path(source).stem
    os.makedirs(output_dir, exist_ok=True)
    extracted: list[ExtractedImage] = []
    with pdfplumber.open(source) as pdf:
        for page_index, page in enumerate(pdf.pages, start=1):
            for img_index, img in enumerate(page.images, start=1):
                bbox = clamp_bbox(img["x0"], img["top"], img["x1"], img["bottom"], page.width, page.height)
                try:
                    image = page.within_bbox(bbox).to_image()
                    path = os.path.join(output_dir, image_filename(stem, page_index, img_index))
                    image.save(path)
                    extracted.append(ExtractedImage(path=path, source=source, page_number=page_index))
                except Exception as exc:  # pdfplumber raises ValueError for degenerate boxes
                    print(f"Could not extract image {img_index} on page {page_index} of {source}: {exc}")
    print(f"Extracted {len(extracted)} images from {source}.")
    return extracted


def partition_pdf_elements(
    file_path: str | os.PathLike[str], image_output_dir: str | os.PathLike[str]
) -> tuple[list[str], list[str]]:
    """Partition a PDF with ``unstructured`` (needs Tesseract and Poppler installed).

    Returns ``(text_chunks, image_paths)``: the text of each ``CompositeElement`` produced by
    title-based chunking, and the paths of the images written to ``image_output_dir``.
    """
    from unstructured.partition.pdf import partition_pdf

    elements = partition_pdf(
        filename=str(file_path),
        extract_images_in_pdf=True,
        infer_table_structure=False,
        chunking_strategy="by_title",
        max_characters=4000,
        new_after_n_chars=3800,
        combine_text_under_n_chars=2000,
        extract_image_block_output_dir=str(image_output_dir),
    )
    texts = [e.text for e in elements if "CompositeElement" in repr(e)]
    images = list_images(image_output_dir)
    return texts, images


def list_images(directory: str | os.PathLike[str]) -> list[str]:
    """Paths of PNG/JPEG files in ``directory``, sorted by name (empty if it does not exist)."""
    folder = Path(directory)
    if not folder.is_dir():
        return []
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
