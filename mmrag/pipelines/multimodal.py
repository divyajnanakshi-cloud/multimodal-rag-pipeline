"""Multimodal RAG over PDFs that contain both text and images.

Four variants, one per experiment notebook:

``single``
    One PDF partitioned with ``unstructured`` (Tesseract + Poppler). Text chunks are summarised by
    GPT-3.5 Turbo, images described by GPT-4o; all summaries go into one FAISS index over OpenAI
    embeddings; GPT-4 answers from the top 3 hits. (``notebooks/01_single_pdf_gpt4o_faiss.ipynb``)
``clip-separate``
    Several PDFs via pdfplumber. GPT-3.5 summaries for text, CLIP feature vectors as image
    "summaries", separate FAISS indexes for text and images. (``02_...``)
``clip-combined``
    Same as above with one combined FAISS index. (``03_...``)
``open-source``
    No API calls: extractive Sentence-Transformers summaries, BLIP captions, CLIP embeddings for
    both text and images in a raw FAISS index. Returns the retrieved context only. (``04_...``)
"""

from __future__ import annotations

import base64
import io
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from langchain_core.documents import Document

from mmrag.config import Settings, get_openai_api_key
from mmrag.documents import make_image_documents, make_text_documents, split_by_type
from mmrag.extract import ExtractedImage, PageText, extract_pdf_images, extract_pdf_pages, partition_pdf_elements
from mmrag.retrieve import ContextBuilder, image_context, source_info, text_context

VARIANTS = ("single", "clip-separate", "clip-combined", "open-source")
MANIFEST = "manifest.json"


@dataclass
class MultimodalAnswer:
    answer: str | None
    context: str
    sources: list[str]
    images_b64: list[str] = field(default_factory=list)


# ----------------------------------------------------------------- helpers
def gpt2_token_counter() -> Callable[[str], int]:
    """Token counter based on the GPT-2 tokenizer (as in the notebooks); word count if unavailable."""
    try:
        from transformers import GPT2TokenizerFast

        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        return lambda s: len(tok.encode(s))
    except Exception:  # transformers missing or offline
        return lambda s: len(s.split())


def image_to_base64(path: str | os.PathLike[str]) -> str | None:
    """Re-encode an image file as base64 PNG; ``None`` if it cannot be read."""
    try:
        from PIL import Image

        buffer = io.BytesIO()
        Image.open(path).save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
    except Exception as exc:
        print(f"Could not load image {path}: {exc}")
        return None


def img_tag(b64: str) -> str:
    return f'<img src="data:image/png;base64,{b64}" />'


def _extract_many(pdfs: Sequence[str], image_dir: str) -> tuple[list[PageText], list[ExtractedImage]]:
    pages: list[PageText] = []
    images: list[ExtractedImage] = []
    for pdf in pdfs:
        pages.extend(extract_pdf_pages(pdf))
        images.extend(extract_pdf_images(pdf, image_dir))
    return pages, images


def _write_manifest(index_dir: str, variant: str, settings: Settings) -> None:
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    data = {"variant": variant, "settings": {k: v for k, v in asdict(settings).items() if k != "extra"}}
    (Path(index_dir) / MANIFEST).write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_manifest(index_dir: str) -> dict:
    path = Path(index_dir) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"No index manifest in {index_dir}. Run the 'mm index' command first.")
    return json.loads(path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------- indexing
def build_index(pdfs: Sequence[str], variant: str, settings: Settings) -> int:
    """Extract, summarise, embed and index ``pdfs`` with the chosen variant. Returns #documents."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {VARIANTS}")
    from mmrag import summarize as S

    s = settings
    if variant == "single":
        if len(pdfs) != 1:
            raise ValueError("The 'single' variant indexes exactly one PDF.")
        key = get_openai_api_key()
        texts, image_paths = partition_pdf_elements(pdfs[0], s.image_dir)
        pages = [PageText(text=t, source=pdfs[0]) for t in texts]
        text_summaries = [
            S.summarize_text_openai(t, key, s.text_summary_model, s.max_completion_tokens, chunk_size=None)
            for t in texts
        ]
        images = [ExtractedImage(path=p, source=pdfs[0]) for p in image_paths]
        image_summaries = [
            S.describe_image_openai(S.encode_image_base64(p), key, s.image_description_model, s.max_completion_tokens)
            for p in image_paths
        ]
        docs = make_text_documents(pages, text_summaries) + make_image_documents(images, image_summaries)
        from mmrag.embed import openai_embeddings
        from mmrag.index import build_faiss

        build_faiss(docs, openai_embeddings(key), Path(s.index_dir) / "combined")

    elif variant in ("clip-separate", "clip-combined"):
        key = get_openai_api_key()
        from mmrag.embed import ClipEncoder, openai_embeddings
        from mmrag.index import build_faiss

        pages, images = _extract_many(pdfs, s.image_dir)
        clip = ClipEncoder(s.clip_model)
        text_summaries = [
            S.summarize_text_openai(p.text, key, s.text_summary_model, s.max_completion_tokens,
                                    s.summary_chunk_size, s.summary_chunk_overlap)
            for p in pages
        ]
        image_summaries = [S.vector_to_text(S.clip_image_vector(im.path, clip)) for im in images]
        text_docs = make_text_documents(pages, text_summaries)
        image_docs = make_image_documents(images, image_summaries)
        docs = text_docs + image_docs
        emb = openai_embeddings(key)
        if variant == "clip-combined":
            build_faiss(docs, emb, Path(s.index_dir) / "combined")
        else:
            build_faiss(text_docs, emb, Path(s.index_dir) / "text")
            build_faiss(image_docs, emb, Path(s.index_dir) / "image")

    else:  # open-source
        import numpy as np

        from mmrag.embed import ClipEncoder
        from mmrag.index import RawFaissIndex

        pages, images = _extract_many(pdfs, s.image_dir)
        text_summaries = [S.summarize_text_extractive(p.text, chunk_size=s.summary_chunk_size,
                                                      overlap=s.summary_chunk_overlap) for p in pages]
        image_summaries = [S.caption_image_blip(im.path, s.blip_model) for im in images]
        text_docs = make_text_documents(pages, text_summaries)
        image_docs = make_image_documents(images, image_summaries)
        docs = text_docs + image_docs
        clip = ClipEncoder(s.clip_model)
        vectors = [clip.encode_text(d.page_content) for d in text_docs]
        vectors += [clip.encode_image(im.path) for im in images]
        RawFaissIndex(docs, np.stack(vectors)).save(Path(s.index_dir) / "clip")

    _write_manifest(s.index_dir, variant, s)
    print(f"Indexed {len(docs)} documents with variant '{variant}'.")
    return len(docs)


# ----------------------------------------------------------------- querying
def assemble_context(
    docs: Sequence[Document],
    builder: ContextBuilder,
    image_dir: str,
    image_mode: str,
    max_images: int = 1,
) -> list[str]:
    """Add retrieved documents to ``builder`` in rank order; returns base64 of included images.

    ``image_mode`` decides how an image enters the prompt: ``"description"`` uses the stored
    GPT-4o description / BLIP caption, ``"inline"`` embeds the image as a base64 ``<img>`` tag
    (as in the CLIP notebooks). At most ``max_images`` images are added. A text block that does
    not fit the budget stops further text from being added.
    """
    images: list[str] = []
    text_full = False
    for doc in docs:
        meta = doc.metadata
        if meta.get("type") == "text":
            if text_full:
                continue
            if not builder.add(text_context(meta), source_info(meta)):
                text_full = True
        elif meta.get("type") == "image" and len(images) < max_images:
            b64 = image_to_base64(Path(image_dir) / meta["original_content"])
            description = doc.page_content if image_mode == "description" else (img_tag(b64) if b64 else None)
            if description is None:
                continue
            if builder.add(image_context(description, meta), source_info(meta, include_page=True)) and b64:
                images.append(b64)
    return images


def answer_question(question: str, settings: Settings, with_llm: bool = True) -> MultimodalAnswer:
    """Answer ``question`` from the index in ``settings.index_dir`` (variant read from its manifest)."""
    s = settings
    variant = read_manifest(s.index_dir)["variant"]
    builder = ContextBuilder(s.context_window_tokens, s.max_completion_tokens, gpt2_token_counter())

    if variant == "open-source":
        from mmrag.embed import ClipEncoder
        from mmrag.index import RawFaissIndex

        index = RawFaissIndex.load(Path(s.index_dir) / "clip")
        # The query is embedded with CLIP's text tower so it lives in the same space as the index.
        hits = index.search(ClipEncoder(s.clip_model).encode_text(question), k=5)
        docs = [d for d, _ in hits]
        text_docs, image_docs = split_by_type(docs)
        images = assemble_context(text_docs + image_docs, builder, s.image_dir, image_mode="description")
        return MultimodalAnswer(answer=None, context=builder.combined(), sources=builder.sources, images_b64=images)

    key = get_openai_api_key()
    from mmrag.embed import openai_embeddings
    from mmrag.generate import generate_openai
    from mmrag.index import load_faiss

    emb = openai_embeddings(key)
    if variant == "single":
        docs = load_faiss(Path(s.index_dir) / "combined", emb).similarity_search(question, k=3)
        images = assemble_context(docs, builder, s.image_dir, image_mode="description", max_images=3)
    elif variant == "clip-combined":
        docs = load_faiss(Path(s.index_dir) / "combined", emb).similarity_search(question, k=5)
        images = assemble_context(docs, builder, s.image_dir, image_mode="inline")
    else:  # clip-separate
        text_docs = load_faiss(Path(s.index_dir) / "text", emb).similarity_search(question, k=4)
        image_docs = load_faiss(Path(s.index_dir) / "image", emb).similarity_search(question, k=1)
        images = assemble_context(text_docs + image_docs, builder, s.image_dir, image_mode="inline")

    context = builder.combined()
    answer = (
        generate_openai(context, question, key, s.answer_model, s.topic, s.max_completion_tokens)
        if with_llm
        else None
    )
    return MultimodalAnswer(answer=answer, context=context, sources=builder.sources, images_b64=images)
