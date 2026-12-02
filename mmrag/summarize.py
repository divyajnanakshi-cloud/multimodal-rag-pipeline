"""Text and image summarisation.

The summaries are what gets embedded and indexed; the original text or image is kept in the
document metadata and handed to the answer model at query time.

Text
    * :func:`summarize_text_openai` - GPT-3.5 Turbo summary of each sliding window.
    * :func:`summarize_text_extractive` - open-source: for each window, keep the sentence with the
      highest mean cosine similarity to the other sentences (Sentence-Transformers).

Images
    * :func:`describe_image_openai` - detailed GPT-4o description of a base64 image.
    * :func:`caption_image_blip` - one-line BLIP caption (open source).
    * :func:`clip_image_vector` - raw CLIP image-feature vector (used as the "summary" in the
      GPT-3.5 + CLIP experiments; see the README for why that did not retrieve images well).
"""

from __future__ import annotations

import base64
from functools import lru_cache
from typing import Any, Sequence

import numpy as np

from mmrag.chunking import sliding_windows

TEXT_SUMMARY_PROMPT = "Summarize the following {element_type}:\n\n{element}\n"
IMAGE_DESCRIPTION_PROMPT = "Describe the contents of this image."


# ---------------------------------------------------------------- text: OpenAI
def summarize_text_openai(
    text: str,
    api_key: str,
    model: str = "gpt-3.5-turbo",
    max_tokens: int = 1024,
    chunk_size: int | None = 500,
    overlap: int = 400,
) -> str:
    """Summarise ``text`` with an OpenAI chat model.

    With ``chunk_size`` set, the text is cut into overlapping windows, each window is summarised
    and the summaries are joined. With ``chunk_size=None`` the whole text is summarised at once
    (used for the already-chunked elements of the single-PDF pipeline).
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI

    chain = (
        PromptTemplate.from_template(TEXT_SUMMARY_PROMPT)
        | ChatOpenAI(model=model, api_key=api_key, max_tokens=max_tokens)
        | StrOutputParser()
    )
    windows = [text] if chunk_size is None else sliding_windows(text, chunk_size, overlap)
    summaries = [chain.invoke({"element_type": "text", "element": w}) for w in windows]
    return " ".join(summaries)


# ------------------------------------------------------------ text: extractive
def split_sentences(chunk: str) -> list[str]:
    """Naive sentence split on ``'. '`` (as in the original experiment); drops empty pieces."""
    return [s for s in chunk.split(". ") if s.strip()]


def most_representative_index(similarity: np.ndarray) -> int:
    """Index of the row with the highest mean similarity in a square similarity matrix."""
    sim = np.asarray(similarity, dtype=float)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1] or sim.shape[0] == 0:
        raise ValueError("similarity must be a non-empty square matrix")
    return int(np.argmax(sim.mean(axis=1)))


@lru_cache(maxsize=2)
def _sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def summarize_text_extractive(
    text: str,
    model_name: str = "all-MiniLM-L6-v2",
    chunk_size: int = 500,
    overlap: int = 400,
    encoder: Any | None = None,
) -> str:
    """Open-source extractive summary: one representative sentence per sliding window.

    ``encoder`` may be any object with ``encode(list[str]) -> array``; by default a cached
    Sentence-Transformers model is used.
    """
    model = encoder if encoder is not None else _sentence_transformer(model_name)
    picked: list[str] = []
    for window in sliding_windows(text, chunk_size, overlap):
        sentences = split_sentences(window)
        if not sentences:
            continue
        emb = np.asarray(model.encode(sentences), dtype=float)
        emb = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)
        picked.append(sentences[most_representative_index(emb @ emb.T)])
    return " ".join(picked)


# ---------------------------------------------------------------------- images
def encode_image_base64(image_path: str) -> str:
    """Read an image file and return its base64 string."""
    with open(image_path, "rb") as fh:
        return base64.b64encode(fh.read()).decode("utf-8")


def describe_image_openai(
    encoded_image: str, api_key: str, model: str = "gpt-4o", max_tokens: int = 1024
) -> str:
    """Ask a vision-capable OpenAI model for a description of a base64-encoded image."""
    from langchain_core.messages import HumanMessage, SystemMessage
    from langchain_openai import ChatOpenAI

    messages = [
        SystemMessage(content="You are a bot that is good at analyzing images"),
        HumanMessage(
            content=[
                {"type": "text", "text": IMAGE_DESCRIPTION_PROMPT},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"}},
            ]
        ),
    ]
    response = ChatOpenAI(model=model, api_key=api_key, max_tokens=max_tokens).invoke(messages)
    return str(response.content)


@lru_cache(maxsize=1)
def _blip(model_name: str) -> tuple[Any, Any]:
    from transformers import BlipForConditionalGeneration, BlipProcessor

    return BlipProcessor.from_pretrained(model_name), BlipForConditionalGeneration.from_pretrained(model_name)


def caption_image_blip(image_path: str, model_name: str = "Salesforce/blip-image-captioning-base") -> str:
    """Generate a short BLIP caption for an image."""
    from PIL import Image

    processor, model = _blip(model_name)
    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt")
    outputs = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(outputs[0], skip_special_tokens=True)


def clip_image_vector(image_path: str, clip: Any) -> list[float]:
    """CLIP image-feature vector for an image, as a plain list. ``clip`` is a :class:`ClipEncoder`."""
    return clip.encode_image(image_path).tolist()


def vector_to_text(vector: Sequence[float]) -> str:
    """String form of a feature vector, as stored in ``page_content`` by the CLIP experiments."""
    return str(list(vector))
