"""Embedding models."""

from __future__ import annotations

from typing import Any

import numpy as np


class MeanPoolEncoder:
    """Hugging Face encoder that mean-pools the last hidden state into one sentence vector.

    Defaults to ``sentence-transformers/all-MiniLM-L6-v2`` (384-d). Exposes the LangChain
    embeddings interface (``embed_query`` / ``embed_documents``).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()

    def encode(self, text: str) -> list[float]:
        """Embed one string."""
        import torch

        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze(0).numpy().tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encode(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.encode(t) for t in texts]


class ClipEncoder:
    """CLIP text and image encoder (``openai/clip-vit-base-patch32`` gives 512-d vectors).

    Text and images land in the same embedding space, so a text query can be compared directly
    with image vectors.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()

    def encode_text(self, text: str) -> np.ndarray:
        import torch

        inputs = self.processor(text=[text], return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            features = self.model.get_text_features(**inputs)
        return features.squeeze(0).numpy().astype("float32")

    def encode_image(self, image_path: str) -> np.ndarray:
        import torch
        from PIL import Image

        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            features = self.model.get_image_features(**inputs)
        return features.squeeze(0).numpy().astype("float32")


def openai_embeddings(api_key: str) -> Any:
    """LangChain ``OpenAIEmbeddings`` (1536-d with the default model)."""
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(api_key=api_key)
