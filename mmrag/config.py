"""Settings: defaults, optional YAML overrides and environment variables.

Nothing here is secret. The OpenAI key is read from the ``OPENAI_API_KEY`` environment variable
(optionally loaded from a local ``.env`` file) and is never stored in code or config files.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class Settings:
    """All tunable values used by the pipelines. Field names match ``configs/default.yaml``."""

    # Local text pipeline (Sentence-Transformers + local vector store)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 300
    chunk_overlap: int = 100
    top_k: int = 3
    relevance_threshold: float = 0.7
    store_dir: str = "artifacts/text_store"

    # Multimodal pipelines
    summary_chunk_size: int = 500
    summary_chunk_overlap: int = 400
    text_summary_model: str = "gpt-3.5-turbo"
    image_description_model: str = "gpt-4o"
    answer_model: str = "gpt-4"
    max_completion_tokens: int = 1024
    context_window_tokens: int = 8192
    clip_model: str = "openai/clip-vit-base-patch32"
    blip_model: str = "Salesforce/blip-image-captioning-base"
    image_dir: str = "artifacts/images"
    index_dir: str = "artifacts/faiss"
    topic: str = "the provided documents"

    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str] | None) -> "Settings":
        """Build settings from defaults, overridden by keys found in a YAML file (if given)."""
        settings = cls()
        if path is None:
            return settings
        import yaml  # local import: only needed when a config file is used

        with open(path, encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key in known and key != "extra":
                setattr(settings, key, value)
            else:
                settings.extra[key] = value
        return settings


def load_dotenv_if_present(path: str | os.PathLike[str] = ".env") -> None:
    """Load ``KEY=VALUE`` lines from a ``.env`` file into ``os.environ`` without overriding.

    A tiny built-in parser, so ``python-dotenv`` is not required.
    """
    env_path = Path(path)
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_openai_api_key() -> str:
    """Return the OpenAI API key from the environment, or raise a clear error."""
    load_dotenv_if_present()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Export it in your shell or copy .env.example to .env "
            "and fill it in. The OpenAI-based pipelines cannot run without it."
        )
    return key
