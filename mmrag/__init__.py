"""mmrag: retrieval-augmented question answering over PDFs and Markdown, with text and images.

The package is split by pipeline stage:

* :mod:`mmrag.extract`   - load Markdown/PDF text, pull images out of PDFs, OCR partitioning
* :mod:`mmrag.chunking`  - split documents into overlapping chunks
* :mod:`mmrag.summarize` - text summaries (GPT-3.5 or extractive) and image summaries
  (GPT-4o descriptions, BLIP captions or CLIP feature vectors)
* :mod:`mmrag.documents` - wrap chunks and images as LangChain ``Document`` objects with metadata
* :mod:`mmrag.embed`     - Sentence-Transformers mean-pooled encoder, CLIP text/image encoder
* :mod:`mmrag.index`     - a small persistent local vector store and FAISS index helpers
* :mod:`mmrag.retrieve`  - similarity scoring, score filtering and token-budgeted context building
* :mod:`mmrag.generate`  - answer generation with GPT-2, BART or OpenAI chat models

Heavy dependencies (torch, transformers, OpenAI, FAISS, pdfplumber, unstructured) are imported
lazily inside the functions that need them, so the pure-logic modules import quickly.
"""

__version__ = "0.2.0"
