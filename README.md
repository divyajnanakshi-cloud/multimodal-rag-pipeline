# Multimodal PDF RAG

**Question answering over PDFs and Markdown that uses both the text and the images, with four retrieval designs compared side by side.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest%20%28CPU%2C%20no%20models%29-informational)
![LangChain](https://img.shields.io/badge/LangChain-FAISS-purple)
![CLIP](https://img.shields.io/badge/vision-CLIP%20%7C%20BLIP%20%7C%20GPT--4o-orange)

Most retrieval-augmented generation (RAG) demos ignore everything in a PDF that is not text. This project
builds a staged RAG pipeline (**ingest → summarise → embed → index → retrieve → generate**) for documents
that mix prose with figures and diagrams. It starts with a fully local text-only baseline
(Sentence-Transformers embeddings, a small vector store, GPT-2/BART answers). It then compares four multimodal
designs: OCR partitioning with GPT-4o image descriptions, two GPT-3.5 + CLIP variants (separate and combined
FAISS indexes) and an all-open-source BLIP + CLIP stack. Each design is a CLI command, and the original
experiments are kept as notebooks.

---

## Features

- **Local text RAG with no API key.** Markdown or text PDFs are split into 300-character chunks with 100 characters of
  overlap and embedded with `all-MiniLM-L6-v2`. Retrieval uses cosine search with relative-score filtering, and
  **GPT-2** or **BART-large-CNN** writes the answer.
- **Multimodal ingestion.** Text and images are pulled out page by page with **pdfplumber**. The single-PDF variant
  uses **unstructured** partitioning (Tesseract OCR + Poppler) instead.
- **Summarise-then-embed.** The summary is indexed, and the original page text or image is kept in the
  metadata and given to the answer model. Summaries come from:
  - text: **GPT-3.5 Turbo**, or an open-source extractive summary that keeps the most central sentence of each
    window (Sentence-Transformers);
  - images: detailed **GPT-4o** descriptions, **BLIP** captions or raw **CLIP** feature vectors.
- **Several index designs.** One FAISS index or separate text and image indexes over OpenAI embeddings, or a raw
  `faiss.IndexFlatL2` over CLIP vectors.
- **Grounded answers with sources.** Retrieved blocks are packed into a token budget (8,192-token window minus
  1,024 for the answer, counted with the GPT-2 tokenizer). **GPT-4** answers only from that context and says
  it does not know otherwise. Every source is listed with its file, page and document id.
- **Clean and testable.** The package, CLI and YAML config are separate from the code that needs models. The key is read
  from `OPENAI_API_KEY`. 31 pytest tests run on CPU in a few seconds without models, data or network.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest
        MD[Markdown / text PDFs] --> L[DirectoryLoader / PyPDF2]
        PDF[PDFs with images] --> P[pdfplumber<br/>pages + cropped images]
        PDF --> U[unstructured<br/>Tesseract + Poppler]
    end
    subgraph Summarise
        P --> TS[Text summary<br/>GPT-3.5 or extractive]
        U --> TS
        P --> IS[Image summary<br/>GPT-4o · BLIP · CLIP vector]
        U --> IS
    end
    subgraph Index[Embed + index]
        L --> C[Chunk 300/100] --> E1[MiniLM mean-pool] --> V1[(Local vector store)]
        TS --> D[Documents<br/>summary + original + source/page]
        IS --> D
        D --> E2[OpenAI embeddings] --> V2[(FAISS: combined<br/>or text + image)]
        D --> E3[CLIP text/image] --> V3[(Raw FAISS L2)]
    end
    Q[Question] --> R[Retrieve top-k<br/>+ token-budgeted context]
    V1 --> R
    V2 --> R
    V3 --> R
    R --> G[Generate<br/>GPT-2 / BART / GPT-4]
    G --> A[Answer + sources + images]
```

| Pipeline / `--variant` | Extraction | Text summary | Image summary | Index | Answer model | Notebook |
|---|---|---|---|---|---|---|
| `text` pipeline | DirectoryLoader / PyPDF2 | none (raw chunks) | n/a | local store (MiniLM) | GPT-2 or BART | n/a |
| `single` | unstructured (OCR) | GPT-3.5 Turbo | GPT-4o description | 1 FAISS (OpenAI emb.) | GPT-4 | `01_single_pdf_gpt4o_faiss` |
| `clip-separate` | pdfplumber | GPT-3.5 Turbo | CLIP vector | 2 FAISS (text, image) | GPT-4 | `02_gpt35_clip_separate_faiss` |
| `clip-combined` | pdfplumber | GPT-3.5 Turbo | CLIP vector | 1 FAISS | GPT-4 | `03_gpt35_clip_combined_faiss` |
| `open-source` | pdfplumber | extractive (MiniLM) | BLIP caption | raw FAISS over CLIP | retrieval only | `04_open_source_blip_clip` |

## Tech stack

Python 3.10+, LangChain (core, community, OpenAI, text splitters), FAISS, Hugging Face Transformers
(MiniLM, CLIP ViT-B/32, BLIP, GPT-2, BART-large-CNN), Sentence-Transformers, OpenAI GPT-3.5 Turbo / GPT-4 /
GPT-4o, pdfplumber, PyPDF2, unstructured with Tesseract + Poppler, NumPy, pytest.

## Project structure

```
.
├── mmrag/
│   ├── cli.py              # `python -m mmrag ...` / `mmrag ...`
│   ├── config.py           # Settings dataclass, YAML overrides, OPENAI_API_KEY from env / .env
│   ├── extract.py          # Markdown/PDF loading, pdfplumber pages + images, unstructured OCR
│   ├── chunking.py         # recursive splitter, sliding windows
│   ├── summarize.py        # GPT-3.5 / extractive text, GPT-4o / BLIP / CLIP image summaries
│   ├── documents.py        # LangChain Documents with summary + original + source/page
│   ├── embed.py            # MiniLM mean-pool encoder, CLIP text/image encoder, OpenAI embeddings
│   ├── index.py            # LocalVectorStore, LangChain FAISS helpers, RawFaissIndex
│   ├── retrieve.py         # cosine scores, relative filtering, token-budgeted ContextBuilder
│   ├── generate.py         # QA prompt, GPT-2, BART, OpenAI chat
│   └── pipelines/
│       ├── local_text.py   # text-only pipeline
│       └── multimodal.py   # the four multimodal variants
├── configs/default.yaml    # every tunable value
├── notebooks/              # the original experiments, cleaned (no keys, no local paths)
├── tests/                  # pure-logic tests (no models, data or network)
├── requirements.txt              # core + local text pipeline
├── requirements-multimodal.txt   # + OpenAI, FAISS, pdfplumber, unstructured, sentence-transformers
├── .env.example
└── pyproject.toml
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # local text pipeline + tests
pip install -r requirements-multimodal.txt             # multimodal pipelines and notebooks
pip install -e .                                       # optional: installs the `mmrag` command

cp .env.example .env    # then set OPENAI_API_KEY=... (needed only for the OpenAI-based variants)
```

The `single` variant also needs **Tesseract** and **Poppler** installed on the system
(`apt install tesseract-ocr poppler-utils` on Ubuntu; on Windows, use the official installers and add both to `PATH`).

Put your own documents in `data/`. The folder is git-ignored, and no documents are included in this repo.

## Usage

**Local text RAG (no API key):**

```bash
python -m mmrag text index --data-dir data/docs --type md        # or --type pdf
python -m mmrag text query "What is the main argument of chapter 2?" --generator gpt2
python -m mmrag text query "What are the stages of the fashion cycle?" --generator bart
python -m mmrag text compare apple orange                        # embedding distance sanity check
```

**Multimodal PDF RAG:**

```bash
# one PDF, OCR partitioning + GPT-4o image descriptions
python -m mmrag mm index data/pdfs/coaching_manual.pdf --variant single
python -m mmrag mm query "Explain the sequence of a stroke" --topic badminton

# several PDFs, fully open source (no key), retrieval only
python -m mmrag mm index "data/pdfs/*.pdf" --variant open-source
python -m mmrag mm query "Explain the process of the fashion cycle"

# print only the retrieved context, without calling the answer model
python -m mmrag mm query "..." --no-llm
```

To change any setting (chunk sizes, models, thresholds, output folders), copy `configs/default.yaml` and pass
it with `python -m mmrag --config my.yaml ...`. Indexes go to `artifacts/` by default.

**Tests:**

```bash
pytest -q
```

## Results and findings

There is no labelled evaluation set, so this repo reports **no accuracy metrics**. Everything below is copied from
the saved notebook outputs. The source PDFs (two units of a fashion-design short course and a badminton
coaching manual) are not redistributed here.

| Run (notebook) | Documents indexed | Index | What happened |
|---|---|---|---|
| 01 single PDF | text chunks + GPT-4o image descriptions | FAISS, OpenAI emb. | "Explain the sequence of a stroke" returned the "stroke cycle" section of the manual along with a figure. GPT-4 answered with the stroke cycle: Ready, Recover, Prepare, Hit. |
| 02 separate indexes | 64 text pages, 41 images (2 PDFs) | 2× `IndexFlatL2`, 1536-d | Text retrieval was good and an image came back, but it was usually not the relevant one. |
| 03 combined index | 105 (64 text + 41 images) | `IndexFlatL2`, 1536-d | Good text answer to "explain the process of fashion cycle", but the image list came back **empty**. |
| 04 open source | 105 (extractive + BLIP captions) | raw `IndexFlatL2`, 512-d (CLIP) | Index built. The notebook's BERT query embedding is not in CLIP space, so retrieval there is not meaningful. |

**Main lessons:**

1. **Image summaries have to be text if you embed them with a text model.** Writing a CLIP vector out as a string
   and embedding it with OpenAI embeddings gives a vector unrelated to any text query. That is why images never
   ranked in the combined index (03) and ranked poorly in the separate one (02). GPT-4o descriptions (01) work
   because they are real text.
2. **Query and documents must be embedded in the same space.** In notebook 04 the query used BERT-large (1024-d) and
   the index used CLIP (512-d). The packaged `open-source` variant embeds the query with **CLIP's text encoder**.
3. **The closed-model pipeline (01) is the most accurate**, at the cost of API calls for every chunk and image.

The original write-up proposed a next step: use BLIP with longer, more detailed captions as text image summaries,
then embed text and images together with OpenAI embeddings and answer with GPT-4. This keeps the cheap open-source
captioner but stays in a single text-embedding space. It is listed below under future work.

## Changes from the first version

- Merged two near-duplicate scripts (Markdown + GPT-2 and PDFs + BART) into one pipeline with a `--generator` switch.
- **Embeddings are stored at index time.** The first version re-embedded every chunk on every query.
- Fixed a divide-by-zero in score normalisation when all candidates score the same.
- GPT-2 now returns only the generated answer. Before, it echoed the prompt and could exceed its 1,024-token limit.
- **Each chunk and image keeps its real source file and page.** Before, sources were guessed with
  `file_paths[idx % len(file_paths)]`, which mislabels them whenever the PDFs differ in length.
- Image file names include the PDF name, so images from different PDFs no longer overwrite each other.
- Moved from deprecated `LLMChain` and `langchain.chat_models` to current LangChain runnables (`prompt | llm`).
- Removed every hard-coded API key and absolute path. The key now comes from `OPENAI_API_KEY`, and paths come
  from CLI arguments and the config file.

## Limitations and future work

- No quantitative evaluation. Next step: a small question/answer set with retrieval hit-rate and answer
  faithfulness scoring.
- Text and image retrieval in the GPT-3.5 variants is limited by design (see findings). Next step: BLIP or GPT-4o
  text captions in a single OpenAI-embedding index, or a multimodal reranker.
- The local store does brute-force search, which is fine for thousands of chunks but not millions.
- The open-source variant only retrieves. A local generator (for example BART or a small instruction-tuned LLM)
  could be added.
- Summarising every page and image with GPT models costs money and time on large PDFs.
- `load_faiss` uses LangChain's pickle-based loader. Load only indexes you built yourself.

## Acknowledgements

- [Sentence-Transformers](https://www.sbert.net/) `all-MiniLM-L6-v2`
- [OpenAI CLIP](https://github.com/openai/CLIP) (`openai/clip-vit-base-patch32`) and
  [Salesforce BLIP](https://github.com/salesforce/BLIP) (`Salesforce/blip-image-captioning-base`) via Hugging Face Transformers
- GPT-2 and `facebook/bart-large-cnn` via Hugging Face Transformers
- OpenAI GPT-3.5 Turbo, GPT-4, GPT-4o and embeddings APIs
- [LangChain](https://github.com/langchain-ai/langchain), [FAISS](https://github.com/facebookresearch/faiss),
  [pdfplumber](https://github.com/jsvine/pdfplumber), [unstructured](https://github.com/Unstructured-IO/unstructured),
  [Tesseract](https://github.com/tesseract-ocr/tesseract), [Poppler](https://poppler.freedesktop.org/)

## License

[MIT](LICENSE) © 2026 Divya J
