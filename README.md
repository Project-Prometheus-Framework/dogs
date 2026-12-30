# D.O.G.S. (Deterministic Operational & Generative System)

**D.O.G.S.** is the headless, stateless local AI execution engine under the **Project Prometheus Framework**. It runs quantized GGUF models locally via `llama.cpp` on consumer CPUs or GPUs, combining direct model generation with verified multi-step tool chaining, offline OCR, and tri-collection local RAG.

This repository isolates the **transport-agnostic core engine and five built-in tools** alongside a minimal CLI/REPL test runner (`main.py`). Desktop UI, web, and email adapters are kept separate and plug into `core.pipeline.process_task()`.

---

## Architecture & Execution Modes

Every task is normalized into a compact three-field routing envelope (`SUBJECT`, `ATTACHMENTS`, `FIRST PARAGRAPH`) and executed over a stateless context dictionary in one of two modes:

1. **Direct Model Inquiry (zero-tool path):** Uses native `llama.cpp` tokenization to process arbitrary-length text within `LLM_CONTEXT_WINDOW` (25% input chunk / 50% output cap / 10% sliding memory tail) across multilingual sentence boundaries.
2. **Verified Tool-Chain Execution (`Plan -> Verify -> Run -> Reactive Flush`):** Plans an ordered sequence of tools from `tools/registry.json`, validates tool names with bounded self-correction, enforces deterministic guards (e.g., skipping `read_attachment` when no files are attached), and flushes deferred file exports once content is ready.

### Built-In Tools (`tools/`)

| Tool | Function |
| :--- | :--- |
| `read_attachment` | Digital-first reader (`.txt`, `.md`, `.tex`, `.csv`, `.json`, `.pdf` via PyMuPDF, `.docx` with merged-cell table deduplication) with optional offline RapidOCR fallback for scanned PDFs, embedded DOCX images, and standalone images. |
| `register_db` | Tri-collection ChromaDB ingestion routing documents into `knowledgeDB` (overlapping multilingual chunks for QA), `templateDB` (intact exemplars for RA-ICL), or `latexDB` (verbatim LaTeX/Beamer templates with auto-detection). |
| `retrieve_db` | Routed retrieval across `qa` (dynamic-`k` RAG), `template` (RA-ICL rewriting), and `latex` (strict compilable LaTeX output sanitization) with fuzzy filename metadata scoping. |
| `summarize` | Context-safe iterative Map-Reduce summarization using exact native token budgets and stagnation guards while preserving prompt instructions (language, tone, format) across passes. |
| `create_attachment` | Deferred multi-format exporter (`pdf`, `docx`, `txt`, `md`, `tex`). Sets `pending_attachment` if triggered before content generation and auto-flushes once output text is ready. |

---

## Repository Structure

```text
dogs/
├── .gitignore
├── LICENSE
├── NOTICE
├── TRADEMARKS.md
├── README.md
├── requirements.txt
├── main.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── core/
│   ├── __init__.py
│   ├── model_manager.py
│   └── pipeline.py
├── tools/
│   ├── __init__.py
│   ├── registry.json
│   ├── tool_create_attachment.py
│   ├── tool_read_attachment.py
│   ├── tool_register_db.py
│   ├── tool_retrieve_db.py
│   └── tool_summarize.py
└── models/
    └── .gitkeep
```

Runtime directories (`chroma_data/`, `incoming_attachments/`, `outgoing_attachments/`) are created automatically on startup and ignored by Git.

---

## Installation

### 1. Create an Environment (Python 3.11+ recommended)

```bash
git clone https://github.com/Project-Prometheus-Framework/dogs.git
cd dogs

# Using Conda:
conda create -n dogs-core python=3.11 -y
conda activate dogs-core

# Or using venv:
# python -m venv .venv
# source .venv/bin/activate   # Windows: .venv\Scripts\activate
```

### 2. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **No C++ compiler on Windows:** If `llama-cpp-python` tries to build from source, install a pre-built CPU wheel first and then re-run `requirements.txt`:
> ```bash
> pip install llama-cpp-python --prefer-binary --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
> pip install -r requirements.txt
> ```
>
> **OCR note:** `rapidocr-onnxruntime` is optional for offline OCR on scanned PDFs and images. Comment it out in `requirements.txt` if you only process digital documents. Some builds require `numpy<2.0.0`.

### 3. Place Local GGUF Models

Model weights are **not** bundled with this repository. Download a compatible instruction-tuned GGUF LLM and a GGUF embedding model into `models/`. Default filenames expected by `config/settings.py`:

* Main LLM: `gemma-4-E4B-it-Q4_K_M.gguf`
* Embedder: `bge-m3-Q4_K_M.gguf`

---

## Windows Troubleshooting (`llama-cpp-python` DLL Error)

If importing `llama_cpp` fails on Windows (seen up through `llama-cpp-python` `0.3.38`, upstream Issue `#1993`) with:

```text
RuntimeError: Failed to load shared library '...\llama_cpp\lib\llama.dll': Could not find module '...' (or one of its dependencies).
```

Open:

```text
<your-env>\Lib\site-packages\llama_cpp\_ctypes_extensions.py
```

Inside `load_shared_library`, comment out the `winmode` line:

```python
if sys.platform == "win32":
    # cdll_args["winmode"] = ctypes.RTLD_GLOBAL
```

Verify the fix with:

```bash
python -c "import llama_cpp; print(llama_cpp.__version__)"
python main.py --check
```

If the error still persists after commenting out that line, verify that the **Microsoft Visual C++ Redistributable 2015–2022 (x64)** is installed and that you did not install a CUDA wheel on a CPU-only machine.

---

## Configuration

Edit `config/settings.py` or override defaults via environment variables:

| Environment Variable | Default | Purpose |
| :--- | :--- | :--- |
| `DOGS_MODEL` | `gemma-4-E4B-it-Q4_K_M.gguf` | Active main LLM filename inside `models/` |
| `DOGS_BGE_MODEL` | `bge-m3-Q4_K_M.gguf` | Active embedding model filename inside `models/` |
| `DOGS_LLM_GPU_LAYERS` | `0` | GPU offload layers for LLM (`0` = CPU-only, `-1` = all layers) |
| `DOGS_BGE_GPU_LAYERS` | `0` | GPU offload layers for embedder |
| `DOGS_LLM_THREADS` | `4` | CPU threads for main LLM |
| `DOGS_BGE_THREADS` | `4` | CPU threads for embedder |
| `DOGS_LLM_CTX` | `16384` | Context window size (tokens) for main LLM |
| `DOGS_BGE_CTX` | `2048` | Context window size (tokens) for embedder |

---

## Usage

### Preflight Check (Instant, No Model Load)

```bash
python main.py --check
python main.py --list-tools
```

### Interactive REPL (Keeps Models Warm in RAM)

```bash
python main.py
```

Available REPL commands: `/status`, `/tools`, `/quit`.

### Single-Shot CLI

```bash
# Direct inquiry (zero-tool path)
python main.py --subject "Short reply" --body "Write a two-sentence confirmation for Friday at 10 AM."

# Auto Plan -> Verify with local attachment
python main.py --subject "Summarize as Markdown" --body "Give 5 key takeaways." --files path/to/doc.pdf

# Explicit override chain (bypasses Planner/Verifier) + deferred export
python main.py --subject "Summarize as Markdown" --body "Key points only." --files path/to/doc.pdf --chain create_attachment read_attachment summarize

# Structured JSON output (logs go to stderr, JSON goes to stdout)
python main.py --quiet --json --subject "Quick check" --body "Explain GGUF in two sentences."
```

Other CLI flags: `--body-file <path>` (UTF-8 prompt file).

### Programmatic Integration

```python
from core.model_manager import model_manager
from core.pipeline import process_task

result = process_task(
    subject="Summarize as Markdown",
    body="Extract 5 key takeaways.",
    attachments=["path/to/doc.pdf"],   # str, list[str], or [{"filename": str, "content": bytes}]
    override_chain=None,               # optional list[str] to bypass Planner/Verifier
)

print(result["tool_chain"])   # list[str]
print(result["reply_text"])   # str
print(result["attachments"])  # list[{"filename": str, "content": bytes}]

model_manager.unload_models()
```

---

## Adding Custom Tools

1. Create `tools/tool_<name>.py` implementing:
   ```python
   def tool_<name>(context: dict, model_manager) -> dict:
       # Read/modify context and return it
       return context
   ```
2. Register it in `tools/registry.json` with `name` and a concise routing `description`. The pipeline loads it dynamically at startup.

---

## Known Limitations

* **PDF export encoding:** `create_attachment` uses `fpdf2` built-in Helvetica (Latin-1). For full Unicode/CJK output, export as `docx`, `md`, `txt`, or `tex`.
* **Legacy `.doc` files:** Not supported directly; convert to `.docx` or `.pdf` first.
* **Privacy hygiene:** `incoming_attachments/`, `outgoing_attachments/`, and `chroma_data/` store local processed content and vector indexes. They are gitignored by default—clear them before sharing or packaging a workspace.

---

## License & Brand Notice

- **Code & Documentation:** Licensed under the [Apache License 2.0](LICENSE).
- **Attribution:** See [NOTICE](NOTICE) for required redistribution notices.
- **Names & Logos:** *Project Prometheus Framework*, *C.A.T.S.*, *D.O.G.S.*, and all official logos are reserved by FJ and are not covered by the Apache-2.0 grant. See [TRADEMARKS.md](TRADEMARKS.md) for usage guidelines.
