# Local Document Assistant

A local document search and chat app built with Python, Gradio, ChromaDB, and
Ollama. Choose a folder to index, then ask questions about its supported
documents. Answers use retrieved document context and cite source paths.

## What it does

- Indexes supported files in a selected folder and its immediate subfolders.
- Stores document text and metadata in a persistent local ChromaDB collection.
- Updates indexed files when you index the same folder again and removes entries
  for files that are no longer present in that folder.
- Retrieves relevant passages before asking the local Ollama model to answer.
- Filters out low-relevance search results; if nothing meets the current
  relevance threshold, the app returns a no-match response without asking the
  model.
- Instructs the model to stay grounded in the retrieved context, avoid
  unsupported claims, omit unrelated details, and cite exact source paths.
- Keeps the Gradio interface bound to `127.0.0.1` by default.

## Requirements

- Python 3.10 or later.
- [Ollama](https://ollama.com/) installed and running locally.
- The model used by the app. By default, this is `qwen3:8b`.

The app's Python dependencies are `chromadb`, `gradio`, and `ollama`.
PDF and DOCX reading are optional and require `PyPDF2` and `python-docx`,
respectively.

## Setup

From the project directory, create and activate a virtual environment, then
install the required packages:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install chromadb gradio ollama
```

Install and start Ollama, then download the default model:

```bash
ollama pull qwen3:8b
```

For optional PDF or DOCX support, install:

```bash
python -m pip install PyPDF2 python-docx
```

## Run

```bash
python app.py
```

Open the local URL printed by Gradio (normally `http://127.0.0.1:7860`).
Enter a folder path, select **Index folder**, and then ask questions in the
chat.

Useful options:

```bash
python app.py --help
python app.py --model qwen3:8b --port 7861
python app.py --db-path ./my_chroma_db
```

You can also select a model through the `OLLAMA_MODEL` environment variable:

```bash
OLLAMA_MODEL=qwen3:8b python app.py
```

The default database path is `my_chroma_db` beside `app.py`. Keep this directory
to preserve the local index. The app searches all folders indexed in that
database.

## Supported document formats

- Plain text: `.txt`
- Markdown: `.md`
- Python: `.py`
- JSON: `.json`
- CSV: `.csv`
- Jupyter notebooks: `.ipynb` (code and Markdown cells)
- Word documents: `.docx` (paragraph text)
- PDFs: `.pdf` (extractable text; scanned-image PDFs may need OCR)

The selected folder and its direct child folders are scanned; deeper nested
folders are not currently scanned. Unsupported file types and empty documents
are skipped.

## Relevance and answer limitations

Search uses ChromaDB's default text embedding behavior and the app currently
accepts results with a distance of at most `1.5`. This cutoff is a practical
starting point, not a universal relevance score; adjust
`MAX_RETRIEVAL_DISTANCE` in `app.py` if relevant documents are missed or
unrelated documents appear. Retrieval quality depends on the indexed content
and wording of the question. The model can still make mistakes, so check the
cited source documents for important answers.

## Sharing and desktop packaging

The current app is a local Python application, not an installer or hosted
service. Each user can run it on their own Mac, select their own documents
folder, and keep their index on their computer.

The planned distribution direction is a macOS desktop app. No desktop wrapper,
installer, signing, or notarization is implemented yet. Bundling Ollama and
the model would make distribution substantially larger and more involved; a
more practical first version would package the app and arrange for the model to
be downloaded during first-run setup. The recipient's Mac would still need to
support running the selected model.
