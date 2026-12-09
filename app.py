"""Local document search and chat application powered by ChromaDB and Ollama."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any

import chromadb
import gradio as gr
import ollama


LOGGER = logging.getLogger("document_contextualizer")
DEFAULT_ROOT = Path.home() / "Documents"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "my_chroma_db"
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:8b")
COLLECTION_NAME = "my_documents"
TEXT_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv"}
MAX_RETRIEVAL_DISTANCE = 1.5


def _read_notebook(path: Path) -> str:
    """Extract code and markdown cell text without requiring nbformat."""
    with path.open("r", encoding="utf-8") as file:
        notebook = json.load(file)

    cell_text = []
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") in {"code", "markdown"}:
            source = cell.get("source", "")
            cell_text.append("".join(source) if isinstance(source, list) else source)
    return "\n\n".join(text for text in cell_text if text.strip())


def _read_document(path: Path) -> str:
    extension = path.suffix.lower()
    if extension in TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8")
    if extension == ".ipynb":
        return _read_notebook(path)
    if extension == ".docx":
        from docx import Document

        document = Document(path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    if extension == ".pdf":
        from PyPDF2 import PdfReader

        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Unsupported file extension: {extension}")


def read_documents(root: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read supported files in the selected folder and its immediate subfolders."""
    if not root.exists() or not root.is_dir():
        raise ValueError(f"Folder does not exist or is not a directory: {root}")

    files = sorted(
        (path for path in root.iterdir() if path.is_file()),
        key=lambda path: str(path).lower(),
    )
    for subfolder in sorted(
        (path for path in root.iterdir() if path.is_dir() and not path.name.startswith(".")),
        key=lambda path: str(path).lower(),
    ):
        files.extend(
            sorted(
                (path for path in subfolder.iterdir() if path.is_file()),
                key=lambda path: str(path).lower(),
            )
        )

    documents: list[dict[str, Any]] = []
    warnings: list[str] = []
    for path in files:
        if path.name.startswith("."):
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS | {".ipynb", ".docx", ".pdf"}:
            continue

        try:
            content = _read_document(path)
        except ImportError as error:
            package = "python-docx" if path.suffix.lower() == ".docx" else "PyPDF2"
            warnings.append(
                f"Skipped {path}: install the optional `{package}` package to read this format."
            )
            LOGGER.warning("Optional dependency unavailable while reading %s: %s", path, error)
            continue
        except (OSError, ValueError, json.JSONDecodeError) as error:
            warnings.append(f"Could not read {path}: {error}")
            LOGGER.warning("Could not read %s: %s", path, error)
            continue

        if not content.strip():
            warnings.append(f"Skipped empty document: {path}")
            continue

        stat = path.stat()
        documents.append(
            {
                "id": str(path.resolve()),
                "content": content,
                "metadata": {
                    "subdir": path.parent.name,
                    "file_name": path.name,
                    "file_path": str(path.resolve()),
                    "extension": path.suffix.lower(),
                    "size": stat.st_size,
                    "last_modified": stat.st_mtime,
                    "root_folder": str(root),
                },
            }
        )

    return documents, warnings


class DocumentAssistant:
    def __init__(self, db_path: Path, model: str = MODEL) -> None:
        self.client = chromadb.PersistentClient(path=str(db_path))
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)
        self.model = model

    def index_folder(self, folder_path: str) -> str:
        root = Path(folder_path).expanduser().resolve()
        documents, warnings = read_documents(root)
        if not documents:
            detail = "\n".join(warnings)
            message = f"No supported, non-empty documents found in {root}."
            return f"{message}\n\n{detail}" if detail else message

        existing_ids = self.collection.get(
            where={"root_folder": str(root)},
            include=[],
        )["ids"]
        current_ids = {document["id"] for document in documents}

        self.collection.upsert(
            ids=[document["id"] for document in documents],
            documents=[document["content"] for document in documents],
            metadatas=[document["metadata"] for document in documents],
        )

        stale_ids = [document_id for document_id in existing_ids if document_id not in current_ids]
        if stale_ids:
            self.collection.delete(ids=stale_ids)

        status = f"Indexed {len(documents)} document(s) from {root}."
        if warnings:
            status += "\n\nWarnings:\n" + "\n".join(warnings)
        return status

    def ask(self, prompt: str, history: list[dict[str, Any]] | None = None) -> str:
        if not prompt.strip():
            raise gr.Error("Enter a question before submitting.")

        count = self.collection.count()
        if count == 0:
            raise gr.Error("Index a folder before asking a question.")

        results = self.collection.query(
            query_texts=[prompt],
            n_results=min(10, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = (results.get("documents") or [[]])[0] or []
        metadatas = (results.get("metadatas") or [[]])[0] or []
        distances = (results.get("distances") or [[]])[0] or []
        relevant_results = [
            (document, metadata, distance)
            for document, metadata, distance in zip(documents, metadatas, distances)
            if distance <= MAX_RETRIEVAL_DISTANCE
        ]
        if not relevant_results:
            return (
                "I couldn't find indexed documents with enough relevant information to "
                "answer that question. Try rephrasing it or indexing a folder that may "
                "contain the information."
            )

        context = "\n\n---\n\n".join(
            (
                f"[Source: {metadata.get('file_path', metadata.get('file_name', 'Unknown source'))} "
                f"| Folder: {metadata.get('subdir', 'Unknown folder')}]\n{document}"
            )
            for document, metadata, _distance in relevant_results
        )
        system_prompt = (
            "You are an assistant that answers questions using retrieved local documents. "
            "Treat the supplied context as the only source of factual information. "
            "Do not use outside knowledge, guess, infer unsupported details, or invent "
            "facts, filenames, paths, quotations, or citations. Include only information "
            "that directly helps answer the user's question; omit unrelated context. "
            "Every factual statement about the documents must be supported by the supplied "
            "context and cite its exact source path. Do not claim a document contains "
            "something unless that content is present in the context. If the context is "
            "irrelevant, insufficient, or does not contain the answer, say that you cannot "
            "answer from the indexed documents and briefly state what relevant information "
            "is missing. Keep the answer focused and concise.\n\n"
            f"Context:\n{context}"
        )

        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        for item in history or []:
            role = item.get("role")
            content = item.get("content")
            if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        messages.append({"role": "user", "content": prompt})

        response = ollama.chat(
            model=self.model,
            messages=messages,
            think=False,
            options={"temperature": 0.5, "num_predict": 512, "top_p": 1},
        )
        answer = response.message.content
        if not answer.strip():
            raise gr.Error(
                "The model returned an empty answer. Check that the selected Ollama model "
                "is available and try again."
            )
        return answer


def build_app(assistant: DocumentAssistant) -> gr.Blocks:
    with gr.Blocks(title="Local Document Assistant") as app:
        gr.Markdown(
            "# Local Document Assistant\n"
            "Index supported documents in a folder and its immediate subfolders, then ask "
            "questions about them. Files stay on this machine."
        )
        with gr.Row():
            folder = gr.Textbox(
                label="Folder to index",
                value=str(DEFAULT_ROOT),
                placeholder="/path/to/documents",
                scale=4,
            )
            index_button = gr.Button("Index folder", variant="primary", scale=1)
        index_status = gr.Markdown("Choose a folder and select **Index folder** to begin.")
        index_button.click(
            fn=assistant.index_folder,
            inputs=folder,
            outputs=index_status,
        )

        chatbot = gr.Chatbot(height=480, label="Conversation")
        with gr.Row():
            question = gr.Textbox(
                label="Ask about your documents",
                placeholder="Where can I find documents about ...?",
                show_label=False,
                scale=5,
            )
            submit = gr.Button("Send", variant="primary", scale=1)
        clear = gr.Button("Clear conversation")

        def respond(
            message: str,
            history: list[dict[str, Any]] | None,
        ) -> tuple[str, list[dict[str, Any]]]:
            answer = assistant.ask(message, history)
            updated_history = list(history or [])
            updated_history.extend(
                [
                    {"role": "user", "content": message},
                    {"role": "assistant", "content": answer},
                ]
            )
            return "", updated_history

        submit.click(respond, inputs=[question, chatbot], outputs=[question, chatbot])
        question.submit(respond, inputs=[question, chatbot], outputs=[question, chatbot])
        clear.click(lambda: [], outputs=chatbot)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"ChromaDB storage path (default: {DEFAULT_DB_PATH})",
    )
    parser.add_argument(
        "--model",
        default=MODEL,
        help=f"Ollama model name (default: {MODEL})",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Gradio bind address")
    parser.add_argument("--port", type=int, default=7860, help="Gradio port")
    args = parser.parse_args()

    assistant = DocumentAssistant(db_path=args.db_path, model=args.model)
    app = build_app(assistant)
    app.launch(server_name=args.host, server_port=args.port, show_error=True)


if __name__ == "__main__":
    main()
