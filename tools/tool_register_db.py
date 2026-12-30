# tools/tool_register_db.py
"""
Tri-collection vector ingestion tool for D.O.G.S.
Routes incoming documents into isolated ChromaDB collections:
  - knowledgeDB : Multilingual overlapping chunks for factual RAG (QA)
  - templateDB  : Intact whole documents for Retrieval-Augmented In-Context Learning (RA-ICL)
  - latexDB     : Strict LaTeX / Beamer source templates preserved verbatim
"""

import os
import re
import time
import uuid
import logging

import chromadb

from config import settings
from tools.tool_read_attachment import tool_read_attachment

logger = logging.getLogger(__name__)

# Guardrail limits
MAX_TEMPLATE_CHARS = 8000
MAX_EMBED_CHARS = 3500

_chroma_client = None


def _get_collections():
    """Lazily initializes the persistent ChromaDB client and its three isolated collections."""
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(settings.RAGDB_DIR, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(path=settings.RAGDB_DIR)

    return (
        _chroma_client.get_or_create_collection(name="knowledgeDB"),
        _chroma_client.get_or_create_collection(name="templateDB"),
        _chroma_client.get_or_create_collection(name="latexDB"),
    )


def get_routing_decision(envelope: str, model_manager) -> str:
    """Classifies whether incoming documents belong in knowledgeDB, templateDB, or latexDB."""
    system_prompt = """You are a database routing assistant.
Read the user's task envelope and decide how the attached files should be registered.

OPTIONS:
1. qa : Save as knowledge, facts, or reference material to answer future questions.
2. template : Save as a formatting template, one-shot exemplar, or style guide for future document rewriting (RA-ICL).
3. latex : Save as a LaTeX presentation (.tex), Beamer template, or LaTeX document structure.
4. none : The user did not ask to save, register, or index the attachments.

CRITICAL RULES:
- Output ONLY the exact word: qa, template, latex, or none.
- Do not explain or use punctuation."""

    response = model_manager.llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": envelope},
        ],
        max_tokens=10,
        temperature=0.1,
    )

    decision = response["choices"][0]["message"]["content"].strip().lower().strip(".,;:\"'")
    return decision if decision in {"qa", "template", "latex"} else "none"


def generate_embedding(text: str, model_manager) -> list[float]:
    """Generates a vector embedding safely bounded to the embedder's context window."""
    text_to_embed = text
    max_embed_tokens = max(settings.BGE_CONTEXT_WINDOW - 32, 256)

    try:
        tokens = model_manager.embedder.tokenize(text.encode("utf-8", errors="ignore"))
        if len(tokens) > max_embed_tokens:
            text_to_embed = model_manager.embedder.detokenize(
                tokens[:max_embed_tokens]
            ).decode("utf-8", errors="ignore")
    except Exception:
        text_to_embed = text[:MAX_EMBED_CHARS]

    embedding_response = model_manager.embedder.create_embedding(text_to_embed)
    return embedding_response["data"][0]["embedding"]


def chunk_text(text: str, max_chars: int = 1600, overlap_chars: int = 200) -> list[str]:
    """
    Splits text into overlapping chunks on multilingual sentence boundaries
    (ASCII and CJK punctuation + newlines) so space-less CJK texts chunk accurately.
    """
    sentences = re.split(r"(?<=[.!?\n。！？])", text)
    chunks = []
    current = ""

    for sentence in sentences:
        if not sentence.strip():
            continue

        # Hard-slice single oversized sentences/blocks
        if len(sentence) > max_chars:
            if current.strip():
                chunks.append(current.strip())
                current = ""
            step = max(max_chars - overlap_chars, 200)
            for i in range(0, len(sentence), step):
                part = sentence[i : i + max_chars].strip()
                if part:
                    chunks.append(part)
            continue

        if len(current) + len(sentence) > max_chars and current.strip():
            chunks.append(current.strip())
            tail = current[-overlap_chars:] if overlap_chars > 0 else ""
            current = tail + sentence
        else:
            current += sentence

    if current.strip():
        chunks.append(current.strip())

    return chunks


def tool_register_db(context: dict, model_manager) -> dict:
    """Routes and indexes extracted documents into knowledgeDB, templateDB, or latexDB."""
    logger.info("Executing tool: register_db")

    # Dynamic fallback: extract attachment text if read_attachment has not run yet
    extracted_docs = context.get("extracted_docs", [])
    if not extracted_docs:
        logger.info("'extracted_docs' empty; triggering read_attachment automatically.")
        context = tool_read_attachment(context, model_manager)
        extracted_docs = context.get("extracted_docs", [])

    if not extracted_docs:
        logger.warning("No extracted documents found; cannot register to database.")
        context["final_reply_text"] = "No valid documents were found to register in the database."
        return context

    envelope = context.get("envelope", "")
    route = get_routing_decision(envelope, model_manager)

    # Deterministic LaTeX auto-detection override
    for doc in extracted_docs:
        txt_lower = doc["text"].lower()
        filename_lower = doc["filename"].lower()
        if "\\documentclass" in txt_lower or "\\begin{document}" in txt_lower or filename_lower.endswith(".tex"):
            logger.info("Auto-detected LaTeX syntax in '%s'; routing to LATEX.", doc["filename"])
            route = "latex"
            break

    logger.info("DB ingestion route selected: %s", route.upper())

    if route == "none":
        logger.info("Router decided not to register these documents; skipping.")
        return context

    knowledge_col, template_col, latex_col = _get_collections()
    timestamp = str(int(time.time()))
    registered_files = []

    if route == "latex":
        for doc in extracted_docs:
            filename = doc["filename"]
            text = doc["text"]

            if len(text) > MAX_TEMPLATE_CHARS:
                logger.warning(
                    "LaTeX template '%s' exceeds %d chars (%d); truncating.",
                    filename,
                    MAX_TEMPLATE_CHARS,
                    len(text),
                )
                text = text[:MAX_TEMPLATE_CHARS] + "\n\n% [... LaTeX template truncated for length ...]"

            vector = generate_embedding(text, model_manager)
            doc_id = f"latex_{timestamp}_{uuid.uuid4().hex[:6]}"
            latex_col.add(
                ids=[doc_id],
                embeddings=[vector],
                documents=[text],
                metadatas=[{
                    "filename": filename,
                    "type": "latex_template",
                    "added": timestamp,
                }],
            )
            registered_files.append(filename)

    elif route == "template":
        for doc in extracted_docs:
            filename = doc["filename"]
            text = doc["text"]

            if len(text) > MAX_TEMPLATE_CHARS:
                logger.warning(
                    "Style template '%s' exceeds %d chars (%d); truncating for RA-ICL efficiency.",
                    filename,
                    MAX_TEMPLATE_CHARS,
                    len(text),
                )
                text = text[:MAX_TEMPLATE_CHARS] + "\n\n[... Template truncated for length ...]"

            vector = generate_embedding(text, model_manager)
            doc_id = f"template_{timestamp}_{uuid.uuid4().hex[:6]}"
            template_col.add(
                ids=[doc_id],
                embeddings=[vector],
                documents=[text],
                metadatas=[{
                    "filename": filename,
                    "type": "style_template",
                    "added": timestamp,
                }],
            )
            registered_files.append(filename)

    elif route == "qa":
        for doc in extracted_docs:
            filename = doc["filename"]
            chunks = chunk_text(doc["text"])
            if not chunks:
                continue

            ids, embeddings, documents, metadatas = [], [], [], []
            for idx, chunk in enumerate(chunks):
                ids.append(f"chunk_{timestamp}_{uuid.uuid4().hex[:6]}_{idx}")
                embeddings.append(generate_embedding(chunk, model_manager))
                documents.append(chunk)
                metadatas.append({
                    "filename": filename,
                    "type": "knowledge_chunk",
                    "chunk_index": idx,
                    "total_chunks": len(chunks),
                    "added": timestamp,
                })

            knowledge_col.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            registered_files.append(filename)

    db_labels = {
        "latex": "LaTeX Template Library (latexDB)",
        "template": "Style Template Library (templateDB / RA-ICL)",
        "qa": "Knowledge Base (knowledgeDB / RAG)",
    }
    db_name = db_labels.get(route, "Database")
    file_list = "\n".join(f"- {name}" for name in registered_files)
    context["final_reply_text"] = f"Successfully registered the following document(s) into {db_name}:\n{file_list}"
    logger.info("Registered %d file(s) into %s.", len(registered_files), route)

    return context