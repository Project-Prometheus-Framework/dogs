# tools/tool_retrieve_db.py
"""
Routed retrieval and generation tool for D.O.G.S.
Supports three distinct retrieval modes with optional fuzzy filename filtering:
  - qa       : Dynamic-k factual RAG over knowledgeDB
  - template : Whole-document Retrieval-Augmented In-Context Learning (RA-ICL) over templateDB
  - latex    : Strict LaTeX / Beamer generation over latexDB with deterministic output sanitization
"""

import os
import re
import difflib
import logging

import chromadb

from config import settings

logger = logging.getLogger(__name__)

MAX_EMBED_CHARS = 3500
MAX_TEMPLATE_CHARS = 6000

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


def _compute_safe_max_tokens(prompt_text: str, model_manager, cap: int = 2048) -> int:
    """Clamps generation length safely inside LLM_CONTEXT_WINDOW using native tokenization."""
    context_window = settings.LLM_CONTEXT_WINDOW
    try:
        prompt_tokens = len(model_manager.llm.tokenize(prompt_text.encode("utf-8", errors="ignore")))
    except Exception:
        prompt_tokens = len(prompt_text)

    remaining = max(context_window - prompt_tokens - 100, 128)
    return min(cap, remaining)


def clean_latex_output(raw_text: str) -> str:
    """Strips markdown fences and conversational wrappers to yield compilable LaTeX code."""
    cleaned = re.sub(r"^```(?:latex|tex)?", "", raw_text, flags=re.MULTILINE | re.IGNORECASE)
    cleaned = re.sub(r"```$", "", cleaned, flags=re.MULTILINE).strip()

    if "\\documentclass" in cleaned:
        cleaned = "\\documentclass" + cleaned.split("\\documentclass", 1)[1]

    if "\\end{document}" in cleaned:
        cleaned = cleaned.split("\\end{document}", 1)[0] + "\\end{document}"

    return cleaned.strip()


def build_query_text(context: dict) -> str:
    """Combines task envelope, body text, and extracted attachment text cleanly."""
    parts = []

    envelope = context.get("envelope", "").strip()
    if envelope:
        parts.append(envelope)

    body = context.get("body", "").strip()
    if body and body not in envelope:
        parts.append(body)

    for doc in context.get("extracted_docs", []):
        doc_text = doc.get("text", "").strip()
        if doc_text:
            parts.append(doc_text)

    return "\n\n".join(parts)


def get_routing_decision(query_text: str, model_manager) -> str:
    """Classifies retrieval intent across factual QA, RA-ICL style templating, or LaTeX."""
    system_prompt = """You are a retrieval router. Read the user's input.
Decide which database operation is needed:
1. qa : Answer questions or look up facts from saved reference documents.
2. template : Rewrite or format text to match a saved style guide or template (RA-ICL).
3. latex : Generate compilable LaTeX source code, Beamer slides, or a .tex document.
4. none : No database lookup is needed.

Output ONLY the exact word: qa, template, latex, or none. Do not explain."""

    response = model_manager.llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query_text[:2000]},
        ],
        max_tokens=10,
        temperature=0.1,
    )
    decision = response["choices"][0]["message"]["content"].strip().lower().strip(".,;:\"'")
    return decision if decision in {"qa", "template", "latex"} else "none"


def extract_filename_filter(query_text: str, collection, model_manager):
    """Detects an explicitly named file and fuzzy-matches it against stored metadata."""
    if collection.count() == 0:
        return None

    system_prompt = (
        "You are a document title detector. Read the user's input. "
        "Is a specific document, file, or template name mentioned? "
        "If YES, output ONLY the exact name mentioned. If NO, output: none. "
        "Do not explain or add punctuation."
    )

    response = model_manager.llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query_text[:2000]},
        ],
        max_tokens=20,
        temperature=0.1,
    )

    extracted_name = response["choices"][0]["message"]["content"].strip().strip("\"'")
    if not extracted_name or extracted_name.lower() == "none":
        logger.info("No specific filename detected; using general semantic search.")
        return None

    try:
        db_data = collection.get(include=["metadatas"])
        metadatas = db_data.get("metadatas", [])
        unique_filenames = list({
            m["filename"] for m in metadatas if m and m.get("filename")
        })
        # Fuzzy-match partial or slightly misspelled names (e.g., "Q3Report" -> "2026_Q3Report_Final.docx")
        matches = difflib.get_close_matches(extracted_name, unique_filenames, n=1, cutoff=0.3)
        if matches:
            logger.info("Scoped retrieval to matched file: %s", matches[0])
            return {"filename": matches[0]}
    except Exception as e:
        logger.warning("Failed to apply filename metadata filter: %s", e)

    return None


def generate_embedding(text: str, model_manager) -> list[float]:
    """Generates a query embedding safely bounded to the embedder's context window."""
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


def tool_retrieve_db(context: dict, model_manager) -> dict:
    """Executes routed retrieval (QA, RA-ICL template, or LaTeX) and generates the response."""
    logger.info("Executing tool: retrieve_db")

    query_text = build_query_text(context)
    if not query_text.strip():
        logger.warning("No text found in context to query.")
        return context

    route = get_routing_decision(query_text, model_manager)
    logger.info("DB retrieval route selected: %s", route.upper())

    if route == "none":
        logger.info("Router decided no database retrieval is needed.")
        return context

    knowledge_col, template_col, latex_col = _get_collections()
    query_vector = generate_embedding(query_text, model_manager)

    # =========================================================================
    # BRANCH A: LATEX DB (Strict Compilable Code Generation)
    # =========================================================================
    if route == "latex":
        retrieved_templates = []

        if latex_col.count() > 0:
            where_filter = extract_filename_filter(query_text, latex_col, model_manager)
            results = latex_col.query(
                query_embeddings=[query_vector],
                n_results=1,
                where=where_filter,
            )
            retrieved_templates = results["documents"][0] if results.get("documents") else []

        # Fallback to templateDB if latexDB had no matching entry
        if not retrieved_templates and template_col.count() > 0:
            where_filter = extract_filename_filter(query_text, template_col, model_manager)
            results = template_col.query(
                query_embeddings=[query_vector],
                n_results=1,
                where=where_filter,
            )
            retrieved_templates = results["documents"][0] if results.get("documents") else []

        if not retrieved_templates:
            context["final_reply_text"] = "Error: No relevant LaTeX template was found in the database."
            return context

        template_text = retrieved_templates[0]
        safe_query_text = query_text[:MAX_TEMPLATE_CHARS]

        sys_prompt = """You are an expert LaTeX compiler and typesetter.
Your ONLY task is to inject and format the user's content using the provided LATEX TEMPLATE.

CRITICAL RULES:
1. Output strictly valid, compilable LaTeX source code.
2. Do NOT include introductory or conversational text.
3. Preserve all LaTeX commands, preambles, packages, and custom definitions from the template verbatim.
4. Do NOT swap closing braces '}' with parentheses ')'.
5. Do NOT inject stray math delimiters '$' around text attributes."""

        user_prompt = f"LATEX TEMPLATE:\n{template_text}\n\nUSER CONTENT:\n{safe_query_text}"
        safe_max = _compute_safe_max_tokens(sys_prompt + "\n" + user_prompt, model_manager, cap=4096)

        response = model_manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max,
            temperature=0.1,
        )

        context["final_reply_text"] = clean_latex_output(response["choices"][0]["message"]["content"])
        logger.info("LaTeX output generated and sanitized.")

    # =========================================================================
    # BRANCH B: KNOWLEDGE DB (Dynamic-k Factual RAG)
    # =========================================================================
    elif route == "qa":
        total_docs = knowledge_col.count()
        if total_docs == 0:
            context["final_reply_text"] = "The knowledge base is currently empty. Register documents first before querying."
            return context

        query_len = len(query_text)
        if query_len < 300:
            k = 2
        elif query_len <= 1500:
            k = 3
        else:
            k = 4
        k = min(k, total_docs)

        logger.info("Query length is %d chars; retrieving top %d chunk(s).", query_len, k)
        where_filter = extract_filename_filter(query_text, knowledge_col, model_manager)

        results = knowledge_col.query(
            query_embeddings=[query_vector],
            n_results=k,
            where=where_filter,
        )

        retrieved_chunks = results["documents"][0] if results.get("documents") else []
        if not retrieved_chunks:
            context["final_reply_text"] = "I searched the knowledge base but could not find relevant information."
            return context

        context_block = "\n\n---\n\n".join(retrieved_chunks)
        sys_prompt = (
            "You are a precise local research assistant. Answer the user's query using ONLY "
            "the provided database context. If the context does not contain the answer, state that clearly."
        )
        user_prompt = f"DATABASE CONTEXT:\n{context_block}\n\nUSER QUERY:\n{query_text}"
        safe_max = _compute_safe_max_tokens(sys_prompt + "\n" + user_prompt, model_manager, cap=2048)

        response = model_manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max,
            temperature=0.3,
        )

        ans = response["choices"][0]["message"]["content"].strip()
        context["final_reply_text"] = f"Here is the answer from the knowledge base:\n\n{ans}"

    # =========================================================================
    # BRANCH C: TEMPLATE DB (Whole-Document RA-ICL Rewriting)
    # =========================================================================
    elif route == "template":
        if template_col.count() == 0:
            context["final_reply_text"] = "The style template library is currently empty. Register a template first."
            return context

        where_filter = extract_filename_filter(query_text, template_col, model_manager)
        results = template_col.query(
            query_embeddings=[query_vector],
            n_results=1,
            where=where_filter,
        )

        retrieved_templates = results["documents"][0] if results.get("documents") else []
        if not retrieved_templates:
            context["final_reply_text"] = "I searched the template library but could not find a matching style guide."
            return context

        template_text = retrieved_templates[0]
        safe_query_text = query_text[:MAX_TEMPLATE_CHARS]

        sys_prompt = (
            "You are a professional editor. Rewrite the user's content so that it faithfully "
            "matches the structure, tone, and formatting of the provided STYLE TEMPLATE."
        )
        user_prompt = f"STYLE TEMPLATE:\n{template_text}\n\nUSER CONTENT TO REWRITE:\n{safe_query_text}"
        safe_max = _compute_safe_max_tokens(sys_prompt + "\n" + user_prompt, model_manager, cap=3072)

        response = model_manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max,
            temperature=0.4,
        )

        ans = response["choices"][0]["message"]["content"].strip()
        context["final_reply_text"] = f"Here is your rewritten text based on the retrieved template:\n\n{ans}"

    return context