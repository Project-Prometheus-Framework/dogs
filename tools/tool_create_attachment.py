# tools/tool_create_attachment.py
"""
Deferred multi-format output exporter.
If invoked before output text exists, marks context['pending_attachment'] = True
so the core pipeline automatically flushes file generation once content is ready.
"""

import io
import os
import logging
from datetime import datetime

import docx
from fpdf import FPDF

from config import settings

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"pdf", "docx", "txt", "md", "tex"}


def get_requested_format(envelope: str, model_manager) -> str:
    """Uses the local LLM to detect an explicitly requested output format from the task envelope."""
    system_prompt = """You are a file formatting assistant.
Read the user's task envelope and determine whether they requested a specific output file format.

SUPPORTED FORMATS: pdf, docx, txt, md, tex
DEFAULT: none

CRITICAL RULES:
1. If the user explicitly asks for a format (e.g., "save as pdf", "export to word", "make a markdown file", "save as latex"), output ONLY the exact extension: pdf, docx, txt, md, or tex.
2. Map "Word" -> docx, "text" -> txt, "Markdown" -> md, "LaTeX" -> tex.
3. If no format is specified, output: none

Output ONLY the extension name or "none". No punctuation, no explanation."""

    response = model_manager.llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": envelope},
        ],
        max_tokens=10,
        temperature=0.1,
    )

    fmt = response["choices"][0]["message"]["content"].strip().lower().lstrip(".")
    return fmt if fmt in SUPPORTED_FORMATS else "none"


def create_pdf(text: str) -> bytes:
    """Generates a clean PDF in memory using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)

    try:
        clean_text = text.encode("latin-1").decode("latin-1")
    except UnicodeEncodeError:
        logger.warning(
            "Output contains non-Latin characters; FPDF built-in Helvetica replaces unsupported glyphs. "
            "Use docx, md, or txt for full Unicode/CJK fidelity."
        )
        clean_text = text.encode("latin-1", "replace").decode("latin-1")

    pdf.multi_cell(pdf.epw, 5, clean_text)
    return bytes(pdf.output())


def create_docx(text: str) -> bytes:
    """Generates a UTF-8 DOCX document in memory using python-docx."""
    doc = docx.Document()
    for para in text.split("\n\n"):
        if para.strip():
            doc.add_paragraph(para.strip())

    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def tool_create_attachment(context: dict, model_manager) -> dict:
    """
    Exports context['final_reply_text'] to a file in OUTGOING_DIR and appends it
    to context['outgoing_attachments']. Defers if no output text is available yet.
    """
    logger.info("Executing tool: create_attachment")

    text_to_export = context.get("final_reply_text", "").strip()
    if not text_to_export:
        logger.info("Deferring 'create_attachment': waiting for content generation.")
        context["pending_attachment"] = True
        return context

    envelope = context.get("envelope", "")
    chosen_format = get_requested_format(envelope, model_manager)

    # Smart default when no explicit format was requested
    if chosen_format == "none":
        chosen_format = "tex" if "\\documentclass" in text_to_export else "pdf"

    logger.info("Generating output file in format: %s", chosen_format.upper())

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"attachment_{timestamp}.{chosen_format}"

    try:
        if chosen_format in {"txt", "md", "tex"}:
            file_bytes = text_to_export.encode("utf-8")
        elif chosen_format == "docx":
            file_bytes = create_docx(text_to_export)
        else:
            file_bytes = create_pdf(text_to_export)
    except Exception as e:
        logger.error("Failed to generate %s file: %s", chosen_format, e)
        file_bytes = text_to_export.encode("utf-8")
        filename = f"attachment_{timestamp}_fallback.txt"
        logger.info("Falling back to plain text (.txt) export.")

    if file_bytes:
        os.makedirs(settings.OUTGOING_DIR, exist_ok=True)
        file_path = os.path.join(settings.OUTGOING_DIR, filename)

        try:
            with open(file_path, "wb") as f:
                f.write(file_bytes)
            logger.info("Saved local output copy to %s", file_path)
        except Exception as e:
            logger.error("Failed to save local output copy: %s", e)

        context.setdefault("outgoing_attachments", []).append({
            "filename": filename,
            "content": file_bytes,
        })
        logger.info("Attached generated output: %s", filename)

    context["pending_attachment"] = False
    return context