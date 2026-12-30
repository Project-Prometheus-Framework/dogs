# tools/tool_read_attachment.py
"""
Digital-first attachment reader with offline RapidOCR fallback.
Supports plain-text formats (.txt, .md, .tex, .csv, .json), PDFs (.pdf),
Word documents (.docx), and standalone images.
"""

import io
import os
import logging
from datetime import datetime

import docx
import pymupdf
import numpy as np
from PIL import Image

from config import settings

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = {"txt", "md", "tex", "csv", "json"}
IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "webp", "tiff"}

# Lazily cached RapidOCR instance to avoid reloading ONNX models on every call
_ocr_engine = None


def _get_ocr_engine():
    """Returns a cached RapidOCR engine instance, or None if not installed."""
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine

    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        logger.error(
            "rapidocr_onnxruntime is not installed. "
            "Install it with: pip install rapidocr-onnxruntime"
        )
        return None

    _ocr_engine = RapidOCR()
    return _ocr_engine


def _extract_images_from_docx(content_bytes: bytes) -> list[Image.Image]:
    """Extracts embedded images from a .docx file as PIL Images."""
    images = []
    try:
        doc = docx.Document(io.BytesIO(content_bytes))
        for rel in doc.part.rels.values():
            if "image" in rel.target_ref:
                img_bytes = rel.target_part.blob
                with Image.open(io.BytesIO(img_bytes)) as img:
                    images.append(img.convert("RGB"))
    except Exception as e:
        logger.error("Failed to extract embedded images from DOCX: %s", e)
    return images


def _render_pdf_pages_to_images(content_bytes: bytes) -> list[Image.Image]:
    """Renders PDF pages to PIL Images for OCR fallback."""
    images = []
    try:
        with pymupdf.open(stream=io.BytesIO(content_bytes), filetype="pdf") as doc:
            for page in doc:
                pix = page.get_pixmap(dpi=150)
                with Image.open(io.BytesIO(pix.tobytes("png"))) as img:
                    images.append(img.convert("RGB"))
    except Exception as e:
        logger.error("Failed to render PDF pages to images: %s", e)
    return images


def _run_rapidocr_on_images(images: list[Image.Image]) -> str:
    """Runs offline RapidOCR across a list of PIL Images and releases image handles."""
    if not images:
        return ""

    ocr_engine = _get_ocr_engine()
    if ocr_engine is None:
        for img in images:
            img.close()
        return ""

    logger.info("Running RapidOCR across %d image page(s)...", len(images))
    extracted_pages_text = []

    for idx, img in enumerate(images, start=1):
        logger.info("RapidOCR processing page %d/%d...", idx, len(images))
        try:
            img_np = np.array(img.convert("RGB"))
            result, _ = ocr_engine(img_np)
            if result:
                extracted_lines = [line[1] for line in result]
                extracted_pages_text.append("\n".join(extracted_lines))
        except Exception as e:
            logger.error("RapidOCR failed on page %d: %s", idx, e)
        finally:
            img.close()

    return "\n\n".join(page for page in extracted_pages_text if page)


def _extract_docx_text(content_bytes: bytes) -> str:
    """Extracts paragraph and table text from a .docx file, deduplicating merged cells."""
    doc = docx.Document(io.BytesIO(content_bytes))
    parts = [para.text.strip() for para in doc.paragraphs if para.text.strip()]

    for table in doc.tables:
        for row in table.rows:
            row_cells = []
            seen_tc = set()
            for cell in row.cells:
                if cell._tc in seen_tc:
                    continue
                seen_tc.add(cell._tc)
                cell_text = cell.text.strip()
                if cell_text:
                    row_cells.append(cell_text)
            if row_cells:
                parts.append(" | ".join(row_cells))

    return "\n".join(parts)


def tool_read_attachment(context: dict, model_manager=None) -> dict:
    """
    Reads incoming attachments and populates context['extracted_docs'] and context['working_text'].
    Uses fast digital extraction first and falls back to offline RapidOCR when needed.
    """
    logger.info("Executing tool: read_attachment")

    attachments = context.get("incoming_attachments", [])
    if not attachments:
        logger.warning("No attachments found to read; leaving context unchanged.")
        return context

    extracted_docs = []
    extracted_texts = []

    os.makedirs(settings.INCOMING_DIR, exist_ok=True)
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for idx, att in enumerate(attachments, start=1):
        raw_name = att.get("filename", "unknown_file")
        filename = os.path.basename(str(raw_name)) or "unknown_file"
        content_bytes = att.get("content")

        if not content_bytes:
            logger.warning("Attachment '%s' has no content bytes; skipping.", filename)
            continue

        # Save a local archive copy inside INCOMING_DIR without batch collisions
        local_name = f"{batch_timestamp}_{idx:02d}_{filename}" if len(attachments) > 1 else f"{batch_timestamp}_{filename}"
        local_path = os.path.join(settings.INCOMING_DIR, local_name)
        try:
            with open(local_path, "wb") as f:
                f.write(content_bytes)
            logger.info("Saved incoming attachment locally to %s", local_path)
        except Exception as e:
            logger.error("Failed to save incoming attachment '%s': %s", filename, e)

        file_ext = os.path.splitext(filename)[1].lstrip(".").lower()
        logger.info("Extracting text from '%s'...", filename)

        text = ""
        try:
            if file_ext in TEXT_EXTENSIONS:
                text = content_bytes.decode("utf-8-sig", errors="ignore")

            elif file_ext in IMAGE_EXTENSIONS:
                logger.info("Image detected ('%s'); running RapidOCR...", filename)
                with Image.open(io.BytesIO(content_bytes)) as img:
                    text = _run_rapidocr_on_images([img.convert("RGB")])

            elif file_ext == "pdf":
                with pymupdf.open(stream=io.BytesIO(content_bytes), filetype="pdf") as doc:
                    text = "\n".join(page.get_text() for page in doc)

                if not text.strip():
                    logger.info("PDF '%s' has no text layer; rendering pages for RapidOCR...", filename)
                    images = _render_pdf_pages_to_images(content_bytes)
                    text = _run_rapidocr_on_images(images)

            elif file_ext == "docx":
                text = _extract_docx_text(content_bytes)

                if not text.strip():
                    logger.info("DOCX '%s' has no digital text; extracting embedded images for RapidOCR...", filename)
                    images = _extract_images_from_docx(content_bytes)
                    text = _run_rapidocr_on_images(images)

            elif file_ext == "doc":
                logger.warning("Legacy .doc format ('%s') is not supported; convert to .docx or .pdf.", filename)
                continue

            else:
                logger.warning("Unsupported file type '.%s' for '%s'; skipping.", file_ext or "none", filename)
                continue

        except Exception as e:
            logger.error("Failed to read '%s': %s", filename, e)
            continue

        clean_text = text.strip()
        if clean_text:
            extracted_docs.append({"filename": filename, "text": clean_text})
            extracted_texts.append(
                f"--- START ATTACHMENT: {filename} ---\n"
                f"{clean_text}\n"
                f"--- END ATTACHMENT: {filename} ---"
            )
            logger.info("Extracted %d words from '%s'.", len(clean_text.split()), filename)
        else:
            logger.warning("Extracted text from '%s' was empty.", filename)

    if extracted_docs:
        context["extracted_docs"] = extracted_docs
        context["working_text"] = "\n\n".join(extracted_texts)
        logger.info("Loaded %d document(s) into context.", len(extracted_docs))
    else:
        logger.warning("Failed to extract text from the provided attachments.")

    return context