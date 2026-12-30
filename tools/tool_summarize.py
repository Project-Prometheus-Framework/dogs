# tools/tool_summarize.py
"""
Context-safe iterative Map-Reduce summarization tool for D.O.G.S.
Uses llama.cpp's native tokenizer to summarize documents that exceed
LLM_CONTEXT_WINDOW while carrying user prompt directives (e.g., translation,
bullet formatting, or tone constraints) across every map and reduce pass.
"""

import re
import logging

from config import settings
from tools.tool_read_attachment import tool_read_attachment

logger = logging.getLogger(__name__)

MAX_REDUCE_ITERATIONS = 5


# ==========================================
# 1. NATIVE TOKENIZER HELPER FUNCTIONS
# ==========================================
def count_exact_tokens(text: str, model_manager) -> int:
    """Calculates exact token count using the active LLM's native tokenizer (multilingual-safe)."""
    if not text:
        return 0
    try:
        tokens = model_manager.llm.tokenize(text.encode("utf-8", errors="ignore"))
        return len(tokens)
    except Exception as e:
        logger.warning("Native token count fallback triggered: %s", e)
        return len(text)


def truncate_to_tokens(text: str, max_tokens: int, model_manager) -> str:
    """Safely truncates text to at most max_tokens using the native tokenizer."""
    try:
        tokens = model_manager.llm.tokenize(text.encode("utf-8", errors="ignore"))
        if len(tokens) <= max_tokens:
            return text
        return model_manager.llm.detokenize(tokens[:max_tokens]).decode("utf-8", errors="ignore")
    except Exception:
        return text[: max_tokens * 3]


def smart_chunk_text_by_tokens(
    text: str,
    max_chunk_tokens: int,
    model_manager,
    overlap_tokens: int = 150,
) -> list[str]:
    """
    Splits text into chunks strictly bounded by exact native token counts.
    Respects multilingual sentence boundaries (ASCII, CJK punctuation, newlines)
    and applies token-sliced sliding overlap between adjacent chunks.
    """
    effective_overlap = min(overlap_tokens, max(max_chunk_tokens // 4, 32))
    sentences = re.split(r"(?<=[.!?\n。！？])", text)

    chunks = []
    current_sentences = []
    current_tokens = 0

    for sentence in sentences:
        if not sentence.strip():
            continue

        sent_tokens = count_exact_tokens(sentence, model_manager)

        # Edge case: single sentence exceeds chunk budget
        if sent_tokens > max_chunk_tokens:
            if current_sentences:
                chunks.append("".join(current_sentences))
                current_sentences = []
                current_tokens = 0

            raw_tokens = model_manager.llm.tokenize(sentence.encode("utf-8", errors="ignore"))
            step = max(max_chunk_tokens - effective_overlap, 100)

            for i in range(0, len(raw_tokens), step):
                token_slice = raw_tokens[i : i + max_chunk_tokens]
                slice_str = model_manager.llm.detokenize(token_slice).decode("utf-8", errors="ignore")
                if slice_str.strip():
                    chunks.append(slice_str)
            continue

        # Standard sentence accumulation with sliding token overlap
        if current_tokens + sent_tokens > max_chunk_tokens and current_sentences:
            chunk_str = "".join(current_sentences)
            chunks.append(chunk_str)

            chunk_tokens = model_manager.llm.tokenize(chunk_str.encode("utf-8", errors="ignore"))
            if len(chunk_tokens) > effective_overlap:
                tail_tokens = chunk_tokens[-effective_overlap:]
                overlap_str = model_manager.llm.detokenize(tail_tokens).decode("utf-8", errors="ignore")
                current_sentences = [overlap_str, sentence]
                current_tokens = count_exact_tokens(overlap_str, model_manager) + sent_tokens
            else:
                current_sentences = [sentence]
                current_tokens = sent_tokens
        else:
            current_sentences.append(sentence)
            current_tokens += sent_tokens

    if current_sentences:
        chunks.append("".join(current_sentences))

    return chunks


# ==========================================
# 2. DOCUMENT SUMMARIZATION ENGINE
# ==========================================
def summarize_single_document(doc_title: str, doc_text: str, envelope: str, model_manager) -> str:
    """
    Summarizes a single document using exact native-token budgets and bounded
    iterative Map-Reduce passes so inputs far larger than n_ctx never overflow.
    """
    context_window = settings.LLM_CONTEXT_WINDOW
    system_base = getattr(settings, "BASE_SYSTEM_PROMPT", "You are a helpful local AI assistant.")

    # Proportional token budgets derived dynamically from LLM_CONTEXT_WINDOW
    max_input_limit = int(context_window * 0.45)
    chunk_size_limit = int(context_window * 0.25)

    def summarize_raw_chunk(chunk_text: str) -> str:
        system_prompt = f"""{system_base}

You are summarizing a section of '{doc_title}'.
Strictly follow all user instructions in the task envelope (including any requested output language, tone, or format):
{envelope}

Extract the key points accurately from this section. Output ONLY the section summary without greetings or meta-commentary."""

        user_prompt = f"DOCUMENT SECTION ({doc_title}):\n{chunk_text}"
        exact_prompt_tokens = count_exact_tokens(system_prompt + "\n" + user_prompt, model_manager)
        remaining_budget = max(context_window - exact_prompt_tokens - 100, 128)
        safe_max_tokens = min(1024, remaining_budget)

        response = model_manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max_tokens,
            temperature=0.2,
        )
        return response["choices"][0]["message"]["content"].strip()

    def summarize_combined_chunks(combined_text: str) -> str:
        system_prompt = f"""{system_base}

Synthesize the provided material for '{doc_title}' into ONE clear, cohesive final summary.
Strictly follow all user instructions in the task envelope (including any requested output language, length, or format):
{envelope}

Output ONLY the final summary without salutations, sign-offs, or meta-commentary."""

        user_prompt = f"SOURCE CONTENT FOR {doc_title}:\n{combined_text}"
        exact_prompt_tokens = count_exact_tokens(system_prompt + "\n" + user_prompt, model_manager)
        remaining_budget = max(context_window - exact_prompt_tokens - 100, 128)
        safe_max_tokens = min(1500, remaining_budget)

        response = model_manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max_tokens,
            temperature=0.3,
        )
        return response["choices"][0]["message"]["content"].strip()

    current_text = doc_text
    iteration = 1

    # Bounded Map-Reduce loop: shrink oversized inputs until safely within max_input_limit
    while count_exact_tokens(current_text, model_manager) > max_input_limit:
        prev_token_count = count_exact_tokens(current_text, model_manager)

        if iteration > MAX_REDUCE_ITERATIONS:
            logger.warning(
                "Reached max map-reduce iterations (%d) for '%s'; clamping input to %d tokens for final synthesis.",
                MAX_REDUCE_ITERATIONS,
                doc_title,
                max_input_limit,
            )
            current_text = truncate_to_tokens(current_text, max_input_limit, model_manager)
            break

        logger.info(
            "'%s' token count (%d) exceeds limit (%d); running Map-Reduce pass %d...",
            doc_title,
            prev_token_count,
            max_input_limit,
            iteration,
        )

        chunks = smart_chunk_text_by_tokens(
            current_text,
            max_chunk_tokens=chunk_size_limit,
            model_manager=model_manager,
        )

        chunk_summaries = []
        for idx, chunk in enumerate(chunks, start=1):
            logger.info("Summarizing chunk %d/%d of '%s'...", idx, len(chunks), doc_title)
            chunk_summaries.append(summarize_raw_chunk(chunk))

        reduced_text = "\n\n".join(chunk_summaries)
        new_token_count = count_exact_tokens(reduced_text, model_manager)

        # Stagnation guard: prevent infinite loops if a small model fails to compress text
        if new_token_count >= int(prev_token_count * 0.90):
            logger.warning(
                "Compression stalled for '%s' (%d -> %d tokens); clamping for final synthesis.",
                doc_title,
                prev_token_count,
                new_token_count,
            )
            current_text = truncate_to_tokens(reduced_text, max_input_limit, model_manager)
            break

        current_text = reduced_text
        iteration += 1

    return summarize_combined_chunks(current_text)


# ==========================================
# 3. MAIN TOOL ENTRY POINT
# ==========================================
def tool_summarize(context: dict, model_manager) -> dict:
    """
    Summarizes attached documents individually (doc-by-doc), or falls back
    to summarizing context['working_text'] when no attachments are present.
    """
    logger.info("Executing tool: summarize")

    envelope = context.get("envelope", "No specific instructions provided.")
    extracted_docs = context.get("extracted_docs", [])

    # Dynamic fallback: extract attachments automatically if read_attachment was skipped
    if not extracted_docs and context.get("incoming_attachments"):
        logger.info("Attachments present but unread; triggering read_attachment automatically.")
        context = tool_read_attachment(context, model_manager)
        extracted_docs = context.get("extracted_docs", [])

    summaries_output = []

    if extracted_docs:
        logger.info("Summarizing %d document(s) individually...", len(extracted_docs))
        for doc in extracted_docs:
            filename = doc["filename"]
            logger.info("Processing document: %s", filename)
            doc_summary = summarize_single_document(filename, doc["text"], envelope, model_manager)
            summaries_output.append(f"### Summary: `{filename}`\n\n{doc_summary}")
    else:
        working_text = context.get("working_text", "").strip()
        if not working_text:
            logger.warning("No text found in context to summarize.")
            return context

        logger.info("No extracted documents found; summarizing prompt text...")
        text_summary = summarize_single_document("Provided Text", working_text, envelope, model_manager)
        summaries_output.append(f"### Summary\n\n{text_summary}")

    separator = "\n\n" + ("-" * 40) + "\n\n"
    context["final_reply_text"] = separator.join(summaries_output)
    logger.info("Summarization complete.")

    return context