# core/pipeline.py
"""
Core stateless execution pipeline for D.O.G.S.
Supports two primary execution modes over a shared context dictionary:
  1. Direct Model Inquiry (zero-tool prompt execution via native-token chunking)
  2. Verified Modular Tool-Chain Execution (Plan -> Verify -> Run -> Reactive Flush)
"""

import os
import re
import json
import importlib
import logging
from typing import Optional, Union

from config import settings
from core.model_manager import model_manager

logger = logging.getLogger(__name__)


# ==========================================
# 1. DYNAMIC TOOL REGISTRY LOADER
# ==========================================
def load_tools_dynamically():
    """Loads registered tools from tools/registry.json into a callable lookup table."""
    registry_path = os.path.join(settings.BASE_DIR, "tools", "registry.json")

    if not os.path.exists(registry_path):
        logger.warning("No registry.json found at %s.", registry_path)
        return "No tools available.", [], {}

    with open(registry_path, "r", encoding="utf-8") as f:
        tools = json.load(f)

    prompt_lines = ["Available Tools:"]
    valid_tool_list = []
    tool_registry = {}

    for tool in tools:
        t_name = tool["name"]
        module_name = f"tools.tool_{t_name}"
        try:
            tool_module = importlib.import_module(module_name)
            tool_function = getattr(tool_module, f"tool_{t_name}")
            tool_registry[t_name] = tool_function
            valid_tool_list.append(t_name)
            prompt_lines.append(f"- {t_name}: {tool['description']}")
        except Exception as e:
            logger.error("Failed to load tool '%s': %s", t_name, e)

    return "\n".join(prompt_lines) + "\n", valid_tool_list, tool_registry


AVAILABLE_TOOLS_PROMPT, VALID_TOOL_LIST, TOOL_REGISTRY = load_tools_dynamically()


# ==========================================
# 2. ATTACHMENT NORMALIZATION & ENVELOPE
# ==========================================
def load_attachments(attachments: Optional[Union[str, list]]) -> list[dict]:
    """
    Normalizes incoming attachments into a list of {"filename": str, "content": bytes}.
    Accepts:
      - None
      - A single local file path (str)
      - A list of local file paths (list[str])
      - A list of pre-loaded payload dicts ([{"filename": ..., "content": bytes}])
    """
    if not attachments:
        return []

    items = [attachments] if isinstance(attachments, str) else list(attachments)
    normalized = []

    for item in items:
        if isinstance(item, dict) and "filename" in item and "content" in item:
            normalized.append({
                "filename": os.path.basename(str(item["filename"])),
                "content": item["content"],
            })
        elif isinstance(item, str):
            path = item.strip()
            if not path:
                continue
            if os.path.isfile(path):
                try:
                    with open(path, "rb") as f:
                        content = f.read()
                    filename = os.path.basename(path)
                    normalized.append({"filename": filename, "content": content})
                    logger.info("Loaded attachment into memory: %s", filename)
                except Exception as e:
                    logger.error("Failed to read file '%s': %s", path, e)
            else:
                logger.warning("Attachment file not found: %s", path)

    return normalized


def extract_envelope(subject: str, body: str, attachment_names: str) -> str:
    """Builds a compact three-field routing envelope from the incoming task."""
    paragraphs = [p.strip() for p in body.split("\n") if p.strip()]
    first_paragraph = paragraphs[0] if paragraphs else "No body text."
    attachments_label = attachment_names if attachment_names else "None"

    return (
        f"SUBJECT: {subject or 'Untitled Task'}\n"
        f"ATTACHMENTS: {attachments_label}\n"
        f"FIRST PARAGRAPH: {first_paragraph}"
    )


# ==========================================
# 3. PLANNER & VERIFIER (TOOL ROUTING)
# ==========================================
def _parse_tool_list(raw_output: str) -> list[str]:
    """Parses comma- or newline-separated LLM tool lists safely, stripping bullets/numbers."""
    cleaned = raw_output.strip().lower().strip("[]()\"'.")
    if not cleaned or cleaned == "none":
        return []

    parsed = []
    for raw_part in re.split(r"[,\n]+", cleaned):
        part = re.sub(r"^[\d\.\-\*\s]+", "", raw_part).strip().strip("\"'`.")
        if part and part != "none":
            parsed.append(part)
    return parsed


def get_planner_tool_chain(envelope_text: str, available_tools_prompt: str, manager) -> list[str]:
    """Maps a compact task envelope to an ordered list of registered tool names."""
    system_prompt = f"""You are the Tool Planner for a local AI task assistant.
Read the task envelope (SUBJECT, ATTACHMENTS, FIRST PARAGRAPH) and output a comma-separated list of tools to execute.
If the user explicitly provides a PLAN:, map each step to the exact official tool names listed below:

{available_tools_prompt}

RULES:
- Never output read_attachment if ATTACHMENTS is None. If the user references a filename when ATTACHMENTS is None, use retrieve_db instead.
- Output ONLY the exact official tool names separated by commas. Do not explain, quote, or bracket them.
- If the request can be answered directly by the model without any tools, output: none
"""
    response = manager.llm.create_chat_completion(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": envelope_text},
        ],
        max_tokens=50,
        temperature=0.1,
    )
    return _parse_tool_list(response["choices"][0]["message"]["content"])


def verify_tool_chain(
    planned_chain: list[str],
    envelope_text: str,
    valid_tool_list: list[str],
    available_tools_prompt: str,
    manager,
    max_retries: int = 2,
) -> list[str]:
    """Validates planned tool names against the active registry with bounded self-correction."""
    current_chain = planned_chain

    for _ in range(max_retries):
        invalid_tools = [tool for tool in current_chain if tool not in valid_tool_list]
        if not invalid_tools:
            return list(dict.fromkeys(current_chain))

        verify_prompt = f"""You are the Tool Verifier for a local AI agent.
The Planner suggested this tool sequence: {', '.join(current_chain)}
However, these tools are INVALID: {', '.join(invalid_tools)}

{available_tools_prompt}

CRITICAL INSTRUCTIONS:
1. Map any invalid tool to the closest official name from the list above.
2. If an invalid tool has no official match, REMOVE it completely.
3. Keep valid tools in their original order.
4. DO NOT REPEAT TOOLS. Call each tool at most once.

OUTPUT FORMAT:
Output ONLY the corrected tool names separated by commas, or: none
"""
        response = manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": verify_prompt},
                {"role": "user", "content": envelope_text},
            ],
            max_tokens=50,
            temperature=0.1,
        )
        current_chain = _parse_tool_list(response["choices"][0]["message"]["content"])

    safe_chain = [tool for tool in current_chain if tool in valid_tool_list]
    return list(dict.fromkeys(safe_chain))


# ==========================================
# 4. NATIVE-TOKEN CONTINUOUS TRANSFORMATION
# ==========================================
def count_exact_tokens(text: str, manager) -> int:
    """Calculates exact token count using the active llama.cpp native tokenizer."""
    if not text:
        return 0
    try:
        tokens = manager.llm.tokenize(text.encode("utf-8", errors="ignore"))
        return len(tokens)
    except Exception as e:
        logger.warning("Native token count fallback triggered: %s", e)
        return len(text)


def split_text_by_exact_tokens(raw_text: str, max_chunk_tokens: int, manager) -> list[str]:
    """Splits text on multilingual sentence boundaries strictly bounded by native tokens."""
    sentences = re.split(r"(?<=[.!?\n。！？])", raw_text)
    chunks = []
    current_sentences = []
    current_tokens = 0

    for sentence in sentences:
        if not sentence.strip():
            continue
        sent_tokens = count_exact_tokens(sentence, manager)

        if sent_tokens > max_chunk_tokens:
            if current_sentences:
                chunks.append("".join(current_sentences))
                current_sentences = []
                current_tokens = 0

            raw_tokens = manager.llm.tokenize(sentence.encode("utf-8", errors="ignore"))
            for i in range(0, len(raw_tokens), max_chunk_tokens):
                token_slice = raw_tokens[i : i + max_chunk_tokens]
                slice_str = manager.llm.detokenize(token_slice).decode("utf-8", errors="ignore")
                chunks.append(slice_str)
            continue

        if current_tokens + sent_tokens > max_chunk_tokens and current_sentences:
            chunks.append("".join(current_sentences))
            current_sentences = [sentence]
            current_tokens = sent_tokens
        else:
            current_sentences.append(sentence)
            current_tokens += sent_tokens

    if current_sentences:
        chunks.append("".join(current_sentences))
    return chunks


def process_continuous_transformation(
    envelope_text: str,
    raw_text: str,
    subject: str,
    manager,
) -> str:
    """
    Executes direct model inquiry or post-tool text generation across arbitrary-length
    inputs using exact native-token budgets (25% input / 50% output / 10% sliding tail).
    """
    effective_text = raw_text.strip() or subject.strip()
    if not effective_text:
        return "No text content available to process."

    context_window = settings.LLM_CONTEXT_WINDOW
    input_chunk_token_limit = int(context_window * 0.25)
    target_max_response = int(context_window * 0.50)
    output_memory_token_lim = int(context_window * 0.10)

    chunks = split_text_by_exact_tokens(effective_text, input_chunk_token_limit, manager)
    if not chunks:
        return "No text content available to process."

    generated_outputs = []
    generated_memory_tail = ""
    system_base = getattr(settings, "BASE_SYSTEM_PROMPT", "You are a helpful local AI assistant.")

    for idx, chunk in enumerate(chunks):
        system_prompt = f"""{system_base}

USER INSTRUCTIONS & TASK ENVELOPE:
{envelope_text}

DIRECTIVE: Fulfill the instructions directly on the provided input section. Output ONLY the resulting response without meta-commentary."""

        if idx == 0:
            user_prompt = f"Subject: {subject}\n\n[INPUT SECTION (Part 1/{len(chunks)})]:\n{chunk}"
        else:
            user_prompt = (
                f"[PREVIOUS GENERATED OUTPUT TAIL (CONTINUITY CONTEXT)]:\n...{generated_memory_tail}\n\n"
                f"[NEXT INPUT SECTION (Part {idx + 1}/{len(chunks)})]:\n{chunk}\n\n"
                "CONTINUATION DIRECTIVE: Continue smoothly from where the previous output ended, "
                "preserving style, tone, and formatting."
            )

        full_prompt_text = system_prompt + "\n" + user_prompt
        exact_prompt_tokens = count_exact_tokens(full_prompt_text, manager)
        remaining_budget = max(context_window - exact_prompt_tokens - 100, 128)
        safe_max_tokens = min(target_max_response, remaining_budget)

        response = manager.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=safe_max_tokens,
            temperature=0.3,
        )

        current_output = response["choices"][0]["message"]["content"].strip()
        generated_outputs.append(current_output)

        output_tokens = manager.llm.tokenize(current_output.encode("utf-8", errors="ignore"))
        if len(output_tokens) > output_memory_token_lim:
            tail_tokens = output_tokens[-output_memory_token_lim:]
            generated_memory_tail = manager.llm.detokenize(tail_tokens).decode("utf-8", errors="ignore")
        else:
            generated_memory_tail = current_output

    return "\n\n".join(generated_outputs)


# ==========================================
# 5. MASTER HEADLESS TASK ENTRY POINT
# ==========================================
def process_task(
    subject: str,
    body: str,
    attachments: Optional[Union[str, list]] = None,
    override_chain: Optional[list[str]] = None,
) -> dict:
    """
    Headless execution contract for any UI, CLI, web service, or email adapter.
    Returns:
        {
            "reply_text": str,
            "attachments": list[{"filename": str, "content": bytes}],
            "tool_chain": list[str],
        }
    """
    model_manager.ensure_loaded()

    # 1. Normalize attachments & build compact routing envelope
    incoming_attachments = load_attachments(attachments)
    attachment_names_str = ", ".join(att["filename"] for att in incoming_attachments) or "None"
    envelope = extract_envelope(subject, body, attachment_names_str)
    logger.info("Task envelope extracted:\n%s", envelope)

    # 2. Resolve tool chain (explicit override vs. Plan -> Verify)
    if override_chain is not None:
        normalized_override = [t.strip().lower() for t in override_chain if t.strip()]
        unknown = [t for t in normalized_override if t not in TOOL_REGISTRY]
        if unknown:
            logger.warning("Ignoring unknown tool(s) in override_chain: %s", unknown)
        verified_chain = list(dict.fromkeys(t for t in normalized_override if t in TOOL_REGISTRY))
        logger.info("Direct override chain active (bypassing planner): %s", verified_chain)
    else:
        planned_chain = get_planner_tool_chain(envelope, AVAILABLE_TOOLS_PROMPT, model_manager)
        logger.info("Planned tool chain: %s", planned_chain)
        verified_chain = verify_tool_chain(
            planned_chain,
            envelope,
            VALID_TOOL_LIST,
            AVAILABLE_TOOLS_PROMPT,
            model_manager,
        )
        # Deterministic guard: never run read_attachment when no files are attached
        if not incoming_attachments and "read_attachment" in verified_chain:
            logger.info("Dropping 'read_attachment' because no incoming attachments are present.")
            verified_chain = [t for t in verified_chain if t != "read_attachment"]
        logger.info("Verified tool chain: %s", verified_chain)

    # 3. Initialize shared stateless task context
    context = {
        "subject": subject,
        "envelope": envelope,
        "body": body,
        "working_text": body if body.strip() else subject,
        "incoming_attachments": incoming_attachments,
        "extracted_docs": [],
        "outgoing_attachments": [],
        "final_reply_text": "",
        "pending_attachment": False,
    }

    # 4. Execute verified tool chain (if any)
    if verified_chain:
        logger.info("Executing tool chain: %s", verified_chain)
        for step_idx, tool_name in enumerate(verified_chain, start=1):
            if tool_name in TOOL_REGISTRY:
                logger.info("Step %d/%d -> %s", step_idx, len(verified_chain), tool_name)
                context = TOOL_REGISTRY[tool_name](context, model_manager)

                # Reactive Flush 1: Mid-chain deferred attachment creation
                if (
                    context.get("pending_attachment")
                    and context.get("final_reply_text")
                    and "create_attachment" in TOOL_REGISTRY
                ):
                    logger.info("Mid-chain content ready; flushing deferred 'create_attachment'.")
                    context = TOOL_REGISTRY["create_attachment"](context, model_manager)

    # 5. Direct Model Inquiry or Post-Tool Generation
    if not context["final_reply_text"]:
        logger.info("Running continuous transformation (direct inquiry / post-tool generation)...")
        context["final_reply_text"] = process_continuous_transformation(
            envelope_text=context["envelope"],
            raw_text=context["working_text"],
            subject=subject,
            manager=model_manager,
        )

    # Reactive Flush 2: Post-generation deferred attachment creation
    if context.get("pending_attachment") and "create_attachment" in TOOL_REGISTRY:
        logger.info("Post-generation content ready; flushing deferred 'create_attachment'.")
        context = TOOL_REGISTRY["create_attachment"](context, model_manager)

    return {
        "reply_text": context["final_reply_text"],
        "attachments": context["outgoing_attachments"],
        "tool_chain": verified_chain,
    }