# main.py
"""
Minimal CLI & interactive test runner for the headless D.O.G.S. core engine.
Supports:
  - Preflight checks (--check, --list-tools) without loading GGUF weights
  - Single-shot task execution (--subject, --body / --body-file, --files, --chain)
  - Interactive REPL mode keeping models warm in RAM across test tasks
"""

import os
import sys
import json
import time
import shlex
import argparse
import logging

# ==========================================
# 0. ABSOLUTE PATH RESOLUTION
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import settings
from core.model_manager import model_manager
from core.pipeline import process_task, VALID_TOOL_LIST


def print_status():
    """Prints resolved paths, model availability, and loaded tools (no model load)."""
    llm_exists = os.path.isfile(settings.MODEL_PATH)
    bge_exists = os.path.isfile(settings.BGE_MODEL_PATH)

    print("\n=== D.O.G.S. Core Status ===")
    print(f"Base dir       : {settings.BASE_DIR}")
    print(f"Main LLM       : {settings.ACTIVE_MODEL} ({'OK' if llm_exists else 'MISSING'})")
    print(f"  Path         : {settings.MODEL_PATH}")
    print(f"  n_ctx/threads: {settings.LLM_CONTEXT_WINDOW} / {settings.LLM_THREADS} (gpu_layers={settings.LLM_GPU_LAYERS})")
    print(f"Embedder       : {settings.ACTIVE_BGE_MODEL} ({'OK' if bge_exists else 'MISSING'})")
    print(f"  Path         : {settings.BGE_MODEL_PATH}")
    print(f"  n_ctx/threads: {settings.BGE_CONTEXT_WINDOW} / {settings.BGE_THREADS} (gpu_layers={settings.BGE_GPU_LAYERS})")
    print(f"ChromaDB dir   : {settings.RAGDB_DIR}")
    print(f"Incoming dir   : {settings.INCOMING_DIR}")
    print(f"Outgoing dir   : {settings.OUTGOING_DIR}")
    print(f"Models loaded  : {'Yes' if model_manager.is_loaded else 'No'}")
    print(f"Tools ({len(VALID_TOOL_LIST)})      : {', '.join(VALID_TOOL_LIST) if VALID_TOOL_LIST else 'None'}")
    print("============================\n")


def _format_attachments(attachments: list[dict]) -> list[dict]:
    """Converts binary attachment entries into display/JSON-safe metadata."""
    formatted = []
    for att in attachments:
        filename = att.get("filename", "unknown")
        content = att.get("content", b"")
        formatted.append({
            "filename": filename,
            "size_bytes": len(content),
            "saved_path": os.path.join(settings.OUTGOING_DIR, filename),
        })
    return formatted


def _print_result(result: dict, elapsed: float, as_json: bool = False):
    """Displays task output either as clean terminal text or structured JSON."""
    attachments_meta = _format_attachments(result.get("attachments", []))

    if as_json:
        payload = {
            "tool_chain": result.get("tool_chain", []),
            "elapsed_seconds": round(elapsed, 2),
            "reply_text": result.get("reply_text", ""),
            "attachments": attachments_meta,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    chain = result.get("tool_chain", [])
    chain_label = " -> ".join(chain) if chain else "direct_inquiry (no tools)"

    print("\n" + "=" * 60)
    print(f"Tool chain : {chain_label}")
    print(f"Elapsed    : {elapsed:.2f}s")
    print("=" * 60)
    print(result.get("reply_text", "").strip())

    if attachments_meta:
        print("\n--- Generated Attachments ---")
        for item in attachments_meta:
            print(f"- {item['filename']} ({item['size_bytes']} bytes) -> {item['saved_path']}")
    print("=" * 60 + "\n")


def _parse_file_paths(raw_input: str) -> list[str]:
    """Parses space-separated or quoted file paths safely across OSes."""
    if not raw_input.strip():
        return []
    tokens = shlex.split(raw_input, posix=(os.name != "nt"))
    return [tok.strip().strip("\"'") for tok in tokens if tok.strip().strip("\"'")]


def _read_multiline_body() -> str:
    """Reads multi-line body text until the user enters 'END' on its own line."""
    print("Enter body lines (type END on its own line when finished):")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def run_single_task(
    subject: str,
    body: str,
    files: list[str] | None,
    override_chain: list[str] | None,
    as_json: bool = False,
):
    """Executes one headless task through core.pipeline.process_task()."""
    start = time.perf_counter()
    result = process_task(
        subject=subject,
        body=body,
        attachments=files or None,
        override_chain=override_chain,
    )
    elapsed = time.perf_counter() - start
    _print_result(result, elapsed, as_json=as_json)


def run_interactive():
    """Interactive REPL that keeps models resident in memory across tasks."""
    print("D.O.G.S. Core Interactive Test Runner")
    print("Commands: /status  /tools  /quit")
    print("Loading local models into memory...\n")

    try:
        model_manager.ensure_loaded()
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        while True:
            try:
                subject = input("Subject: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            cmd = subject.lower()
            if cmd in {"/quit", "/exit", "quit", "exit"}:
                break
            if cmd == "/status":
                print_status()
                continue
            if cmd == "/tools":
                print("Loaded tools:", ", ".join(VALID_TOOL_LIST) if VALID_TOOL_LIST else "None")
                continue

            body = input("Body (leave blank for multi-line): ").strip()
            if not body:
                body = _read_multiline_body()

            raw_files = input("Files (optional, quote paths with spaces): ").strip()
            files = _parse_file_paths(raw_files)

            raw_chain = input("Override chain (optional, space-separated; blank = auto Plan->Verify): ").strip()
            override_chain = raw_chain.split() if raw_chain else None

            if not subject and not body and not files:
                print("Empty task skipped.\n")
                continue

            try:
                run_single_task(
                    subject=subject or "Untitled Task",
                    body=body,
                    files=files,
                    override_chain=override_chain,
                    as_json=False,
                )
            except Exception as e:
                logging.error("Task failed: %s", e, exc_info=True)
    finally:
        model_manager.unload_models()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="D.O.G.S. headless core CLI & interactive test runner."
    )
    parser.add_argument("--subject", default="", help="Task subject / short directive.")

    body_group = parser.add_mutually_exclusive_group()
    body_group.add_argument("--body", default=None, help="Task body / prompt text.")
    body_group.add_argument("--body-file", default=None, help="Path to a UTF-8 text file containing the body.")

    parser.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="One or more local attachment file paths.",
    )
    parser.add_argument(
        "--chain",
        nargs="+",
        default=None,
        help="Optional explicit tool chain bypassing Planner/Verifier (e.g. --chain read_attachment summarize).",
    )
    parser.add_argument("--json", action="store_true", help="Output result metadata and reply as JSON.")
    parser.add_argument("--quiet", action="store_true", help="Show only warnings and errors in logs.")
    parser.add_argument("--check", action="store_true", help="Verify paths, models, and tools without loading weights.")
    parser.add_argument("--list-tools", action="store_true", help="Print registered tools and exit.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    log_level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stderr,  # Keeps stdout clean for --json output
    )

    if args.list_tools:
        print("\n".join(VALID_TOOL_LIST) if VALID_TOOL_LIST else "No tools loaded.")
        return

    if args.check:
        print_status()
        return

    has_cli_task = any([args.subject, args.body is not None, args.body_file, args.files, args.chain])

    if not has_cli_task:
        run_interactive()
        return

    body = args.body or ""
    if args.body_file:
        if not os.path.isfile(args.body_file):
            print(f"Error: --body-file not found: {args.body_file}", file=sys.stderr)
            sys.exit(1)
        with open(args.body_file, "r", encoding="utf-8") as f:
            body = f.read()

    try:
        run_single_task(
            subject=args.subject or "Untitled Task",
            body=body,
            files=args.files,
            override_chain=args.chain,
            as_json=args.json,
        )
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        model_manager.unload_models()


if __name__ == "__main__":
    main()