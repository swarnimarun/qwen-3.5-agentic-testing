#!/usr/bin/env python3
"""Interactive CLI client for server.py."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with the local Qwen server.")
    parser.add_argument(
        "--server-url",
        type=str,
        default="http://127.0.0.1:8000",
        help="Base URL of the server (default: http://127.0.0.1:8000).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3-gguf-local",
        help="Model id to send in chat completion requests.",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        help="Reuse an existing session id. If omitted, a new one is generated.",
    )
    parser.add_argument(
        "--system",
        type=str,
        help="Optional system prompt for new sessions.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="One-shot prompt and exit.",
    )
    parser.add_argument(
        "--tools",
        action="store_true",
        help="Request tool usage for this chat (server must allow tools).",
    )
    parser.add_argument(
        "--enabled-tools",
        type=str,
        default="",
        help="Comma-separated subset of tools to allow (e.g. search,calculator).",
    )
    parser.add_argument(
        "--show-tools",
        action="store_true",
        help="Print tool call traces returned by the server.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        help="Override temperature for requests.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        help="Override top_p for requests.",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        help="Override repeat_penalty for requests.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        help="Override max_tokens for requests.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds (default: 120).",
    )
    return parser.parse_args()


def post_json(base_url: str, path: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    endpoint = urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    request = Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="ignore")
            return json.loads(raw) if raw else {}
    except HTTPError as exc:
        details = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code}: {details}") from exc
    except URLError as exc:
        raise RuntimeError(f"Connection error: {exc}") from exc


def reset_session(base_url: str, session_id: str, system: str | None, timeout: float) -> None:
    payload: dict[str, Any] = {}
    if system is not None:
        payload["system"] = system
    post_json(base_url, f"/v1/sessions/{session_id}/reset", payload, timeout)


def extract_text(response_payload: dict[str, Any]) -> str:
    choices = response_payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    message = choices[0].get("message", {})
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return str(content) if content is not None else ""


def print_tool_trace(response_payload: dict[str, Any]) -> None:
    trace = response_payload.get("tool_trace")
    if not isinstance(trace, list) or not trace:
        return

    print("tool-trace>")
    for step in trace:
        if not isinstance(step, dict):
            continue
        name = step.get("tool_name")
        arguments = step.get("arguments")
        output = step.get("output")
        print(f"  call: {name} {json.dumps(arguments, ensure_ascii=False)}")
        print(f"  out : {output}")


def build_payload(
    args: argparse.Namespace,
    session_id: str,
    user_text: str,
    include_system: bool,
    tools_enabled: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": args.model,
        "session_id": session_id,
        "input": user_text,
        "tools_enabled": tools_enabled,
    }

    enabled_tools = [name.strip() for name in args.enabled_tools.split(",") if name.strip()]
    if enabled_tools:
        payload["enabled_tools"] = enabled_tools

    if include_system and args.system:
        payload["system"] = args.system

    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.top_p is not None:
        payload["top_p"] = args.top_p
    if args.repeat_penalty is not None:
        payload["repeat_penalty"] = args.repeat_penalty
    if args.max_tokens is not None:
        payload["max_tokens"] = args.max_tokens

    return payload


def chat_once(
    args: argparse.Namespace,
    session_id: str,
    prompt: str,
    include_system: bool,
    tools_enabled: bool,
) -> dict[str, Any]:
    payload = build_payload(args, session_id, prompt, include_system, tools_enabled)
    return post_json(args.server_url, "/v1/chat/completions", payload, args.timeout)


def interactive_chat(args: argparse.Namespace) -> int:
    session_id = args.session_id or f"sess-{uuid.uuid4().hex[:12]}"
    tools_enabled = bool(args.tools)
    include_system_next = True

    print(f"Server: {args.server_url}")
    print(f"Session: {session_id}")
    print(f"Tools requested: {tools_enabled}")
    print("Commands: /help, /reset, /session <id>, /tools on|off, /exit")

    while True:
        try:
            user_text = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return 0

        if not user_text:
            continue

        if user_text.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("bye")
            return 0

        if user_text.lower() == "/help":
            print("Commands: /help, /reset, /session <id>, /tools on|off, /exit")
            continue

        if user_text.lower() == "/reset":
            try:
                reset_session(args.server_url, session_id, args.system, args.timeout)
            except RuntimeError as exc:
                print(f"error> {exc}")
            else:
                print("session reset")
                include_system_next = False
            continue

        if user_text.lower().startswith("/session "):
            new_id = user_text.split(maxsplit=1)[1].strip()
            if not new_id:
                print("error> provide a non-empty session id")
                continue
            session_id = new_id
            include_system_next = True
            print(f"session switched: {session_id}")
            continue

        if user_text.lower().startswith("/tools "):
            value = user_text.split(maxsplit=1)[1].strip().lower()
            if value not in {"on", "off"}:
                print("error> use /tools on or /tools off")
                continue
            tools_enabled = value == "on"
            print(f"tools requested: {tools_enabled}")
            continue

        try:
            response_payload = chat_once(
                args=args,
                session_id=session_id,
                prompt=user_text,
                include_system=include_system_next,
                tools_enabled=tools_enabled,
            )
            include_system_next = False
        except RuntimeError as exc:
            print(f"error> {exc}")
            continue

        assistant_text = extract_text(response_payload)
        print(f"assistant> {assistant_text}")
        if args.show_tools:
            print_tool_trace(response_payload)

    return 0


def main() -> int:
    args = parse_args()

    session_id = args.session_id or f"sess-{uuid.uuid4().hex[:12]}"

    if args.prompt:
        try:
            response_payload = chat_once(
                args=args,
                session_id=session_id,
                prompt=args.prompt,
                include_system=True,
                tools_enabled=bool(args.tools),
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        print(extract_text(response_payload))
        if args.show_tools:
            print_tool_trace(response_payload)
        return 0

    return interactive_chat(args)


if __name__ == "__main__":
    raise SystemExit(main())
