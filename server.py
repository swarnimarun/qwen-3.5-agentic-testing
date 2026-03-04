#!/usr/bin/env python3
"""Local OpenAI-compatible-ish chat server for Qwen3 GGUF with optional built-in tools."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, quote_plus, urlparse
from urllib.request import Request, urlopen

DEFAULT_HF_REPO = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_HF_FILE = "Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_MODEL_PATH = Path("models") / DEFAULT_HF_FILE
TOOL_PROMPT_MARKER = "[TOOL_MODE]"


@dataclass
class SamplingParams:
    temperature: float
    top_p: float
    repeat_penalty: float
    max_tokens: int


@dataclass
class SessionState:
    messages: list[dict[str, str]]
    created_at: float
    updated_at: float


class ToolExecutor:
    def __init__(self, enabled_tools: set[str], timeout_seconds: float = 8.0) -> None:
        self.enabled_tools = enabled_tools
        self.timeout_seconds = timeout_seconds

    def is_enabled(self, name: str) -> bool:
        return name in self.enabled_tools

    def available_specs(self) -> list[str]:
        specs: list[str] = []
        if "search" in self.enabled_tools:
            specs.append("search(query: string)")
        if "calculator" in self.enabled_tools:
            specs.append("calculator(a: number, b: number, op: add|sub|mul|div)")
        return specs

    def run(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "search":
            return self._search(arguments)
        if name == "calculator":
            return self._calculator(arguments)
        return f"Tool '{name}' is not supported."

    def _search(self, arguments: dict[str, Any]) -> str:
        query = str(arguments.get("query", "")).strip()
        if not query:
            return "search requires a non-empty 'query'."

        candidate_queries = self._candidate_search_queries(query)
        country = self._extract_country_from_population_query(query)
        if country:
            population_answer = self._lookup_country_population(country)
            if population_answer:
                return population_answer
            candidate_queries.extend(
                [
                    f"population of {country}",
                    f"{country} population",
                ]
            )

        # Preserve order while de-duplicating.
        deduped_candidates: list[str] = []
        seen: set[str] = set()
        for q in candidate_queries:
            key = q.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped_candidates.append(q.strip())

        first_error: str | None = None
        for candidate in deduped_candidates:
            try:
                ddg_result = self._search_duckduckgo(candidate)
            except Exception as exc:
                if first_error is None:
                    first_error = str(exc)
            else:
                if ddg_result:
                    return ddg_result

            wiki_fallback = self._search_wikipedia_summary(candidate)
            if wiki_fallback:
                return wiki_fallback

        # Final fallback: try country title directly on Wikipedia.
        if country:
            wiki_country = self._search_wikipedia_summary(country)
            if wiki_country:
                return wiki_country

        if first_error:
            return f"search failed: {first_error}"
        return "No useful search result found."

    def _candidate_search_queries(self, query: str) -> list[str]:
        normalized = re.sub(r"[^\w\s\-']", " ", query)
        normalized = " ".join(normalized.split()).strip()

        candidates = [query]
        if normalized and normalized.lower() != query.lower():
            candidates.append(normalized)

        cleaned = normalized.lower()
        for prefix in (
            "what is ",
            "what s ",
            "whats ",
            "tell me ",
            "can you ",
            "could you ",
            "please ",
        ):
            if cleaned.startswith(prefix):
                stripped = normalized[len(prefix) :].strip()
                if stripped:
                    candidates.append(stripped)
                break
        return candidates

    def _extract_country_from_population_query(self, query: str) -> str | None:
        lowered = query.lower()
        match = re.search(r"\bpopulation(?:\s+of|\s+in)\s+([a-zA-Z][a-zA-Z .'\-]+)", lowered)
        if not match:
            return None
        country = match.group(1).strip(" .?!,;:")
        for suffix in (" today", " now", " currently", " right now"):
            if country.endswith(suffix):
                country = country[: -len(suffix)].strip()
        if not country:
            return None
        return " ".join(part.capitalize() for part in country.split())

    def _search_duckduckgo(self, query: str) -> str | None:
        payload = self._fetch_json_any(
            "https://api.duckduckgo.com/?"
            f"q={quote_plus(query)}&format=json&no_html=1&skip_disambig=1"
        )
        if not isinstance(payload, dict):
            return None

        answer = str(payload.get("Answer", "")).strip()
        if answer:
            return answer

        abstract = str(payload.get("AbstractText", "")).strip()
        if abstract:
            return abstract

        related = payload.get("RelatedTopics", [])
        for item in related:
            if isinstance(item, dict) and isinstance(item.get("Text"), str):
                text = item["Text"].strip()
                if text:
                    return text
            if isinstance(item, dict) and isinstance(item.get("Topics"), list):
                for sub in item["Topics"]:
                    if isinstance(sub, dict) and isinstance(sub.get("Text"), str):
                        text = sub["Text"].strip()
                        if text:
                            return text
        return None

    def _lookup_country_population(self, country: str) -> str | None:
        urls = [
            f"https://restcountries.com/v3.1/name/{quote(country)}?fullText=true",
            f"https://restcountries.com/v3.1/name/{quote(country)}",
        ]
        for url in urls:
            try:
                payload = self._fetch_json_any(url)
            except Exception:
                continue
            if not isinstance(payload, list) or not payload:
                continue
            item = payload[0] if isinstance(payload[0], dict) else None
            if not isinstance(item, dict):
                continue
            population = item.get("population")
            name_data = item.get("name", {})
            if isinstance(name_data, dict):
                country_name = str(name_data.get("common") or country).strip()
            else:
                country_name = country
            if isinstance(population, int):
                return f"{country_name} has a population of {population:,}."
        return None

    def _fetch_json_any(self, url: str) -> Any:
        request = Request(
            url,
            headers={
                "User-Agent": "qwen3-local-tools/1.0",
                "Accept": "application/json",
            },
        )
        with urlopen(request, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8", errors="ignore"))

    def _search_wikipedia_summary(self, query: str) -> str | None:
        search_url = (
            "https://en.wikipedia.org/w/api.php?"
            f"action=opensearch&search={quote_plus(query)}&limit=1&namespace=0&format=json"
        )
        request = Request(
            search_url,
            headers={
                "User-Agent": "qwen3-local-tools/1.0",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            return None

        if not isinstance(payload, list) or len(payload) < 2:
            return None
        titles = payload[1]
        if not isinstance(titles, list) or not titles:
            return None
        first_title = str(titles[0]).strip()
        if not first_title:
            return None

        summary_url = (
            "https://en.wikipedia.org/api/rest_v1/page/summary/"
            f"{quote(first_title.replace(' ', '_'))}"
        )
        summary_request = Request(
            summary_url,
            headers={
                "User-Agent": "qwen3-local-tools/1.0",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(summary_request, timeout=self.timeout_seconds) as resp:
                summary_payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            return None

        if not isinstance(summary_payload, dict):
            return None
        extract = str(summary_payload.get("extract", "")).strip()
        if extract:
            return extract
        description = str(summary_payload.get("description", "")).strip()
        if description:
            return description
        return None

    def _coerce_number(self, value: Any) -> float:
        if isinstance(value, bool):
            raise ValueError("booleans are not valid numbers")
        if isinstance(value, (int, float)):
            number = float(value)
        elif isinstance(value, str):
            cleaned = value.strip().replace(",", "").replace("_", "")
            number = float(cleaned)
        else:
            raise ValueError("unsupported numeric type")

        if not math.isfinite(number):
            raise ValueError("number must be finite")
        return number

    def _calculator(self, arguments: dict[str, Any]) -> str:
        try:
            a = self._coerce_number(arguments.get("a"))
            b = self._coerce_number(arguments.get("b"))
        except (TypeError, ValueError):
            return "calculator requires numeric 'a' and 'b'."

        op = str(arguments.get("op", "")).strip().lower()
        if op == "add":
            value = a + b
        elif op == "sub":
            value = a - b
        elif op == "mul":
            value = a * b
        elif op == "div":
            if b == 0:
                return "division by zero"
            value = a / b
        else:
            return "calculator 'op' must be one of: add, sub, mul, div."

        if value.is_integer():
            return str(int(value))
        return str(value)


class AppState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.model_path = resolve_model_path(args)
        self.llm = init_llm(self.model_path, args)
        self.llm_lock = threading.Lock()
        self.sessions: dict[str, SessionState] = {}
        self.sessions_lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self.args.model_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local Qwen3 GGUF model through OpenAI-like chat endpoints."
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind (default: 8000).",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="qwen3-gguf-local",
        help="Model id returned from /v1/models and chat responses.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Path to a local GGUF model file "
            f"(default: {DEFAULT_MODEL_PATH}). If missing, can auto-download from Hugging Face."
        ),
    )
    parser.add_argument(
        "--hf-repo",
        type=str,
        default=DEFAULT_HF_REPO,
        help=f"Hugging Face repo id for downloading GGUF model (default: {DEFAULT_HF_REPO}).",
    )
    parser.add_argument(
        "--hf-file",
        type=str,
        help=(
            "GGUF filename in --hf-repo. "
            f"If omitted, uses --model basename (default basename: {DEFAULT_HF_FILE})."
        ),
    )
    parser.add_argument(
        "--hf-token-env",
        type=str,
        default="HF_TOKEN",
        help="Env var name containing HF token for private/gated repos (default: HF_TOKEN).",
    )
    parser.add_argument(
        "--no-auto-download",
        action="store_true",
        help="Disable auto-download fallback when local model file is missing.",
    )
    parser.add_argument(
        "--system",
        type=str,
        default="You are a helpful assistant.",
        help="Default system prompt.",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=8192,
        help="Context window size (default: 8192).",
    )
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Number of layers on GPU; -1 offloads all supported layers (default: -1).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="CPU threads for inference (default: number of cores).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1024,
        help="Default max tokens per assistant response (default: 1024).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Default sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Default nucleus sampling top_p (default: 0.9).",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.1,
        help="Default repeat penalty (default: 1.1).",
    )
    parser.add_argument(
        "--max-history-messages",
        type=int,
        default=24,
        help="Number of non-system messages kept per session (default: 24).",
    )
    parser.add_argument(
        "--enable-tools",
        action="store_true",
        help="Enable built-in tools for tool-calling loops.",
    )
    parser.add_argument(
        "--tools",
        type=str,
        default="search,calculator",
        help="Comma-separated list of allowed tools (default: search,calculator).",
    )
    parser.add_argument(
        "--max-tool-rounds",
        type=int,
        default=4,
        help="Max consecutive tool calls before forcing completion (default: 4).",
    )
    parser.add_argument(
        "--tool-timeout",
        type=float,
        default=8.0,
        help="Timeout in seconds for tool network calls (default: 8.0).",
    )
    parser.add_argument(
        "--max-tool-output-chars",
        type=int,
        default=1200,
        help="Max characters of tool output fed back to the model (default: 1200).",
    )
    return parser.parse_args()


def download_from_hf(repo_id: str, filename: str, hf_token_env: str, local_dir: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface-hub is not installed. Install it with: uv pip install huggingface-hub"
        ) from exc

    token = os.getenv(hf_token_env)
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        token=token,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


def resolve_model_path(args: argparse.Namespace) -> Path:
    path = args.model.expanduser().resolve() if args.model else None
    if path and path.exists():
        return path

    hf_file = args.hf_file or (path.name if path else None)
    can_download = bool(args.hf_repo and hf_file)
    if can_download and not args.no_auto_download:
        if path and not path.exists():
            print(f"Model not found at {path}. Downloading {hf_file} from {args.hf_repo}...")
            download_dir = path.parent
        else:
            download_dir = Path("models").resolve()

        return download_from_hf(
            repo_id=args.hf_repo,
            filename=hf_file,
            hf_token_env=args.hf_token_env,
            local_dir=download_dir,
        ).resolve()

    if path and not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")

    raise ValueError(
        "Provide an existing --model path, or set --hf-repo and --hf-file "
        "(or use --model with --hf-repo so --hf-file defaults to --model basename)."
    )


def init_llm(model_path: Path, args: argparse.Namespace) -> Any:
    try:
        from llama_cpp import Llama
    except ImportError as exc:
        raise RuntimeError(
            "llama-cpp-python is not installed. Install it with Metal on macOS:\n"
            'CMAKE_ARGS="-DGGML_METAL=ON -DLLAVA_BUILD=OFF" '
            'uv pip install --upgrade --force-reinstall '
            '"llama-cpp-python @ '
            'git+https://github.com/abetlen/llama-cpp-python.git@refs/pull/2132/head"'
        ) from exc

    return Llama(
        model_path=str(model_path),
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_threads=args.threads,
        verbose=False,
    )


def normalize_messages(raw: Any) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    if not isinstance(raw, list):
        return result

    for item in raw:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user"))
        content = item.get("content", "")
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
            content = "\n".join(parts)
        if content is None:
            content = ""
        result.append({"role": role, "content": str(content)})
    return result


def split_system_and_non_system(
    messages: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    systems: list[dict[str, str]] = []
    others: list[dict[str, str]] = []
    for message in messages:
        if message.get("role") == "system":
            systems.append(message)
        else:
            others.append(message)
    return systems, others


def replace_leading_system_messages(
    messages: list[dict[str, str]],
    new_system_messages: list[dict[str, str]],
) -> list[dict[str, str]]:
    idx = 0
    while idx < len(messages) and messages[idx].get("role") == "system":
        idx += 1
    return list(new_system_messages) + messages[idx:]


def ensure_system_prefix(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    systems, others = split_system_and_non_system(messages)
    if not systems:
        return others

    merged_parts = [msg.get("content", "").strip() for msg in systems if msg.get("content", "").strip()]
    merged = "\n\n".join(merged_parts)
    return [{"role": "system", "content": merged}] + others


def infer_required_tools_for_query(query: str, enabled_tools: set[str]) -> list[str]:
    text = query.strip().lower()
    if not text:
        return []

    required: list[str] = []

    if "search" in enabled_tools:
        search_markers = (
            "search",
            "look up",
            "lookup",
            "find",
            "population",
            "latest",
            "current",
            "today",
            "news",
            "price",
            "weather",
            "who is",
            "what is the",
            "when did",
            "where is",
        )
        if any(marker in text for marker in search_markers):
            required.append("search")

    if "calculator" in enabled_tools:
        calc_markers = (
            "calculate",
            "sum",
            "add",
            "subtract",
            "minus",
            "plus",
            "multiply",
            "multiplied",
            "times",
            "divide",
            "divided",
            "percentage",
            "%",
            "ratio",
        )
        has_digit = any(ch.isdigit() for ch in text)
        if has_digit or any(marker in text for marker in calc_markers):
            required.append("calculator")

    # For mixed factual+math queries, enforce search before calculator.
    if "search" in required and "calculator" in required:
        return ["search", "calculator"]
    return required


def build_tool_prompt(available_specs: list[str], required_tool_order: list[str]) -> str:
    rendered_specs = "\n".join(f"- {spec}" for spec in available_specs)
    required_line = ""
    if required_tool_order:
        required_line = (
            "\nMANDATORY FOR THIS USER REQUEST:\n"
            f"- Required tool order: {' -> '.join(required_tool_order)}\n"
            "- You MUST call the required tool(s) before giving a final answer."
        )
    return (
        f"{TOOL_PROMPT_MARKER}\n"
        "You can call tools using JSON.\n"
        "When you need a tool, reply with ONLY one JSON object exactly in this form:\n"
        '{"tool_name": "name", "arguments": {"key": "value"}}\n'
        "After you receive a tool output as JSON like {\"output\": \"...\"}, "
        "you may call another tool or provide the final answer in normal text.\n"
        "MANDATORY TOOL POLICY:\n"
        "- If the question asks to search, look up facts, or retrieve external information, call search first.\n"
        "- If the question requires arithmetic or numeric computation, call calculator.\n"
        "- If both are needed, call search first, then calculator.\n"
        "- Do not skip required tools and do not answer from memory for required-tool queries.\n"
        "Available tools:\n"
        f"{rendered_specs}"
        f"{required_line}"
    )


def maybe_add_tool_prompt(messages: list[dict[str, str]], prompt: str) -> list[dict[str, str]]:
    if messages and messages[0].get("role") == "system":
        first_content = messages[0].get("content", "")
        if TOOL_PROMPT_MARKER in first_content:
            return list(messages)
        merged = f"{first_content.rstrip()}\n\n{prompt}" if first_content.strip() else prompt
        updated = list(messages)
        updated[0] = {"role": "system", "content": merged}
        return updated

    return [{"role": "system", "content": prompt}] + list(messages)


def strip_tool_prompt_from_system_content(content: str) -> str:
    marker_index = content.find(TOOL_PROMPT_MARKER)
    if marker_index == -1:
        return content.strip()
    return content[:marker_index].strip()


def trim_history(messages: list[dict[str, str]], max_non_system: int) -> list[dict[str, str]]:
    if max_non_system <= 0:
        return messages

    prefix_count = 0
    while prefix_count < len(messages) and messages[prefix_count].get("role") == "system":
        prefix_count += 1

    prefix = messages[:prefix_count]
    tail = messages[prefix_count:]
    if len(tail) <= max_non_system:
        return messages
    return prefix + tail[-max_non_system:]


def generate_reply(
    llm: Any,
    llm_lock: threading.Lock,
    messages: list[dict[str, str]],
    sampling: SamplingParams,
) -> tuple[str, dict[str, int]]:
    with llm_lock:
        response = llm.create_chat_completion(
            messages=messages,
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            repeat_penalty=sampling.repeat_penalty,
            max_tokens=sampling.max_tokens,
        )

    content = response["choices"][0]["message"].get("content") or ""
    usage = response.get("usage", {}) if isinstance(response, dict) else {}

    normalized_usage: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(key)
        if isinstance(value, int):
            normalized_usage[key] = value
    return content.strip(), normalized_usage


def accumulate_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for key, value in usage.items():
        if isinstance(value, int):
            total[key] = total.get(key, 0) + value


def parse_tool_call(text: str) -> tuple[str, dict[str, Any]] | None:
    stripped = text.strip()
    if not stripped:
        return None

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(stripped[idx:])
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        tool_name = obj.get("tool_name")
        arguments = obj.get("arguments", {})
        if isinstance(tool_name, str) and isinstance(arguments, dict):
            return tool_name.strip(), arguments
    return None


def _preview_text(value: str, limit: int = 240) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def log_tool_usage(
    session_id: str | None,
    tool_name: str,
    arguments: dict[str, Any],
    output: str,
    duration_ms: float,
    status: str,
) -> None:
    record = {
        "event": "tool_usage",
        "session_id": session_id,
        "tool_name": tool_name,
        "arguments": arguments,
        "output_preview": _preview_text(output),
        "duration_ms": round(duration_ms, 2),
        "status": status,
        "timestamp": int(time.time()),
    }
    print(json.dumps(record, ensure_ascii=False))


def clip_tool_output_for_model(output: str, max_chars: int) -> str:
    if max_chars <= 0:
        return output
    if len(output) <= max_chars:
        return output
    clipped = output[:max_chars].rstrip()
    return f"{clipped} ... [truncated]"


NUMBER_TOKEN_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\b")


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.split())


def _parse_number_token(token: str) -> float | None:
    cleaned = token.replace(",", "").replace("_", "").strip()
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if not math.isfinite(value):
        return None
    return value


def _best_population_number(text: str) -> str | None:
    total_match = re.search(
        r"total of\s+(\d{1,3}(?:,\d{3})+|\d+)\s+inhabitants",
        text,
        flags=re.IGNORECASE,
    )
    if total_match:
        return total_match.group(1)

    best_token: str | None = None
    best_value = -1.0
    for token in NUMBER_TOKEN_RE.findall(text):
        value = _parse_number_token(token)
        if value is None:
            continue
        if value >= 100000 and value > best_value:
            best_value = value
            best_token = token
    return best_token


def _first_sentence(text: str, max_chars: int = 280) -> str:
    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return ""
    for sep in (". ", "! ", "? "):
        idx = cleaned.find(sep)
        if idx != -1:
            sentence = cleaned[: idx + 1].strip()
            if sentence:
                return sentence[:max_chars]
    return cleaned[:max_chars]


def compose_tool_based_answer(user_query: str, tool_name: str, tool_output: str) -> str:
    output = tool_output.strip()
    query = user_query.strip().lower()

    if not output:
        return "I could not get a usable tool result."
    if output.startswith("search failed:"):
        return "I could not complete the search request right now. Please try again."
    if output == "No useful search result found.":
        return "I couldn't find a reliable search result for that query. Please rephrase and try again."

    if tool_name == "calculator":
        return f"The result is {output}."

    if tool_name == "search":
        if "population" in query:
            population = _best_population_number(output)
            if population:
                as_of_match = re.search(r"\bAs of ([^,]+),", output, flags=re.IGNORECASE)
                if as_of_match:
                    as_of = as_of_match.group(1).strip()
                    return f"The population is about {population} (as of {as_of})."
                return f"The population is about {population}."

        first_sentence = _first_sentence(output)
        if first_sentence:
            return first_sentence
        return output[:280]

    return _first_sentence(output) or output[:280]


def run_assistant_with_tools(
    state: AppState,
    messages: list[dict[str, str]],
    sampling: SamplingParams,
    tools_enabled: bool,
    tool_executor: ToolExecutor,
    session_id: str | None = None,
    latest_user_content: str = "",
) -> tuple[str, list[dict[str, str]], list[dict[str, Any]], dict[str, int]]:
    work_messages = list(messages)
    tool_trace: list[dict[str, Any]] = []
    total_usage: dict[str, int] = {}
    last_tool_name: str | None = None
    last_tool_output: str | None = None

    rounds = state.args.max_tool_rounds if tools_enabled else 0
    for _ in range(rounds + 1):
        try:
            assistant_text, usage = generate_reply(state.llm, state.llm_lock, work_messages, sampling)
        except Exception as exc:
            if last_tool_output is not None:
                fallback = compose_tool_based_answer(
                    user_query=latest_user_content,
                    tool_name=last_tool_name or "",
                    tool_output=last_tool_output,
                )
                work_messages.append({"role": "assistant", "content": fallback})
                return fallback, work_messages, tool_trace, total_usage
            raise exc
        accumulate_usage(total_usage, usage)

        if not tools_enabled:
            work_messages.append({"role": "assistant", "content": assistant_text})
            return assistant_text, work_messages, tool_trace, total_usage

        parsed = parse_tool_call(assistant_text)
        if not parsed:
            work_messages.append({"role": "assistant", "content": assistant_text})
            return assistant_text, work_messages, tool_trace, total_usage

        tool_name, arguments = parsed
        started = time.time()
        if not tool_executor.is_enabled(tool_name):
            output = (
                f"Tool '{tool_name}' is not enabled. "
                f"Enabled tools: {sorted(tool_executor.enabled_tools)}"
            )
            status = "tool_not_enabled"
        else:
            output = tool_executor.run(tool_name, arguments)
            status = "ok"
        last_tool_name = tool_name
        last_tool_output = output
        duration_ms = (time.time() - started) * 1000.0
        log_tool_usage(
            session_id=session_id,
            tool_name=tool_name,
            arguments=arguments,
            output=output,
            duration_ms=duration_ms,
            status=status,
        )

        tool_trace.append(
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "output": output,
            }
        )

        work_messages.append({"role": "assistant", "content": assistant_text})
        model_visible_output = clip_tool_output_for_model(output, state.args.max_tool_output_chars)
        work_messages.append(
            {"role": "user", "content": json.dumps({"output": model_visible_output}, ensure_ascii=False)}
        )

    final_text = "I reached the max tool-call rounds. Please ask me to continue if needed."
    work_messages.append({"role": "assistant", "content": final_text})
    return final_text, work_messages, tool_trace, total_usage


def build_decode_error_fallback(
    error_text: str,
    latest_user_content: str,
    tools_enabled: bool,
    required_tool_order: list[str],
    tool_executor: ToolExecutor,
    session_id: str | None,
) -> tuple[str, list[dict[str, Any]]]:
    tool_trace: list[dict[str, Any]] = []
    if (
        "llama_decode returned -1" in error_text
        and tools_enabled
        and required_tool_order
        and required_tool_order[0] == "search"
        and tool_executor.is_enabled("search")
        and latest_user_content.strip()
    ):
        started = time.time()
        output = tool_executor.run("search", {"query": latest_user_content.strip()})
        duration_ms = (time.time() - started) * 1000.0
        log_tool_usage(
            session_id=session_id,
            tool_name="search",
            arguments={"query": latest_user_content.strip()},
            output=output,
            duration_ms=duration_ms,
            status="decode_error_fallback",
        )
        tool_trace.append(
            {
                "tool_name": "search",
                "arguments": {"query": latest_user_content.strip()},
                "output": output,
            }
        )
        return (compose_tool_based_answer(latest_user_content, "search", output), tool_trace)

    if "llama_decode returned -1" in error_text:
        return (
            "I could not complete model generation for this turn. Please retry.",
            tool_trace,
        )
    return (f"I hit an internal error: {error_text}", tool_trace)


def get_or_create_session(state: AppState, session_id: str, system_prompt: str) -> SessionState:
    now = time.time()
    with state.sessions_lock:
        existing = state.sessions.get(session_id)
        if existing is not None:
            existing.updated_at = now
            return existing

        base_messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        created = SessionState(messages=base_messages, created_at=now, updated_at=now)
        state.sessions[session_id] = created
        return created


def reset_session(state: AppState, session_id: str, system_prompt: str | None = None) -> bool:
    with state.sessions_lock:
        if session_id not in state.sessions:
            return False
        prompt = system_prompt if system_prompt is not None else state.args.system
        messages = [{"role": "system", "content": prompt}] if prompt else []
        now = time.time()
        state.sessions[session_id] = SessionState(messages=messages, created_at=now, updated_at=now)
        return True


def handle_chat_completion(state: AppState, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    now = int(time.time())
    request_messages = normalize_messages(payload.get("messages"))
    session_id_raw = payload.get("session_id")
    session_id = str(session_id_raw).strip() if session_id_raw is not None else ""

    request_system = payload.get("system")
    system_prompt = str(request_system) if isinstance(request_system, str) else state.args.system

    if session_id:
        session = get_or_create_session(state, session_id, system_prompt)
        base_messages = list(session.messages)
    else:
        base_messages = request_messages
        if not any(msg.get("role") == "system" for msg in base_messages) and system_prompt:
            base_messages = [{"role": "system", "content": system_prompt}] + base_messages

    input_text = payload.get("input")
    if isinstance(input_text, str) and input_text.strip():
        base_messages = list(base_messages) + [{"role": "user", "content": input_text.strip()}]
    elif request_messages:
        if session_id:
            incoming_system, incoming_non_system = split_system_and_non_system(request_messages)
            if incoming_system:
                # Treat explicit system messages in session mode as a session-level system update.
                base_messages = replace_leading_system_messages(base_messages, incoming_system)
            base_messages = list(base_messages) + incoming_non_system
        else:
            base_messages = request_messages
            if not any(msg.get("role") == "system" for msg in base_messages) and system_prompt:
                base_messages = [{"role": "system", "content": system_prompt}] + base_messages
    else:
        return 400, {"error": {"message": "Provide either 'input' or 'messages'.", "type": "invalid_request_error"}}

    # llama-cpp expects all system messages to be at the beginning.
    base_messages = ensure_system_prefix(base_messages)

    sampling = SamplingParams(
        temperature=float(payload.get("temperature", state.args.temperature)),
        top_p=float(payload.get("top_p", state.args.top_p)),
        repeat_penalty=float(payload.get("repeat_penalty", state.args.repeat_penalty)),
        max_tokens=int(payload.get("max_tokens", state.args.max_tokens)),
    )

    allowed_tools = {name.strip() for name in state.args.tools.split(",") if name.strip()}
    requested_tools = payload.get("enabled_tools")
    if isinstance(requested_tools, list):
        requested_set = {str(name).strip() for name in requested_tools if str(name).strip()}
        allowed_tools &= requested_set

    request_tools_enabled = payload.get("tools_enabled")
    if isinstance(request_tools_enabled, bool):
        tools_enabled = state.args.enable_tools and request_tools_enabled
    else:
        tools_enabled = state.args.enable_tools

    tool_executor = ToolExecutor(enabled_tools=allowed_tools, timeout_seconds=state.args.tool_timeout)

    model_messages = list(base_messages)
    latest_user_content = ""
    required_tool_order: list[str] = []
    if tools_enabled and tool_executor.available_specs():
        for msg in reversed(model_messages):
            if msg.get("role") == "user":
                latest_user_content = msg.get("content", "")
                break
        required_tool_order = infer_required_tools_for_query(
            latest_user_content,
            tool_executor.enabled_tools,
        )
        model_messages = maybe_add_tool_prompt(
            model_messages,
            build_tool_prompt(tool_executor.available_specs(), required_tool_order),
        )
    else:
        tools_enabled = False

    try:
        assistant_text, updated_messages, tool_trace, usage = run_assistant_with_tools(
            state=state,
            messages=model_messages,
            sampling=sampling,
            tools_enabled=tools_enabled,
            tool_executor=tool_executor,
            session_id=session_id or None,
            latest_user_content=latest_user_content,
        )
    except Exception as exc:
        assistant_text, tool_trace = build_decode_error_fallback(
            error_text=str(exc),
            latest_user_content=latest_user_content,
            tools_enabled=tools_enabled,
            required_tool_order=required_tool_order,
            tool_executor=tool_executor,
            session_id=session_id or None,
        )
        updated_messages = list(model_messages) + [{"role": "assistant", "content": assistant_text}]
        usage = {}

    # Remove tool instruction prompt from persisted context if it was inserted for this request.
    persisted_messages: list[dict[str, str]] = []
    for message in updated_messages:
        if message.get("role") != "system":
            persisted_messages.append(message)
            continue
        cleaned_system = strip_tool_prompt_from_system_content(message.get("content", ""))
        if not cleaned_system:
            continue
        persisted_messages.append({"role": "system", "content": cleaned_system})

    if session_id:
        with state.sessions_lock:
            session = state.sessions.get(session_id)
            if session is None:
                now_ts = time.time()
                state.sessions[session_id] = SessionState(
                    messages=trim_history(persisted_messages, state.args.max_history_messages),
                    created_at=now_ts,
                    updated_at=now_ts,
                )
            else:
                session.messages = trim_history(persisted_messages, state.args.max_history_messages)
                session.updated_at = time.time()

    response_payload: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": now,
        "model": payload.get("model") or state.model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": assistant_text},
                "finish_reason": "stop",
            }
        ],
        "usage": usage,
        "session_id": session_id or None,
        "tool_trace": tool_trace,
        "tools_available": sorted(tool_executor.enabled_tools),
    }
    return 200, response_payload


class ChatHandler(BaseHTTPRequestHandler):
    server: "QwenHTTPServer"

    def do_GET(self) -> None:
        try:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, {"status": "ok", "model": self.server.state.model_name})
                return

            if parsed.path == "/v1/models":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": self.server.state.model_name,
                                "object": "model",
                                "created": 0,
                                "owned_by": "local",
                            }
                        ],
                    },
                )
                return

            if parsed.path == "/v1/sessions":
                query = parse_qs(parsed.query)
                include_stats = query.get("stats", ["0"])[0] == "1"
                with self.server.state.sessions_lock:
                    ids = list(self.server.state.sessions.keys())
                    if include_stats:
                        data = [
                            {
                                "session_id": sid,
                                "message_count": len(self.server.state.sessions[sid].messages),
                                "updated_at": self.server.state.sessions[sid].updated_at,
                            }
                            for sid in ids
                        ]
                    else:
                        data = ids
                self._send_json(200, {"sessions": data})
                return

            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})

    def do_POST(self) -> None:
        try:
            parsed = urlparse(self.path)
            payload = self._read_json_body()

            if parsed.path in {"/v1/chat/completions", "/chat/completions"}:
                status, response_payload = handle_chat_completion(self.server.state, payload)
                self._send_json(status, response_payload)
                return

            parts = [part for part in parsed.path.split("/") if part]
            if len(parts) == 4 and parts[:2] == ["v1", "sessions"] and parts[3] == "reset":
                session_id = parts[2]
                system_prompt = payload.get("system") if isinstance(payload, dict) else None
                found = reset_session(self.server.state, session_id, system_prompt)
                if not found:
                    self._send_json(
                        404,
                        {"error": {"message": f"Unknown session_id: {session_id}", "type": "invalid_request_error"}},
                    )
                    return
                self._send_json(200, {"ok": True, "session_id": session_id})
                return

            self._send_json(404, {"error": {"message": "Not found", "type": "invalid_request_error"}})
        except ValueError as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc), "type": "server_error"}})

    def log_message(self, fmt: str, *args: Any) -> None:
        # Keep concise, single-line server logs.
        print(f"[{self.log_date_time_string()}] {self.address_string()} {fmt % args}")

    def _read_json_body(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return {}
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        raw = self.rfile.read(length)
        if not raw:
            return {}
        try:
            data = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object.")
        return data

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class QwenHTTPServer(ThreadingHTTPServer):
    def __init__(self, server_address: tuple[str, int], state: AppState) -> None:
        super().__init__(server_address, ChatHandler)
        self.state = state


def main() -> int:
    args = parse_args()
    try:
        state = AppState(args)
    except Exception as exc:
        print(f"error: {exc}")
        return 1

    server = QwenHTTPServer((args.host, args.port), state)
    print(f"Serving {state.model_name} on http://{args.host}:{args.port}")
    print(f"Model path: {state.model_path}")
    print(f"Tools enabled: {args.enable_tools}; allowed tools: {args.tools}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
