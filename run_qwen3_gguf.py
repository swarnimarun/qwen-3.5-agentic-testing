#!/usr/bin/env python3
"""Run a local Qwen3 GGUF model with llama-cpp-python."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

DEFAULT_HF_REPO = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_HF_FILE = "Qwen3.5-9B-Q4_K_M.gguf"
DEFAULT_MODEL_PATH = Path("models") / DEFAULT_HF_FILE


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a Qwen3 GGUF model (including Q4 quantized variants) with llama-cpp-python."
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Path to a local GGUF model file "
            f"(default: {DEFAULT_MODEL_PATH}). If missing, script can auto-download from Hugging Face."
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
        help="System prompt.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        help="Run a single prompt and exit.",
    )
    parser.add_argument(
        "--n-ctx",
        type=int,
        default=81920,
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
        help="Max tokens to generate per response (default: 1024).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (default: 0.7).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Nucleus sampling top_p (default: 0.9).",
    )
    parser.add_argument(
        "--repeat-penalty",
        type=float,
        default=1.1,
        help="Repeat penalty (default: 1.1).",
    )
    return parser.parse_args()


def download_from_hf(
    repo_id: str,
    filename: str,
    hf_token_env: str,
    local_dir: Path,
) -> Path:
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
            print(
                f"Model not found at {path}. Downloading {hf_file} from {args.hf_repo}...",
                file=sys.stderr,
            )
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


def generate_reply(llm: Any, messages: list[dict[str, str]], args: argparse.Namespace) -> str:
    response = llm.create_chat_completion(
        messages=messages,
        temperature=args.temperature,
        top_p=args.top_p,
        repeat_penalty=args.repeat_penalty,
        max_tokens=args.max_tokens,
    )
    content = response["choices"][0]["message"]["content"]
    return (content or "").strip()


def run_repl(llm: Any, args: argparse.Namespace) -> None:
    base_messages = [{"role": "system", "content": args.system}] if args.system else []
    messages = list(base_messages)
    print("Interactive mode. Commands: /reset, /exit")

    while True:
        try:
            user_input = input("user> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            return

        if not user_input:
            continue
        if user_input.lower() in {"/exit", "exit", "quit", "/quit"}:
            print("bye")
            return
        if user_input.lower() == "/reset":
            messages = list(base_messages)
            print("history reset")
            continue

        messages.append({"role": "user", "content": user_input})
        answer = generate_reply(llm, messages, args)
        print(f"assistant> {answer}")
        messages.append({"role": "assistant", "content": answer})


def main() -> int:
    args = parse_args()

    try:
        model_path = resolve_model_path(args)
        llm = init_llm(model_path, args)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.prompt:
        messages = [{"role": "system", "content": args.system}] if args.system else []
        messages.append({"role": "user", "content": args.prompt})
        answer = generate_reply(llm, messages, args)
        print(answer)
        return 0

    run_repl(llm, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
