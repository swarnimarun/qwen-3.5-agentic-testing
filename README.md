# Qwen3.5-9B GGUF on macOS with uv + llama-cpp-python

This repo contains:
- `setup_macos_uv.sh`: creates a local `uv` environment and installs `llama-cpp-python` with Qwen3.5 support from PR #2132 + Metal.
- `run_qwen3_gguf.py`: runs a local GGUF model (including Q4 quantized files) in one-shot or interactive chat mode.
- `server.py`: runs a local OpenAI-style chat server with session context and optional built-in tools (`search`, `calculator`).
- `chat.py`: terminal chat client for `server.py`.
- Default model config is pre-set to:
  - Repo: `unsloth/Qwen3.5-9B-GGUF`
  - File: `Qwen3.5-9B-Q4_K_M.gguf`
  - Local path: `./models/Qwen3.5-9B-Q4_K_M.gguf`

## 1) Prerequisites (macOS)

Install Apple build tools (required to build `llama-cpp-python`):

```bash
xcode-select --install
```

Install `uv` if needed:

```bash
brew install uv
```

## 2) Create local env and install deps

From this directory:

```bash
chmod +x setup_macos_uv.sh
./setup_macos_uv.sh
```

This setup intentionally tracks `llama-cpp-python` PR #2132 (Qwen3.5 support fix):

```text
llama-cpp-python @ git+https://github.com/abetlen/llama-cpp-python.git@refs/pull/2132/head
```

Build flags used by default:

```text
CMAKE_ARGS="-DGGML_METAL=ON -DLLAVA_BUILD=OFF"
```

If you previously exported `UV_NO_BUILD_ISOLATION=1`, unset it unless you need it:

```bash
unset UV_NO_BUILD_ISOLATION
```

## 3) Run (uses default model path/repo/file)

```bash
source .venv/bin/activate
uv run python run_qwen3_gguf.py
```

One-shot prompt:

```bash
uv run python run_qwen3_gguf.py \
  --prompt "Explain attention in one paragraph."
```

## 4) Auto-download from Hugging Face if local model is missing

If `./models/Qwen3.5-9B-Q4_K_M.gguf` is missing, the script downloads it automatically from `unsloth/Qwen3.5-9B-GGUF`.

You can still override any value:

```bash
uv run python run_qwen3_gguf.py \
  --model ./models/qwen3-9b-q4.gguf \
  --hf-repo <repo-id> \
  --hf-file <file.gguf>
```

You can omit `--hf-file`; it will default to the basename of `--model`:

```bash
uv run python run_qwen3_gguf.py \
  --model ./models/<file.gguf> \
  --hf-repo <repo-id>
```

For private or gated repos:

```bash
export HF_TOKEN=your_token_here
```

Disable this fallback behavior with:

```bash
--no-auto-download
```

## Useful performance flags

Example:

```bash
uv run python run_qwen3_gguf.py \
  --model ./models/Qwen3.5-9B-Q4_K_M.gguf \
  --n-gpu-layers -1 \
  --n-ctx 8192 \
  --threads 8
```

## 5) Run as a local chat server (`server.py`)

Start server (tools enabled):

```bash
uv run python server.py \
  --enable-tools \
  --tools search,calculator \
  --n-ctx 8192
```

Then run the CLI chat client:

```bash
uv run python chat.py --tools --show-tools
```

One-shot client prompt:

```bash
uv run python chat.py \
  --tools \
  --show-tools \
  --prompt "What is the population of France?"
```

### Chat commands (`chat.py`)

- `/help` show commands
- `/reset` reset current server session
- `/session <id>` switch to another session id
- `/tools on|off` toggle requesting tool use
- `/exit` quit

### Server endpoints (`server.py`)

- `POST /v1/chat/completions` chat completions with optional `session_id`
- `GET /v1/models` list local model
- `GET /health` health check
- `GET /v1/sessions` list session ids
- `POST /v1/sessions/<session_id>/reset` reset one session

## 6) Tool behavior

When tools are enabled:

- The server injects a tool policy into the system prompt.
- For search-like/factual queries, it enforces `search`.
- For arithmetic queries, it enforces `calculator`.
- For mixed queries, it enforces `search -> calculator`.

Search tool fallback order:

1. Country-population lookup (`restcountries`) for population-style queries
2. DuckDuckGo instant answer API
3. Wikipedia summary API

Tool usage logs are printed by `server.py` as JSON lines:

```json
{"event":"tool_usage","session_id":"sess-...","tool_name":"search","arguments":{"query":"population of France"},"output_preview":"France has a population of ...","duration_ms":123.4,"status":"ok","timestamp":1772590000}
```

## 7) Decode-failure handling and troubleshooting

`llama_decode returned -1` can happen after a successful tool call because the final assistant generation is a separate decode pass.

Current behavior:

- Server returns HTTP `200` with a safe fallback answer when possible (instead of failing the entire request).
- For tool-backed factual queries, fallback answers are synthesized from tool output.

Recommended settings for stability:

```bash
uv run python server.py \
  --enable-tools \
  --tools search,calculator \
  --n-ctx 8192 \
  --max-tool-output-chars 1200
```

If decode issues continue, lower `--n-ctx` further (for example `4096`).

## 8) Tests

Run tool/server behavior tests:

```bash
python -m unittest -v tests/test_tools.py
```
