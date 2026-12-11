# mcp-agent-tts

General local text-to-speech MCP harness with switchable backends. The speech
pipeline — queueing, sentence chunking, render-ahead buffering, WAV files,
playback, replay, stop, history and the MCP tool surface — lives here once.
Each synthesis engine is a backend module behind a small interface.

Backends shipped in this version:

- **chatterbox** - Resemble AI's Chatterbox family: `nano`, `turbo`,
  `multilingual`, `original`. Supports reference-clip voice cloning and inline
  paralinguistic tags where the selected model has them.
- **lfm3** - Liquid AI's LFM3-Omni-2B GGUF through a resident `llama-server`
  `/tts` endpoint. Fixed `female` / `male` voices, 24 kHz WAV output, no
  reference-audio cloning. Two selectable GGUFs: the stock model (`lfm3`) and an
  abliterated checkpoint (`lfm3-abliterated`), each on its own resident server
  so switching between them is a request, not a reload.
- **qwen3-tts** - Qwen3-TTS Base GGUF+mmproj through a resident `llama-server`
  `/tts` endpoint (same integration pattern as LFM3). Reference-audio cloning
  from clips in the voices directory (24 kHz WAV output). If a clip has no
  `<clip-stem>.txt` transcript sidecar, the worker transcribes it once with
  Whisper and caches the sidecar before inference. Configure GGUF/mmproj paths
  via `.env`.

For whom: anyone running local TTS models who wants one stable agent-facing
tool surface instead of one MCP server per engine.

## Status

The generic harness is based on the validated `mcp-agent-chatterbox` pipeline.
Chatterbox, LFM3 and qwen3-tts are backends behind the same queue/playback/tool
surface. qwen3-tts uses the llama.cpp GGUF+mmproj `/tts` route (like LFM3) and,
for the Base model, clones from a reference clip in `voices_dir` (auto-creating
a missing `.txt` transcript sidecar via Whisper before inference).

## Install

Requires `uv` and Python 3.13.

```powershell
uv sync
```

That installs the base harness only. Add the Chatterbox engine when needed:

```powershell
uv sync --extra chatterbox
```

`dev` is a separate optional extra, so adding Chatterbox alone removes the
test and lint tools. For development, install both:

```powershell
uv sync --extra chatterbox --extra dev
```

LFM3 needs an installed `llama.cpp` build whose `llama-server` understands
LFM3-Omni GGUF plus its mmproj file. No Python package is installed for it.

Run the server with:

```powershell
uv run python -m mcp_agent_tts
```

Start the resident synthesis worker separately:

```powershell
uv run python -m mcp_agent_tts worker
```

## Register with agent harnesses

Every example launches the same stdio server:

```text
uv run --no-sync --directory <checkout> mcp-agent-tts serve
```

Replace `<checkout>` with the absolute path to this repository. Keep the
`--no-sync` flag: it stops the harness from resolving packages during every
tool connection. The worker is a separate long-lived process, so start
`mcp-agent-tts worker` once on this machine before the first spoken reply.

| Harness | Example | Notes |
|---|---|---|
| OpenCode V2 | `examples/opencode.jsonc` | `mcp.servers`, `environment`; use `disabled: true` to keep it registered but disconnected. |
| LM Studio | `examples/lmstudio.mcp.json` | Follows Cursor's `mcp.json` notation. Add it under Program > Install > Edit `mcp.json`. |
| LM Studio, LFM3 default | `examples/lmstudio.lfm3.mcp.json` | Adds the LFM3 backend and GGUF/mmproj paths. |
| Cursor | `examples/cursor.mcp.json` | Uses `${workspaceFolder}` and `envFile`. |
| Claude Desktop | `examples/claude-desktop.json` | `claude_desktop_config.json`. |
| Other JSON harnesses | `examples/lmstudio.mcp.json` | The `mcpServers` shape is the common denominator for local stdio servers. |
| Other YAML harnesses | `examples/generic.mcp.yaml` | Same command, YAML mapping. |
| LFM3 settings | `examples/lfm3.env` | Copy to `<checkout>/.env`; keep machine-specific paths out of registry files. |
| qwen3-tts settings | `examples/qwen3-tts.env` | Copy to `<checkout>/.env`; keep machine-specific paths out of registry files. |

The two LM Studio rows are alternative presets for the same server name, not
two servers to register together. If `<checkout>/.env` already holds the LFM3
paths, omit `env` entirely and pick the backend per call with `backend=`.

The server key in these examples is `mcp-agent-tts`, so OpenCode names the
tools `mcp-agent-tts_speak`, `mcp-agent-tts_tts_status`, and so on. Under
OpenCode's default Code Mode they are reached as
`tools["mcp-agent-tts"].speak(...)`, `tools["mcp-agent-tts"].tts_status()` and
the like.

Settings live in `<checkout>/.env`, which the server opens itself. LM Studio
and some other harnesses have been observed not forwarding their `env` block
reliably, so treat the `env` entries in these examples as optional overrides,
not the only place to configure the tool. Copy `.env.example` to `.env` for
Chatterbox defaults, `examples/lfm3.env` for LFM3 defaults, or
`examples/qwen3-tts.env` for qwen3-tts defaults. The `backend`, `model`,
`voice` and `language` arguments on each `speak()` call still override those
defaults per utterance.

## Control panel

```powershell
uv run mcp-agent-tts panel
```

The panel serves `http://127.0.0.1:8766/` and opens it in the browser. It runs
until Ctrl+C; `uv run mcp-agent-tts panel-stop` shuts it down from another shell.

The Voice section fetches an on-demand catalog from the worker (`op: catalog`).
It lists the available backends, each backend's models, its voices (Chatterbox
reference clips or LFM3's built-in `female` / `male`) and its languages. Changing
the backend refetches that backend's choices; the model select and Advanced
section update with it.

Advanced knobs are sent only when set, so an empty field keeps the model's own
tuned default. The panel hides knobs the selected model does not honor — LFM3
uses only voice and language, while Chatterbox models differ in which style
knobs they accept.

## Tool surface

| Tool | Purpose |
|---|---|
| `speak` | Queue text for rendering and playback. Accepts `backend=`, `model=`, `voice=`, `language=` and the Chatterbox style knobs. |
| `tts_status` | Report configured backends, models, device/VRAM, worker state and resident llama-server state. Loads nothing. |
| `list_voices` | List reference clips (Chatterbox/qwen3-tts), or fixed built-in voices for LFM3. |
| `tts_unload` | Evict Chatterbox weights and stop every resident llama-server backend it owns. |
| `stop_speech` | Cut off current playback and rendering. |

Examples:

```python
speak("Hello there", backend="chatterbox", model="nano")
speak("Guten Tag", backend="chatterbox", model="multilingual", voice="narrator", language="de")
speak("Hello there", backend="lfm3", voice="male", language="en")
speak("Hello there", model="lfm3-abliterated", voice="male", language="en")
speak("Hello there", backend="qwen3-tts", model="qwen3-tts", voice="Laurie", language="en")
```

If `backend` is omitted, a backend-unique model key selects that backend
(`lfm3`, `lfm3-abliterated`, `qwen3-tts`); otherwise the configured default
backend (`chatterbox`) is used. The two LFM3 keys differ only in weights, so
they take the same voices and languages. Each configured llama-server model
listens on its own port; leaving a model path pair empty hides that key and
reports why if it is asked for.

## Configuration

Settings live in `.env` in the project root. Copy `.env.example` and edit it.
Environment variables win over the file. The prefix is `MCP_TTS_`.

Core settings:

| Variable | Default | Meaning |
|---|---|---|
| `MCP_TTS_BACKEND` | `chatterbox` | Default backend. |
| `MCP_TTS_MODEL` | `nano` | Default model within that backend. |
| `MCP_TTS_VOICE` | empty | Default reference clip (Chatterbox/qwen3-tts) or fixed voice for LFM3. |
| `MCP_TTS_OUTPUT_DIR` | `tts_output` | Rendered WAV files. |
| `MCP_TTS_VOICES_DIR` | `voices` | Reference clips (Chatterbox/qwen3-tts). |
| `MCP_TTS_LOGS_DIR` | `logs` | Worker and server logs. |
| `MCP_TTS_DEVICE` | `auto` | Chatterbox device: `auto`, `cpu`, `cuda`, `cuda:N`. |
| `MCP_TTS_GPU_INDEX` | unset | Pin a CUDA ordinal for Chatterbox. |
| `MCP_TTS_WORKER_PORT` | `8765` | Loopback port for the resident worker. |

LFM3 settings:

| Variable | Default | Meaning |
|---|---|---|
| `MCP_TTS_LFM3_MODEL` | empty | Absolute path to the stock LFM3 GGUF backbone. |
| `MCP_TTS_LFM3_MMPROJ` | empty | Absolute path to the stock mmproj GGUF. |
| `MCP_TTS_LFM3_EXECUTABLE` | `llama-server` | llama.cpp server binary. |
| `MCP_TTS_LFM3_SERVER_PORT` | `9933` | Loopback port for the stock model's server. |
| `MCP_TTS_LFM3_ABLITERATED_MODEL` | empty | Absolute path to the abliterated GGUF. |
| `MCP_TTS_LFM3_ABLITERATED_MMPROJ` | empty | Absolute path to its mmproj GGUF. |
| `MCP_TTS_LFM3_ABLITERATED_SERVER_PORT` | `9934` | Loopback port for the abliterated model's server. |
| `MCP_TTS_LFM3_VOICE` | `male` | `female` or `male`. |
| `MCP_TTS_LFM3_LANGUAGE` | `en` | Speech language code. |
| `MCP_TTS_LFM3_NGL` | `99` | Layers offloaded to GPU. |
| `MCP_TTS_LFM3_CTX` | `4096` | Server context size. |

No absolute path is committed: put machine-specific paths in the ignored `.env`.

qwen3-tts settings:

| Variable | Default | Meaning |
|---|---|---|
| `MCP_TTS_QWEN3_TTS_MODEL` | empty | Absolute path to the Qwen3-TTS GGUF backbone. |
| `MCP_TTS_QWEN3_TTS_MMPROJ` | empty | Absolute path to the Qwen3-TTS mmproj GGUF. |
| `MCP_TTS_QWEN3_TTS_EXECUTABLE` | `llama-server` | llama.cpp server binary. |
| `MCP_TTS_QWEN3_TTS_SERVER_PORT` | `9935` | Loopback port for the qwen3-tts server. |
| `MCP_TTS_QWEN3_TTS_VOICE` | empty | Default reference clip name (Base cloning). |
| `MCP_TTS_QWEN3_TTS_LANGUAGE` | `en` | Speech language code. |
| `MCP_TTS_QWEN3_TTS_NGL` | `99` | Layers offloaded to GPU. |
| `MCP_TTS_QWEN3_TTS_CTX` | `4096` | Server context size. |

Whisper transcription (auto-creates missing `<clip-stem>.txt` sidecars for
qwen3-tts reference clips):

| Variable | Default | Meaning |
|---|---|---|
| `MCP_TTS_WHISPER_PYTHON` | empty | Python interpreter with `openai-whisper` installed. |
| `MCP_TTS_WHISPER_MODEL` | `turbo` | Whisper model name. |
| `MCP_TTS_WHISPER_DEVICE` | empty | Whisper device (`cuda`, `cpu`, ...); empty lets Whisper choose. |
| `MCP_TTS_WHISPER_LANGUAGE` | empty | Force a transcription language; empty auto-detects. |

## Architecture

```text
src/mcp_agent_tts/
  core pipeline: config.py, worker.py, speak.py, audio.py, playback.py,
                 output.py, names.py, server.py, tool_surface/
  engine.py      backend dispatcher (implements the pipeline's Synthesizer)
  registry.py    unified backend/model catalogue
  voices.py      compatibility shim for the Chatterbox clip scanner
  backends/
    chatterbox/  engine, model registry, reference-clip voices
    lfm3/        resident llama-server /tts adapter, voices, languages
    qwen3_tts/   resident llama-server /tts adapter for Qwen3-TTS GGUF+mmproj
```

The pipeline depends only on a `synthesize()` call returning `wav`,
`sample_rate`, `device` and `elapsed_s`. Backend-specific validation stays in
the tool surface before a job is queued; backend-specific rendering stays in
the backend module. There is no dynamic plugin loader: the backend table is a
plain dict, which is enough until a fourth backend justifies more.

## Tests

```powershell
uv run pytest
```

## License

MIT. See `LICENSE`.
