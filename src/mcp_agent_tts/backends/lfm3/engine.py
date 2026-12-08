"""
lfm3 engine — LFM3-Omni-2B through resident llama-servers
=========================================================
LFM3's GGUF builds are served by llama.cpp. The engine keeps one `llama-server`
process alive per configured model and sends each rendered chunk to that
server's `/tts` endpoint, so weights are loaded once and every chunk comes back
as 24 kHz WAV bytes.

Two GGUFs are wired: the stock LFM3-Omni-2B and an abliterated checkpoint of the
same architecture and quantization. They differ only in weights, so they share
voices, languages and knobs. Each has its own port and can stay resident, which
makes switching models a request rather than a ~9 s reload.

Why a resident server instead of `llama-tts` per chunk: the CLI reloads the
model on every call. The pipeline renders several chunks ahead while the
previous chunk plays, so that reload cost would show up as gaps in speech.

The backend owns no torch objects. It returns a plain numpy PCM array, which
the generic audio module writes as WAV. No voice cloning is attempted: LFM3
exposes fixed `female` and `male` voices only.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mcp_agent_tts.backends.chatterbox.registry import ModelSpec
from mcp_agent_tts.backends.lfm3.registry import (
    MODEL_LFM3,
    MODEL_LFM3_ABLITERATED,
    MODEL_SPECS,
    SPEECH_LANGUAGES,
    VOICES,
    get_spec,
    normalize_voice,
)
from mcp_agent_tts.config import Config
from mcp_agent_tts.errors import ToolFault

logger = logging.getLogger(__name__)

#: Config attributes that locate each model: (gguf, mmproj, port). Kept here
#: because the mapping is LFM3-specific; Config only stores the values.
_VARIANT_CONFIG: dict[str, tuple[str, str, str]] = {
    MODEL_LFM3: ("lfm3_model", "lfm3_mmproj", "lfm3_server_port"),
    MODEL_LFM3_ABLITERATED: (
        "lfm3_abliterated_model",
        "lfm3_abliterated_mmproj",
        "lfm3_abliterated_server_port",
    ),
}


def lfm3_variant(cfg: Config, model_key: str) -> tuple[str, str, int]:
    """Resolve a canonical model key to (gguf, mmproj, port) from Config."""
    model_attr, mmproj_attr, port_attr = _VARIANT_CONFIG[model_key]
    return (
        str(getattr(cfg, model_attr) or "").strip(),
        str(getattr(cfg, mmproj_attr) or "").strip(),
        int(getattr(cfg, port_attr)),
    )


def _same_file(served: str | Path, configured: str | Path) -> bool:
    """
    Is the GGUF the server reports the one this key is configured to serve?

    llama-server echoes the `-m` argument in /props, but the same file can be
    spelled with either slash direction or a different case on Windows. Compare
    the real files when both exist and fall back to a normalized comparison, so
    a harmless spelling difference is not reported as a wrong model.
    """
    try:
        return os.path.samefile(served, configured)
    except OSError:
        return os.path.normcase(str(served)) == os.path.normcase(str(configured))


@dataclass
class _Server:
    """One resident llama-server and the GGUF it is supposed to be serving."""

    key: str
    port: int
    model: Path
    mmproj: Path
    proc: subprocess.Popen | None = None
    pid: int | None = None
    ready: bool = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


class Lfm3Engine:
    """Own one llama-server per configured model; satisfy the Backend contract."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self._servers: dict[str, _Server] = {}

    # -- helpers --------------------------------------------------------------
    def _voice(self, requested: str | None) -> str:
        value = normalize_voice(requested) or normalize_voice(self.cfg.lfm3_voice) or "male"
        if value not in VOICES:
            raise ToolFault(
                "unsupported_voice",
                f"LFM3 voices are {', '.join(VOICES)}; got {requested!r}.",
                supported=list(VOICES),
            )
        return value

    def _language(self, requested: str | None) -> str:
        value = (requested or self.cfg.lfm3_language or "en").strip().lower()
        if not value:
            value = "en"
        if value not in SPEECH_LANGUAGES:
            raise ToolFault(
                "unsupported_language",
                f"{requested!r} is not an LFM3 speech language. "
                f"Call tts_status for the supported codes.",
                supported=sorted(SPEECH_LANGUAGES),
            )
        return value

    def _paths(self, model_key: str = MODEL_LFM3) -> tuple[Path, Path]:
        raw_model, raw_mmproj, _ = lfm3_variant(self.cfg, model_key)
        if not raw_model or not raw_mmproj:
            model_attr, mmproj_attr, _ = _VARIANT_CONFIG[model_key]
            names = [
                f"MCP_TTS_{model_attr.upper()}",
                f"MCP_TTS_{mmproj_attr.upper()}",
            ]
            raise ToolFault(
                "lfm3_not_configured",
                f"LFM3 model {model_key!r} needs {' and '.join(names)} in the "
                "project .env.",
                required=names,
            )
        model = Path(raw_model).expanduser()
        mmproj = Path(raw_mmproj).expanduser()
        if not model.is_file() or not mmproj.is_file():
            raise ToolFault(
                "lfm3_files_missing",
                f"The configured model or mmproj file for {model_key!r} is missing. "
                "Check the .env paths.",
            )
        return model, mmproj

    def _executable(self) -> str:
        requested = (self.cfg.lfm3_executable or "llama-server").strip() or "llama-server"
        found = shutil.which(requested)
        if found is None:
            raise ToolFault(
                "lfm3_executable_missing",
                "No llama-server executable was found. Install llama.cpp or set "
                "MCP_TTS_LFM3_EXECUTABLE.",
            )
        return found

    def _props(self, base_url: str, timeout: float = 1.0) -> dict | None:
        """Read /props without starting anything. None means unavailable."""
        try:
            with urllib.request.urlopen(f"{base_url}/props", timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return None
        return payload if isinstance(payload, dict) else None

    def _server(self, spec: ModelSpec) -> _Server:
        """Resolve a model spec to its (lazily created) server."""
        server = self._servers.get(spec.key)
        if server is None:
            model, mmproj = self._paths(spec.key)
            _, _, port = lfm3_variant(self.cfg, spec.key)
            server = _Server(key=spec.key, port=port, model=model, mmproj=mmproj)
            self._servers[spec.key] = server
        return server

    def _ensure_server(self, server: _Server) -> None:
        if server.ready and server.proc is not None and server.proc.poll() is None:
            return
        if server.ready and server.proc is None and self._props(server.base_url) is not None:
            return

        props = self._props(server.base_url)
        if props is not None:
            voices = props.get("voices")
            if not (isinstance(voices, list) and set(voices) >= {"female", "male"}):
                raise ToolFault(
                    "lfm3_port_conflict",
                    f"Port {server.port} answers but is not an LFM3 TTS server.",
                )
            served = props.get("model_path")
            # The port is per model, but a stale server from before a .env edit
            # (or another instance started by hand) can still be answering on
            # it. Reusing it would quietly render with the wrong weights, which
            # is exactly what an A/B comparison cannot afford. Refuse instead;
            # this process cannot safely kill a server it did not start.
            if served and not _same_file(served, server.model):
                raise ToolFault(
                    "lfm3_model_mismatch",
                    f"Port {server.port} is already serving "
                    f"{Path(served).name!r}, but {server.key} is configured to "
                    f"serve {server.model.name!r}. Stop that llama-server "
                    "(tts_unload or kill it) or give this model its own port.",
                    port=server.port,
                    expected=server.model.name,
                    served=Path(served).name,
                )
            if not served:
                logger.warning(
                    "[lfm3] %s: port %d reports no model_path; cannot verify it "
                    "serves %s",
                    server.key,
                    server.port,
                    server.model,
                )
            logger.info(
                "[lfm3] %s: reusing resident server on port %d",
                server.key,
                server.port,
            )
            server.ready = True
            return

        executable = self._executable()
        voice = self._voice(None)
        language = self._language(None)

        args = [
            executable,
            "-m",
            str(server.model),
            "-mm",
            str(server.mmproj),
            "-ngl",
            str(self.cfg.lfm3_ngl),
            "-c",
            str(self.cfg.lfm3_ctx),
            "--tts-lang",
            language,
            "--tts-voice",
            voice,
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
            "--no-ui",
        ]

        log_dir = Path(self.cfg.logs_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stem = "lfm3-server" if server.key == MODEL_LFM3 else f"{server.key}-server"
        out_path = log_dir / f"{stem}.log"
        err_path = log_dir / f"{stem}.err.log"
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        logger.info(
            "[lfm3] %s: starting llama-server on port %d", server.key, server.port
        )
        with out_path.open("ab") as out, err_path.open("ab") as err:
            server.proc = subprocess.Popen(
                args,
                stdout=out,
                stderr=err,
                creationflags=creation_flags,
            )
        server.pid = server.proc.pid

        deadline = time.monotonic() + self.cfg.lfm3_startup_timeout_s
        while time.monotonic() < deadline:
            if server.proc.poll() is not None:
                server.proc = None
                server.pid = None
                raise ToolFault(
                    "lfm3_server_exited",
                    f"llama-server for {server.key!r} exited during startup. "
                    "Check the LFM3 server log.",
                )
            props = self._props(server.base_url, timeout=1.0)
            if props is not None:
                server.ready = True
                logger.info(
                    "[lfm3] %s: server ready on port %d", server.key, server.port
                )
                return
            time.sleep(0.25)

        self._stop(server)
        raise ToolFault(
            "lfm3_server_timeout",
            f"llama-server for {server.key!r} did not become ready before the "
            "startup timeout. Check the LFM3 server log.",
        )

    def _stop(self, server: _Server) -> bool:
        """Terminate this process' own server. True when one was running."""
        was_running = server.proc is not None and server.proc.poll() is None
        if server.proc is not None:
            try:
                server.proc.terminate()
                server.proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                try:
                    server.proc.kill()
                except OSError:
                    pass
        server.proc = None
        server.pid = None
        server.ready = False
        return was_running

    def _post_tts(
        self, server: _Server, text: str, voice: str, language: str
    ) -> bytes:
        body = json.dumps(
            {
                "input": text,
                "lang": language,
                "voice": voice,
                "response_format": "wav",
            }
        ).encode("utf-8")
        request = urllib.request.Request(
            f"{server.base_url}/tts",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=self.cfg.lfm3_request_timeout_s
            ) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(512).decode("utf-8", "replace") if exc.fp else ""
            logger.error(
                "[lfm3] %s /tts returned HTTP %d: %s",
                server.key,
                exc.code,
                detail,
            )
            raise ToolFault(
                "lfm3_synthesis_failed",
                f"LFM3 server returned HTTP {exc.code}. Check the LFM3 server log.",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.error("[lfm3] %s /tts request failed: %s", server.key, exc)
            server.ready = False
            raise ToolFault(
                "lfm3_unavailable",
                "The LFM3 server became unreachable. The next call will restart it.",
            ) from exc

    @staticmethod
    def _decode_wav(payload: bytes) -> tuple[np.ndarray, int]:
        try:
            with wave.open(io.BytesIO(payload), "rb") as reader:
                sample_rate = reader.getframerate()
                width = reader.getsampwidth()
                channels = reader.getnchannels()
                frames = reader.readframes(reader.getnframes())
        except (wave.Error, EOFError) as exc:
            raise ToolFault(
                "lfm3_bad_audio",
                "LFM3 server returned a WAV response the harness could not read.",
            ) from exc
        if width != 2:
            raise ToolFault(
                "lfm3_bad_audio",
                f"Expected 16-bit PCM from LFM3, got {width * 8}-bit.",
            )
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return np.ascontiguousarray(samples), sample_rate

    # -- Backend contract -----------------------------------------------------
    def synthesize(self, text: str, model_key: str, **knobs: Any) -> dict[str, Any]:
        spec = get_spec(model_key)
        if spec is None:
            raise ToolFault(
                "unknown_model",
                f"Unknown LFM3 model {model_key!r}. Use one of {sorted(MODEL_SPECS)}.",
                supported=sorted(MODEL_SPECS),
            )
        if knobs.get("reference_clip"):
            raise ToolFault(
                "voice_cloning_unsupported",
                "LFM3 has no reference-audio voice cloning. Use voice='female' or 'male'.",
            )

        voice = self._voice(knobs.get("voice"))
        language = self._language(knobs.get("language"))
        server = self._server(spec)
        self._ensure_server(server)

        started = time.perf_counter()
        payload = self._post_tts(server, text, voice, language)
        wav, sample_rate = self._decode_wav(payload)
        elapsed = time.perf_counter() - started

        logger.info(
            "[lfm3] %s: synthesized %d chars in %.2fs (%d samples @ %d Hz, voice=%s)",
            spec.key,
            len(text),
            elapsed,
            len(wav),
            sample_rate,
            voice,
        )
        return {
            "wav": wav,
            "sample_rate": int(sample_rate),
            "model": spec.key,
            "backend": "lfm3",
            "device": f"llama-server:{server.port}",
            "elapsed_s": round(elapsed, 2),
            "chars": len(text),
            "language": language,
            "voice": voice,
            "reference_clip_used": False,
        }

    def status(self) -> dict[str, Any]:
        models: dict[str, dict[str, Any]] = {}
        props_by_key: dict[str, dict | None] = {}
        for key in MODEL_SPECS:
            raw_model, raw_mmproj, port = lfm3_variant(self.cfg, key)
            props = self._props(f"http://127.0.0.1:{port}")
            props_by_key[key] = props
            server = self._servers.get(key)
            running = (
                server is not None
                and server.proc is not None
                and server.proc.poll() is None
            )
            models[key] = {
                "configured": bool(raw_model and raw_mmproj),
                "port": port,
                # Which GGUF the resident server actually loaded, as opposed to
                # the one the .env asks for. _ensure_server() reuses any LFM3
                # server already answering on the port, so a path swap while
                # one is resident keeps serving the old weights; reporting both
                # paths is what makes that visible instead of implied.
                "model_path": (props or {}).get("model_path"),
                "configured_model_path": raw_model or None,
                "server_running": bool(running or props),
                "process_pid": server.pid if (server is not None and running) else None,
            }

        resident = [key for key, info in models.items() if info["server_running"]]
        primary = models[MODEL_LFM3]
        props = props_by_key[MODEL_LFM3]
        return {
            "backend": "lfm3",
            "configured": primary["configured"],
            "model_configured": bool(primary["configured_model_path"]),
            "mmproj_configured": bool(lfm3_variant(self.cfg, MODEL_LFM3)[1]),
            "model_path": primary["model_path"],
            "configured_model_path": primary["configured_model_path"],
            "models": models,
            "resident_models": resident,
            "executable": self.cfg.lfm3_executable,
            "port": primary["port"],
            "server_running": bool(resident),
            "process_pid": primary["process_pid"],
            "voices": (props or {}).get("voices") or list(VOICES),
            "default_voice": self.cfg.lfm3_voice,
            "default_language": self.cfg.lfm3_language,
            "language_count": len(SPEECH_LANGUAGES),
            "sample_rate": 24000,
            "voice_cloning": False,
            "loaded_model": resident[0] if resident else None,
            "model_loading": None,
            "supports_reference_clip": False,
        }

    def unload(self) -> dict[str, Any]:
        unloaded: list[str] = []
        processes: dict[str, int | None] = {}
        for key, server in list(self._servers.items()):
            was_running = server.proc is not None and server.proc.poll() is None
            pid = server.pid if was_running else None
            if self._stop(server):
                unloaded.append(key)
                processes[key] = pid
        self._servers.clear()
        return {
            "backend": "lfm3",
            "unloaded": unloaded,
            "was_loaded": bool(unloaded),
            "processes": processes,
            "ports": {key: lfm3_variant(self.cfg, key)[2] for key in MODEL_SPECS},
        }

    def list_voices(self) -> dict[str, Any]:
        return {
            "backend": "lfm3",
            "voices": list(VOICES),
            "fixed": True,
            "voice_cloning": False,
            "note": "LFM3 speaks with one of two built-in voices; reference clips are ignored.",
        }


__all__ = ["Lfm3Engine", "lfm3_variant"]
