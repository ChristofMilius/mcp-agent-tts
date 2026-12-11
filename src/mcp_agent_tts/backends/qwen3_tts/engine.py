"""
qwen3_tts engine - Qwen3-TTS through a resident llama-server
============================================================
Mirrors the LFM3 backend: keep one llama-server process alive per configured
model and POST chunks to /tts. The server owns the model; this backend returns
plain numpy PCM for the shared audio pipeline.

This backend mirrors the LFM3 server lifecycle: one llama-server per configured
model, reused across chunks. Qwen3-TTS Base clones from a reference clip in the
voices directory (with an auto-created Whisper transcript sidecar when missing).
All paths/ports/voice defaults come from Config/.env (no hardcoded model paths).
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
from mcp_agent_tts.backends.qwen3_tts.registry import (
    MODEL_QWEN3_TTS,
    MODEL_SPECS,
    SPEECH_LANGUAGES,
    VOICES,
    get_spec,
    normalize_voice,
)
from mcp_agent_tts.config import Config
from mcp_agent_tts.errors import ToolFault

logger = logging.getLogger(__name__)

# Config attributes that locate each model: (gguf, mmproj, port).
_VARIANT_CONFIG: dict[str, tuple[str, str, str]] = {
    MODEL_QWEN3_TTS: (
        "qwen3_tts_model",
        "qwen3_tts_mmproj",
        "qwen3_tts_server_port",
    ),
}


def qwen3_tts_variant(cfg: Config, model_key: str) -> tuple[str, str, int]:
    """Resolve a canonical model key to (gguf, mmproj, port) from Config."""
    model_attr, mmproj_attr, port_attr = _VARIANT_CONFIG[model_key]
    return (
        str(getattr(cfg, model_attr) or "").strip(),
        str(getattr(cfg, mmproj_attr) or "").strip(),
        int(getattr(cfg, port_attr)),
    )


def _same_file(served: str | Path, configured: str | Path) -> bool:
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


class Qwen3TtsEngine:
    """Own one llama-server per configured model; satisfy the Backend contract."""

    def __init__(self, cfg: Config | None = None) -> None:
        self.cfg = cfg or Config()
        self._servers: dict[str, _Server] = {}

    # -- helpers --------------------------------------------------------------
    def _voice(self, requested: str | None) -> str | None:
        """Resolve a fixed server voice, or None when the model clones from clips."""
        if not VOICES:
            return None
        value = normalize_voice(requested) or normalize_voice(self.cfg.qwen3_tts_voice)
        if value is None:
            return None
        if value not in VOICES:
            raise ToolFault(
                "unsupported_voice",
                f"qwen3-tts voices are {', '.join(VOICES)}; got {requested!r}.",
                supported=list(VOICES),
            )
        return value

    def _language(self, requested: str | None) -> str:
        value = (requested or self.cfg.qwen3_tts_language or "en").strip().lower()
        if not value:
            value = "en"
        if value not in SPEECH_LANGUAGES:
            raise ToolFault(
                "unsupported_language",
                f"{requested!r} is not a configured qwen3-tts speech language. "
                f"Call tts_status for the supported codes.",
                supported=sorted(SPEECH_LANGUAGES),
            )
        return value

    def _paths(self, model_key: str = MODEL_QWEN3_TTS) -> tuple[Path, Path]:
        raw_model, raw_mmproj, _ = qwen3_tts_variant(self.cfg, model_key)
        if not raw_model or not raw_mmproj:
            model_attr, mmproj_attr, _ = _VARIANT_CONFIG[model_key]
            names = [
                f"MCP_TTS_{model_attr.upper()}",
                f"MCP_TTS_{mmproj_attr.upper()}",
            ]
            raise ToolFault(
                "qwen3_tts_not_configured",
                f"qwen3-tts model {model_key!r} needs {' and '.join(names)} in the "
                "project .env.",
                required=names,
            )
        model = Path(raw_model).expanduser()
        mmproj = Path(raw_mmproj).expanduser()
        if not model.is_file() or not mmproj.is_file():
            raise ToolFault(
                "qwen3_tts_files_missing",
                f"The configured model or mmproj file for {model_key!r} is missing. "
                "Check the .env paths.",
            )
        return model, mmproj

    def _executable(self) -> str:
        requested = (self.cfg.qwen3_tts_executable or "llama-server").strip() or "llama-server"
        found = shutil.which(requested)
        if found is None:
            raise ToolFault(
                "qwen3_tts_executable_missing",
                "No llama-server executable was found. Install llama.cpp or set "
                "MCP_TTS_QWEN3_TTS_EXECUTABLE.",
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
        server = self._servers.get(spec.key)
        if server is None:
            model, mmproj = self._paths(spec.key)
            _, _, port = qwen3_tts_variant(self.cfg, spec.key)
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
            served = props.get("model_path")
            # Refuse to reuse a port serving a different model than configured.
            if served and not _same_file(served, server.model):
                raise ToolFault(
                    "qwen3_tts_model_mismatch",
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
                    "[qwen3-tts] %s: port %d reports no model_path; cannot verify it "
                    "serves %s",
                    server.key,
                    server.port,
                    server.model,
                )
            logger.info(
                "[qwen3-tts] %s: reusing resident server on port %d",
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
            str(self.cfg.qwen3_tts_ngl),
            "-c",
            str(self.cfg.qwen3_tts_ctx),
            "--tts-lang",
            language,
        ]
        if voice:
            args += ["--tts-voice", voice]
        args += [
            "--host",
            "127.0.0.1",
            "--port",
            str(server.port),
            "--no-ui",
        ]

        log_dir = Path(self.cfg.logs_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        out_path = log_dir / "qwen3-tts-server.log"
        err_path = log_dir / "qwen3-tts-server.err.log"
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        logger.info(
            "[qwen3-tts] %s: starting llama-server on port %d", server.key, server.port
        )
        with out_path.open("ab") as out, err_path.open("ab") as err:
            server.proc = subprocess.Popen(
                args,
                stdout=out,
                stderr=err,
                creationflags=creation_flags,
            )
        server.pid = server.proc.pid

        deadline = time.monotonic() + self.cfg.qwen3_tts_startup_timeout_s
        while time.monotonic() < deadline:
            if server.proc.poll() is not None:
                server.proc = None
                server.pid = None
                raise ToolFault(
                    "qwen3_tts_server_exited",
                    f"llama-server for {server.key!r} exited during startup. "
                    "Check the qwen3-tts server log.",
                )
            props = self._props(server.base_url, timeout=1.0)
            if props is not None:
                server.ready = True
                logger.info(
                    "[qwen3-tts] %s: server ready on port %d", server.key, server.port
                )
                return
            time.sleep(0.25)

        self._stop(server)
        raise ToolFault(
            "qwen3_tts_server_timeout",
            f"llama-server for {server.key!r} did not become ready before the "
            "startup timeout. Check the qwen3-tts server log.",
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
        self,
        server: _Server,
        text: str,
        *,
        voice: str | None = None,
        language: str,
        reference_clip: Path | None = None,
        reference_text: str | None = None,
    ) -> bytes:
        # Base Qwen3-TTS uses reference-audio cloning. When a clip is provided,
        # send multipart form so llama-server receives speaker_ref (+ transcript).
        if reference_clip is not None:
            boundary = f"----mcp-agent-tts-{int(time.time() * 1000)}"
            parts: list[bytes] = []

            def field(name: str, value: str) -> None:
                parts.append(
                    (
                        f"--{boundary}\r\n"
                        f"Content-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                        f"{value}\r\n"
                    ).encode("utf-8")
                )

            field("input", text)
            field("lang", language)
            field("response_format", "wav")
            # A predefined voice cannot be combined with speaker_ref, and the
            # reference clip is what defines the speaker here.
            if reference_text:
                field("speaker_ref_text", reference_text)
            data = reference_clip.read_bytes()
            mime = (
                "audio/wav"
                if reference_clip.suffix.lower() == ".wav"
                else "application/octet-stream"
            )
            parts.append(
                (
                    f"--{boundary}\r\n"
                    f'Content-Disposition: form-data; name="speaker_ref"; '
                    f'filename="{reference_clip.name}"\r\n'
                    f"Content-Type: {mime}\r\n\r\n"
                ).encode("utf-8")
            )
            parts.append(data)
            parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
            body = b"".join(parts)
            request = urllib.request.Request(
                f"{server.base_url}/tts",
                data=body,
                headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
                method="POST",
            )
        else:
            payload = {
                "input": text,
                "lang": language,
                "response_format": "wav",
            }
            if voice:
                payload["voice"] = voice
            body = json.dumps(payload).encode("utf-8")
            request = urllib.request.Request(
                f"{server.base_url}/tts",
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(
                request, timeout=self.cfg.qwen3_tts_request_timeout_s
            ) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read(512).decode("utf-8", "replace") if exc.fp else ""
            logger.error(
                "[qwen3-tts] %s /tts returned HTTP %d: %s",
                server.key,
                exc.code,
                detail,
            )
            raise ToolFault(
                "qwen3_tts_synthesis_failed",
                f"qwen3-tts server returned HTTP {exc.code}. Check the qwen3-tts server log.",
                status_code=exc.code,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.error("[qwen3-tts] %s /tts request failed: %s", server.key, exc)
            server.ready = False
            raise ToolFault(
                "qwen3_tts_unavailable",
                "The qwen3-tts server became unreachable. The next call will restart it.",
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
                "qwen3_tts_bad_audio",
                "qwen3-tts server returned a WAV response the harness could not read.",
            ) from exc
        if width != 2:
            raise ToolFault(
                "qwen3_tts_bad_audio",
                f"Expected 16-bit PCM from qwen3-tts, got {width * 8}-bit.",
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
                f"Unknown qwen3-tts model {model_key!r}. Use one of {sorted(MODEL_SPECS)}.",
                supported=sorted(MODEL_SPECS),
            )

        reference_clip = knobs.get("reference_clip")
        reference_text = knobs.get("reference_text")
        clip_path: Path | None = None
        if reference_clip:
            clip_path = Path(str(reference_clip)).expanduser()
            if not clip_path.is_file():
                raise ToolFault(
                    "reference_clip_not_found",
                    f"No reference clip at {str(clip_path)!r}.",
                )
            if not reference_text:
                from mcp_agent_tts.transcribe import ensure_transcript

                reference_text = ensure_transcript(
                    clip_path,
                    python=self.cfg.whisper_python,
                    model=self.cfg.whisper_model,
                    device=self.cfg.whisper_device,
                    language=self.cfg.whisper_language,
                )

        # The clip defines the speaker; a voice name is only a label in clone
        # mode. Fall back to the configured default only when neither is given.
        voice = normalize_voice(knobs.get("voice"))
        if voice is None and clip_path is None:
            voice = normalize_voice(self.cfg.qwen3_tts_voice)
        language = self._language(knobs.get("language"))
        server = self._server(spec)
        self._ensure_server(server)

        started = time.perf_counter()
        payload = self._post_tts(
            server,
            text,
            voice=voice,
            language=language,
            reference_clip=clip_path,
            reference_text=reference_text,
        )
        wav, sample_rate = self._decode_wav(payload)
        elapsed = time.perf_counter() - started

        logger.info(
            "[qwen3-tts] %s: synthesized %d chars in %.2fs (%d samples @ %d Hz, voice=%s, clip=%s)",
            spec.key,
            len(text),
            elapsed,
            len(wav),
            sample_rate,
            voice or "clip",
            clip_path.name if clip_path else None,
        )
        return {
            "wav": wav,
            "sample_rate": int(sample_rate),
            "model": spec.key,
            "backend": "qwen3-tts",
            "device": f"llama-server:{server.port}",
            "elapsed_s": round(elapsed, 2),
            "chars": len(text),
            "language": language,
            "voice": voice or (clip_path.stem if clip_path else None),
            "reference_clip": str(clip_path) if clip_path else None,
            "reference_clip_used": bool(clip_path),
            "reference_text_used": bool(reference_text),
        }

    def status(self) -> dict[str, Any]:
        models: dict[str, dict[str, Any]] = {}
        resident: list[str] = []
        for key in MODEL_SPECS:
            raw_model, raw_mmproj, port = qwen3_tts_variant(self.cfg, key)
            props = self._props(f"http://127.0.0.1:{port}")
            server = self._servers.get(key)
            running = (
                server is not None
                and server.proc is not None
                and server.proc.poll() is None
            )
            server_running = bool(running or props)
            if server_running:
                resident.append(key)
            models[key] = {
                "configured": bool(raw_model and raw_mmproj),
                "port": port,
                "model_path": (props or {}).get("model_path"),
                "configured_model_path": raw_model or None,
                "server_running": server_running,
                "process_pid": server.pid if (server is not None and running) else None,
            }

        primary = models[MODEL_QWEN3_TTS]
        props = self._props(f"http://127.0.0.1:{primary['port']}")
        return {
            "backend": "qwen3-tts",
            "configured": primary["configured"],
            "model_configured": bool(primary["configured_model_path"]),
            "mmproj_configured": bool(qwen3_tts_variant(self.cfg, MODEL_QWEN3_TTS)[1]),
            "model_path": primary["model_path"],
            "configured_model_path": primary["configured_model_path"],
            "models": models,
            "resident_models": resident,
            "executable": self.cfg.qwen3_tts_executable,
            "port": primary["port"],
            "server_running": bool(resident),
            "process_pid": primary["process_pid"],
            "voices": (props or {}).get("voices") or list(VOICES),
            "default_voice": self.cfg.qwen3_tts_voice,
            "default_language": self.cfg.qwen3_tts_language,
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
            "backend": "qwen3-tts",
            "unloaded": unloaded,
            "was_loaded": bool(unloaded),
            "processes": processes,
            "ports": {key: qwen3_tts_variant(self.cfg, key)[2] for key in MODEL_SPECS},
        }

    def list_voices(self) -> dict[str, Any]:
        return {
            "backend": "qwen3-tts",
            "voices": list(VOICES),
            "fixed": False,
            "voice_cloning": True,
            "note": "qwen3-tts (Base) clones from reference clips in the voices directory; missing .txt transcript sidecars are auto-created with Whisper before inference.",
        }


__all__ = ["Qwen3TtsEngine", "qwen3_tts_variant"]
