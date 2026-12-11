"""
transcribe.py - auto transcript sidecars for reference voice clips
=================================================================
Qwen3-TTS Base cloning needs both the reference audio and its transcript.
When a clip has no <stem>.txt sidecar, we transcribe it once with Whisper
and cache the result next to the clip.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path

from mcp_agent_tts.errors import ToolFault

logger = logging.getLogger(__name__)


def transcript_sidecar(clip_path: Path) -> Path:
    """Sidecar transcript path for a reference clip (same stem, .txt)."""
    return clip_path.with_suffix(".txt")


def read_transcript(clip_path: Path) -> str | None:
    sidecar = transcript_sidecar(clip_path)
    if not sidecar.is_file():
        return None
    text = sidecar.read_text(encoding="utf-8").strip()
    return text or None


def _python_has_whisper(python: str) -> bool:
    try:
        result = subprocess.run(
            [python, "-c", "import whisper"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception:
        return False
    return result.returncode == 0


def _resolve_whisper_python(configured: str) -> str:
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    # Current interpreter may have whisper installed.
    candidates.append(sys.executable)
    seen: set[str] = set()
    for candidate in candidates:
        key = os.path.normcase(candidate)
        if not candidate or key in seen:
            continue
        seen.add(key)
        if _python_has_whisper(candidate):
            return candidate
    raise ToolFault(
        "whisper_not_available",
        "No Python with openai-whisper was found to transcribe the reference clip. "
        "Set MCP_TTS_WHISPER_PYTHON to a Python interpreter that has whisper installed "
        "(or install openai-whisper in the active environment).",
        configured=configured or None,
    )


def ensure_transcript(
    clip_path: Path,
    *,
    python: str = "",
    model: str = "turbo",
    device: str = "",
    language: str = "",
) -> str:
    """Return transcript text for clip_path, transcribing once if missing.

    The transcript is cached as a UTF-8 .txt sidecar next to the clip.
    """
    existing = read_transcript(clip_path)
    if existing:
        return existing

    py = _resolve_whisper_python(python)
    sidecar = transcript_sidecar(clip_path)
    # Run in a subprocess so whisper/torch don't load into the worker process.
    script = r"""
import json, sys
clip, model, device, language = sys.argv[1:5]
import whisper
kwargs = {}
if device:
    kwargs["device"] = device
m = whisper.load_model(model, **kwargs)
opts = {}
if language:
    opts["language"] = language
res = m.transcribe(clip, **opts)
text = (res.get("text") or "").strip()
print(json.dumps({"text": text}, ensure_ascii=False))
"""
    cmd = [py, "-c", script, str(clip_path), model, device, language]
    logger.info("[whisper] transcribing %s with %s (model=%s)", clip_path.name, py, model)
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
    except Exception as exc:
        raise ToolFault(
            "whisper_transcription_failed",
            f"Whisper transcription failed to start for {clip_path.name!r}: {exc}",
        ) from exc

    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[-800:]
        raise ToolFault(
            "whisper_transcription_failed",
            f"Whisper could not transcribe {clip_path.name!r}. {detail}",
        )

    # Last stdout line should be JSON payload.
    text = ""
    for line in reversed((result.stdout or "").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except Exception:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("text"), str):
            text = payload["text"].strip()
            break
    if not text:
        # Fallback: whole stdout
        text = (result.stdout or "").strip()
    if not text:
        raise ToolFault(
            "whisper_transcription_empty",
            f"Whisper returned no transcript for {clip_path.name!r}.",
        )

    try:
        sidecar.write_text(text + "\n", encoding="utf-8")
    except OSError as exc:
        # The transcript is still usable; a read-only clip directory only costs
        # a repeat transcription next time.
        logger.warning("[whisper] could not cache %s: %s", sidecar.name, exc)
    else:
        logger.info("[whisper] wrote transcript sidecar %s (%d chars)", sidecar.name, len(text))
    return text
