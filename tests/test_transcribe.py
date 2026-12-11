"""Reference-clip transcript sidecars: reuse before any Whisper work."""

from __future__ import annotations

import pytest

from mcp_agent_tts.errors import ToolFault
from mcp_agent_tts.transcribe import (
    ensure_transcript,
    read_transcript,
    transcript_sidecar,
)


def test_sidecar_shares_the_clip_stem(tmp_path):
    clip = tmp_path / "narrator.wav"
    assert transcript_sidecar(clip) == tmp_path / "narrator.txt"


def test_an_existing_sidecar_is_reused(tmp_path, monkeypatch):
    clip = tmp_path / "narrator.wav"
    clip.write_bytes(b"RIFF")
    transcript_sidecar(clip).write_text("hello there\n", encoding="utf-8")

    def no_whisper(_python):
        raise AssertionError("whisper must not run when a sidecar exists")

    monkeypatch.setattr("mcp_agent_tts.transcribe._resolve_whisper_python", no_whisper)

    assert read_transcript(clip) == "hello there"
    assert ensure_transcript(clip) == "hello there"


def test_no_sidecar_and_no_whisper_is_a_clear_fault(tmp_path, monkeypatch):
    clip = tmp_path / "narrator.wav"
    clip.write_bytes(b"RIFF")
    monkeypatch.setattr("mcp_agent_tts.transcribe._python_has_whisper", lambda _py: False)
    with pytest.raises(ToolFault) as exc:
        ensure_transcript(clip)
    assert exc.value.reason == "whisper_not_available"
