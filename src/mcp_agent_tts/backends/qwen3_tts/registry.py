"""
qwen3_tts registry - Qwen3-TTS served through llama.cpp
========================================================
This mirrors the LFM3 backend shape: a GGUF+mmproj model served by a resident
llama-server `/tts` endpoint. The registry stays small and config-driven.

Voice/language support depends on the specific Qwen3-TTS build and the
llama-server build serving it. The Base model clones from reference audio in
the voices directory; a missing transcript sidecar is generated with Whisper.
"""

from __future__ import annotations

from mcp_agent_tts.backends.chatterbox.registry import ModelSpec

MODEL_QWEN3_TTS = "qwen3-tts"

# Qwen3-TTS is multilingual; the exact /tts locale codes accepted depend on the
# serving llama-server build. Keep a small explicit set (can be extended) and
# accept configured values that match these codes.
SPEECH_LANGUAGES: dict[str, str] = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
}

# Qwen3-TTS Base GGUF has no reliable named gender presets in this setup.
# We treat voices as reference clips from the voices directory (cloning).
VOICES: tuple[str, ...] = ()

MODEL_SPECS: dict[str, ModelSpec] = {
    MODEL_QWEN3_TTS: ModelSpec(
        key=MODEL_QWEN3_TTS,
        label="Qwen3-TTS 1.7B Base (GGUF)",
        module="mcp_agent_tts.backends.qwen3_tts.engine",
        attr="Qwen3TtsEngine",
        params="1.7B",
        languages="multilingual (server-dependent)",
        stock_voice=False,
        honored_knobs=frozenset({"voice", "language", "reference_clip"}),
        defaults={"language": "en"},
        note=(
            "Qwen3-TTS Base GGUF+mmproj rendered through a resident llama-server /tts "
            "endpoint. Uses reference-audio cloning from the voices directory; "
            "a missing .txt transcript sidecar is auto-created with Whisper before inference."
        ),
    ),
}

MODEL_ALIASES = {
    "qwen-tts": MODEL_QWEN3_TTS,
    "qwen3_tts": MODEL_QWEN3_TTS,
    "qwen3tts": MODEL_QWEN3_TTS,
}


def get_spec(model_key: str | None):
    """Look up the Qwen3-TTS model spec, tolerating obvious aliases."""
    if not model_key:
        return None
    key = model_key.strip().lower()
    return MODEL_SPECS.get(MODEL_ALIASES.get(key, key))


def normalize_voice(voice: str | None) -> str | None:
    if voice is None:
        return None
    value = voice.strip().lower()
    return value or None


def describe_models() -> list[dict]:
    return [
        {
            "key": spec.key,
            "label": spec.label,
            "parameters": spec.params,
            "languages": spec.languages,
            "stock_voice": spec.stock_voice,
            "requires_reference_clip": not spec.stock_voice,
            "voices": list(VOICES),
            "note": spec.note,
        }
        for spec in MODEL_SPECS.values()
    ]


__all__ = [
    "MODEL_ALIASES",
    "MODEL_QWEN3_TTS",
    "MODEL_SPECS",
    "SPEECH_LANGUAGES",
    "VOICES",
    "describe_models",
    "get_spec",
    "normalize_voice",
]
