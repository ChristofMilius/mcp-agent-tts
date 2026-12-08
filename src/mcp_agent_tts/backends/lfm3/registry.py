"""
lfm3 registry — the models and their fixed controls
===================================================
LFM3-Omni-2B speaks with one of two built-in voices. There is no documented
reference-audio voice-cloning hook, so this registry deliberately exposes
`female` and `male` only. Speech languages come from the official model card.

Two GGUFs are wired: the stock LFM3-Omni-2B and an abliterated checkpoint of the
same architecture and quantization (community build AA1o). They differ only in
weights, so they share every rule below: voices, languages and knobs. Each is
selected by its own model key and runs on its own port.
"""

from __future__ import annotations

from mcp_agent_tts.backends.chatterbox.registry import ModelSpec

MODEL_LFM3 = "lfm3"
MODEL_LFM3_ABLITERATED = "lfm3-abliterated"

#: Speech locales from the LFM3-Omni-2B model card. Codes are the ISO 639-1
#: spellings llama.cpp's /tts endpoint expects; both English locales map to en.
SPEECH_LANGUAGES: dict[str, str] = {
    "ar": "Arabic",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English (American or British)",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "es": "Spanish",
    "sv": "Swedish",
    "tr": "Turkish",
    "zh": "Chinese",
}

VOICES: tuple[str, ...] = ("female", "male")

MODEL_SPECS: dict[str, ModelSpec] = {
    MODEL_LFM3: ModelSpec(
        key=MODEL_LFM3,
        label="LFM3-Omni-2B",
        module="mcp_agent_tts.backends.lfm3.engine",
        attr="Lfm3Engine",
        params="2.17B",
        languages="18 speech languages (incl. de, fr, es, zh)",
        stock_voice=True,
        honored_knobs=frozenset({"voice", "language"}),
        defaults={"voice": "male", "language": "en"},
        note=(
            "Liquid AI's omni model, rendered through llama.cpp's resident "
            "/tts endpoint. Fixed female/male voices; no voice cloning."
        ),
    ),
    MODEL_LFM3_ABLITERATED: ModelSpec(
        key=MODEL_LFM3_ABLITERATED,
        label="LFM3-Omni-2B (abliterated)",
        module="mcp_agent_tts.backends.lfm3.engine",
        attr="Lfm3Engine",
        params="2.17B",
        languages="18 speech languages (incl. de, fr, es, zh)",
        stock_voice=True,
        honored_knobs=frozenset({"voice", "language"}),
        defaults={"voice": "male", "language": "en"},
        note=(
            "The same model card and quantization with refusal directions "
            "ablated (community checkpoint AA1o). Rendered through its own "
            "resident llama-server; voices and languages are unchanged."
        ),
    ),
}

MODEL_ALIASES = {
    "lfm3-omni": MODEL_LFM3,
    "lfm3-omni-2b": MODEL_LFM3,
    "omni": MODEL_LFM3,
    "liquid": MODEL_LFM3,
    "abl": MODEL_LFM3_ABLITERATED,
    "abliterated": MODEL_LFM3_ABLITERATED,
    "aa1o": MODEL_LFM3_ABLITERATED,
    "lfm3-aa1o": MODEL_LFM3_ABLITERATED,
}


def get_spec(model_key: str | None):
    """Look up the LFM3 model spec, tolerating obvious aliases."""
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
            "requires_reference_clip": False,
            "voices": list(VOICES),
            "note": spec.note,
        }
        for spec in MODEL_SPECS.values()
    ]


__all__ = [
    "MODEL_ALIASES",
    "MODEL_LFM3",
    "MODEL_LFM3_ABLITERATED",
    "MODEL_SPECS",
    "SPEECH_LANGUAGES",
    "VOICES",
    "describe_models",
    "get_spec",
    "normalize_voice",
]
