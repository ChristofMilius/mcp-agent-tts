"""Backend selection and LFM3 adapter behaviour, with no model server."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from mcp_agent_tts.backends.lfm3.engine import Lfm3Engine
from mcp_agent_tts.backends.registry import (
    BACKEND_CHATTERBOX,
    BACKEND_LFM3,
    BACKEND_QWEN3_TTS,
    get_spec,
    normalize_backend,
    resolve_backend,
    tags_for,
)
from mcp_agent_tts.engine import TtsEngine
from mcp_agent_tts.errors import ToolFault
from mcp_agent_tts.speak import Speaker


def _fake_model_files(tmp_path, stem):
    """Two files good enough for the path checks; no server ever reads them."""
    model = tmp_path / f"{stem}.gguf"
    mmproj = tmp_path / f"{stem}-mmproj.gguf"
    model.write_bytes(b"gguf")
    mmproj.write_bytes(b"gguf")
    return model, mmproj


class _FakeProc:
    """Stand-in for a live llama-server process owned by the engine."""

    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def poll(self):
        return None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout=None) -> int:
        return 0

    def kill(self) -> None:
        self.killed = True


class TestBackendResolution:
    def test_explicit_backend_wins_over_model(self):
        assert resolve_backend(BACKEND_LFM3, "nano", BACKEND_CHATTERBOX) == BACKEND_LFM3

    def test_model_can_infer_backend(self):
        assert resolve_backend(None, "lfm3", BACKEND_CHATTERBOX) == BACKEND_LFM3
        assert (
            resolve_backend(None, "lfm3-abliterated", BACKEND_CHATTERBOX)
            == BACKEND_LFM3
        )
        assert resolve_backend(None, "turbo", BACKEND_CHATTERBOX) == BACKEND_CHATTERBOX

    def test_default_applies_when_nothing_is_named(self):
        assert resolve_backend(None, None, BACKEND_LFM3) == BACKEND_LFM3

    @pytest.mark.parametrize(
        ("alias", "expected"),
        [
            ("cb", BACKEND_CHATTERBOX),
            ("liquid", BACKEND_LFM3),
            ("LFM3-Omni", BACKEND_LFM3),
        ],
    )
    def test_backend_aliases(self, alias, expected):
        assert normalize_backend(alias) == expected
        assert resolve_backend(alias, None, BACKEND_CHATTERBOX) == expected

    def test_model_aliases_are_resolved_by_owner(self):
        assert get_spec("multi", BACKEND_CHATTERBOX).key == "multilingual"
        assert get_spec("omni", BACKEND_LFM3).key == "lfm3"
        assert get_spec("abl", BACKEND_LFM3).key == "lfm3-abliterated"
        assert get_spec("turbo", BACKEND_LFM3) is None

    def test_lfm3_has_no_paralinguistic_tags(self):
        assert tags_for("lfm3", BACKEND_LFM3) == frozenset()
        assert "[laugh]" in tags_for("nano", BACKEND_CHATTERBOX)


class TestDispatcher:
    def test_routes_by_request_and_forwards_knobs(self, cfg, monkeypatch):
        seen = []

        class Recording:
            def synthesize(self, text, model_key, **knobs):
                seen.append((text, model_key, knobs))
                return {"wav": np.zeros(8), "sample_rate": 24000, "device": "fake"}

        engine = TtsEngine(cfg)
        monkeypatch.setattr(engine, "_engine_for", lambda _name: Recording())

        result = engine.synthesize(
            "Hello.", "lfm3", backend=BACKEND_LFM3, voice="female", language="de"
        )
        assert seen == [
            ("Hello.", "lfm3", {"voice": "female", "language": "de"}),
        ]
        assert result["backend"] == BACKEND_LFM3
        assert result["model"] == "lfm3"

    def test_status_invents_no_backends(self, cfg, monkeypatch):
        engine = TtsEngine(cfg)
        monkeypatch.setattr(
            engine,
            "_engine_for",
            lambda name: type(
                "Fake",
                (),
                {"status": lambda self: {"backend": name, "loaded_model": None}},
            )(),
        )
        status = engine.status()
        expected = [BACKEND_CHATTERBOX, BACKEND_LFM3, BACKEND_QWEN3_TTS]
        assert [item["key"] for item in status["backends"]] == expected
        assert set(status["engines"]) == set(expected)

    def test_is_loaded_falls_back_to_status_result(self, cfg):
        engine = TtsEngine(cfg)
        engine._last_backend = BACKEND_LFM3
        engine._engines[BACKEND_LFM3] = type(
            "Fake", (), {"status": lambda self: {"loaded_model": "lfm3"}}
        )()
        assert engine.is_loaded() is True
        engine._engines[BACKEND_LFM3] = type("Fake", (), {"status": lambda self: {}})()
        assert engine.is_loaded() is False


class TestLfm3Engine:
    def test_rejects_reference_clip(self, cfg):
        with pytest.raises(ToolFault) as exc:
            Lfm3Engine(cfg).synthesize("Hello.", "lfm3", reference_clip="voice.wav")
        assert exc.value.reason == "voice_cloning_unsupported"

    def test_rejects_unsupported_voice(self, cfg):
        engine = Lfm3Engine(cfg)
        with pytest.raises(ToolFault) as exc:
            engine._voice("narrator")
        assert exc.value.reason == "unsupported_voice"
        assert engine._voice(" FEMALE ") == "female"

    def test_rejects_unsupported_language(self, cfg):
        engine = Lfm3Engine(cfg)
        with pytest.raises(ToolFault) as exc:
            engine._language("xx")
        assert exc.value.reason == "unsupported_language"
        assert engine._language(" DE ") == "de"

    def test_paths_are_required_before_starting_a_server(self, cfg):
        cfg.lfm3_model = ""
        cfg.lfm3_mmproj = ""
        with pytest.raises(ToolFault) as exc:
            Lfm3Engine(cfg)._paths()
        assert exc.value.reason == "lfm3_not_configured"

    def test_decodes_mono_pcm16_wav(self):
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(np.array([0, 16384, -16384], dtype="<i2").tobytes())
        wav, sample_rate = Lfm3Engine._decode_wav(payload.getvalue())
        assert sample_rate == 24000
        assert wav.dtype == np.float32
        assert float(wav[1]) == pytest.approx(0.5)

    def test_status_reports_both_models_and_the_resident_gguf(self, cfg, monkeypatch):
        cfg.lfm3_model = "Z:/models/base/LFM3-Omni-2B-Q8_0.gguf"
        cfg.lfm3_mmproj = "Z:/models/base/mmproj-LFM3-Omni-2B-F16.gguf"
        cfg.lfm3_abliterated_model = "Z:/models/abliterated/LFM3-AA1o-Q8_0.gguf"
        cfg.lfm3_abliterated_mmproj = "Z:/models/abliterated/mmproj-LFM3-AA1o-BF16.gguf"
        cfg.lfm3_server_port = 9933
        cfg.lfm3_abliterated_server_port = 9934
        engine = Lfm3Engine(cfg)

        # Nothing resident yet: the configured paths are the only thing to report.
        monkeypatch.setattr(engine, "_props", lambda *args, **kwargs: None)
        status = engine.status()
        assert status["model_path"] is None
        assert status["configured_model_path"] == cfg.lfm3_model
        assert set(status["models"]) == {"lfm3", "lfm3-abliterated"}
        assert status["models"]["lfm3"]["port"] == 9933
        assert status["models"]["lfm3-abliterated"]["port"] == 9934
        assert status["resident_models"] == []

        # A server is up and it is serving a *different* GGUF than the .env now
        # asks for -- the case a path swap leaves behind. Status must say so
        # instead of echoing the config and implying the new file is live.
        def props(base_url, timeout=1.0):
            if base_url.endswith(":9933"):
                return {
                    "voices": ["female", "male"],
                    "model_path": "Z:/models/abliterated/LFM3-AA1o-Q8_0.gguf",
                }
            return {
                "voices": ["female", "male"],
                "model_path": cfg.lfm3_abliterated_model,
            }

        monkeypatch.setattr(engine, "_props", props)
        status = engine.status()
        assert status["model_path"] == "Z:/models/abliterated/LFM3-AA1o-Q8_0.gguf"
        assert status["configured_model_path"] == cfg.lfm3_model
        assert status["resident_models"] == ["lfm3", "lfm3-abliterated"]

    def test_each_model_key_uses_its_own_port_and_gguf(self, cfg, tmp_path):
        stock_gguf, stock_mmproj = _fake_model_files(tmp_path, "stock")
        alt_gguf, alt_mmproj = _fake_model_files(tmp_path, "abliterated")
        cfg.lfm3_model = str(stock_gguf)
        cfg.lfm3_mmproj = str(stock_mmproj)
        cfg.lfm3_abliterated_model = str(alt_gguf)
        cfg.lfm3_abliterated_mmproj = str(alt_mmproj)
        cfg.lfm3_server_port = 9933
        cfg.lfm3_abliterated_server_port = 9934
        engine = Lfm3Engine(cfg)

        stock = engine._server(get_spec("lfm3"))
        alt = engine._server(get_spec("abl"))

        assert (stock.port, stock.model) == (9933, stock_gguf)
        assert (alt.port, alt.model) == (9934, alt_gguf)

    def test_refuses_a_resident_server_serving_a_different_gguf(
        self, cfg, monkeypatch, tmp_path
    ):
        model, mmproj = _fake_model_files(tmp_path, "stock")
        cfg.lfm3_model = str(model)
        cfg.lfm3_mmproj = str(mmproj)
        engine = Lfm3Engine(cfg)
        server = engine._server(get_spec("lfm3"))

        monkeypatch.setattr(
            engine,
            "_props",
            lambda *args, **kwargs: {
                "voices": ["female", "male"],
                "model_path": str(tmp_path / "something-else.gguf"),
            },
        )
        with pytest.raises(ToolFault) as exc:
            engine._ensure_server(server)
        assert exc.value.reason == "lfm3_model_mismatch"
        # The fault payload reaches the model, so it must stay path-free.
        assert exc.value.extra["served"] == "something-else.gguf"
        assert exc.value.extra["expected"] == model.name

    def test_reuses_a_resident_server_serving_the_configured_gguf(
        self, cfg, monkeypatch, tmp_path
    ):
        model, mmproj = _fake_model_files(tmp_path, "stock")
        cfg.lfm3_model = str(model)
        cfg.lfm3_mmproj = str(mmproj)
        engine = Lfm3Engine(cfg)
        server = engine._server(get_spec("lfm3"))

        monkeypatch.setattr(
            engine,
            "_props",
            lambda *args, **kwargs: {
                "voices": ["female", "male"],
                "model_path": str(model),
            },
        )
        engine._ensure_server(server)
        assert server.ready is True
        assert server.proc is None

    def test_unload_stops_every_model_it_owns(self, cfg, tmp_path):
        stock_gguf, stock_mmproj = _fake_model_files(tmp_path, "stock")
        alt_gguf, alt_mmproj = _fake_model_files(tmp_path, "abliterated")
        cfg.lfm3_model = str(stock_gguf)
        cfg.lfm3_mmproj = str(stock_mmproj)
        cfg.lfm3_abliterated_model = str(alt_gguf)
        cfg.lfm3_abliterated_mmproj = str(alt_mmproj)
        engine = Lfm3Engine(cfg)
        stock = engine._server(get_spec("lfm3"))
        alt = engine._server(get_spec("abl"))

        stock.proc, stock.pid = _FakeProc(), 111
        alt.proc, alt.pid = _FakeProc(), 222
        result = engine.unload()

        assert result["unloaded"] == ["lfm3", "lfm3-abliterated"]
        assert result["was_loaded"] is True
        assert stock.proc is None and alt.proc is None

    def test_synthesize_uses_fixed_voice_without_reference_audio(
        self, cfg, monkeypatch, tmp_path
    ):
        model, mmproj = _fake_model_files(tmp_path, "stock")
        cfg.lfm3_model = str(model)
        cfg.lfm3_mmproj = str(mmproj)
        engine = Lfm3Engine(cfg)
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(np.zeros(240, dtype="<i2").tobytes())

        monkeypatch.setattr(engine, "_ensure_server", lambda server: None)
        monkeypatch.setattr(
            engine,
            "_post_tts",
            lambda server, text, voice, language: payload.getvalue(),
        )
        result = engine.synthesize("Hello.", "lfm3", voice="female", language="de")
        assert result["voice"] == "female"
        assert result["language"] == "de"
        assert result["backend"] == BACKEND_LFM3
        assert result["reference_clip_used"] is False
        assert result["sample_rate"] == 24000
        assert result["device"] == f"llama-server:{cfg.lfm3_server_port}"

    def test_abliterated_key_reaches_its_own_engine(
        self, cfg, monkeypatch, tmp_path
    ):
        model, mmproj = _fake_model_files(tmp_path, "abliterated")
        cfg.lfm3_abliterated_model = str(model)
        cfg.lfm3_abliterated_mmproj = str(mmproj)
        cfg.lfm3_abliterated_server_port = 9934
        engine = Lfm3Engine(cfg)
        payload = io.BytesIO()
        with wave.open(payload, "wb") as writer:
            writer.setnchannels(1)
            writer.setsampwidth(2)
            writer.setframerate(24000)
            writer.writeframes(np.zeros(240, dtype="<i2").tobytes())

        monkeypatch.setattr(engine, "_ensure_server", lambda server: None)
        monkeypatch.setattr(
            engine,
            "_post_tts",
            lambda server, text, voice, language: payload.getvalue(),
        )
        result = engine.synthesize("Hello.", "abl", voice="male", language="en")
        assert result["model"] == "lfm3-abliterated"
        assert result["device"] == "llama-server:9934"


class TestQwen3Engine:
    def test_language_validation(self, cfg):
        from mcp_agent_tts.backends.qwen3_tts.engine import Qwen3TtsEngine

        engine = Qwen3TtsEngine(cfg)
        assert engine._language(" DE ") == "de"
        with pytest.raises(ToolFault) as exc:
            engine._language("xx")
        assert exc.value.reason == "unsupported_language"

    def test_has_no_fixed_server_voice(self, cfg):
        from mcp_agent_tts.backends.qwen3_tts.engine import Qwen3TtsEngine

        # Base clones from the clip; a voice name is not a server preset.
        assert Qwen3TtsEngine(cfg)._voice("female") is None

    def test_clone_sends_the_clip_and_transcript(self, cfg, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from mcp_agent_tts.backends.qwen3_tts.engine import Qwen3TtsEngine

        clip = tmp_path / "narrator.wav"
        clip.write_bytes(b"RIFF")
        engine = Qwen3TtsEngine(cfg)
        seen = {}

        def fake_transcript(clip_path, **kwargs):
            seen["transcript_for"] = clip_path
            return "hello there"

        def fake_post(_server, text, **kwargs):
            seen["post"] = {"text": text, **kwargs}
            payload = io.BytesIO()
            with wave.open(payload, "wb") as writer:
                writer.setnchannels(1)
                writer.setsampwidth(2)
                writer.setframerate(24000)
                writer.writeframes(np.zeros(240, dtype="<i2").tobytes())
            return payload.getvalue()

        monkeypatch.setattr("mcp_agent_tts.transcribe.ensure_transcript", fake_transcript)
        monkeypatch.setattr(engine, "_server", lambda spec: SimpleNamespace(port=9935))
        monkeypatch.setattr(engine, "_ensure_server", lambda server: None)
        monkeypatch.setattr(engine, "_post_tts", fake_post)

        result = engine.synthesize(
            "Hello.", "qwen3-tts", voice="narrator", reference_clip=str(clip), language="en"
        )

        assert seen["transcript_for"] == clip
        assert seen["post"]["reference_clip"] == clip
        assert seen["post"]["reference_text"] == "hello there"
        assert result["reference_clip_used"] is True
        assert result["reference_text_used"] is True
        assert result["voice"] == "narrator"

    def test_missing_clip_is_reported(self, cfg, tmp_path):
        from mcp_agent_tts.backends.qwen3_tts.engine import Qwen3TtsEngine

        with pytest.raises(ToolFault) as exc:
            Qwen3TtsEngine(cfg).synthesize(
                "Hello.", "qwen3-tts", reference_clip=str(tmp_path / "gone.wav")
            )
        assert exc.value.reason == "reference_clip_not_found"

    def test_clone_request_is_multipart_and_omits_voice(self, cfg, monkeypatch, tmp_path):
        from types import SimpleNamespace

        from mcp_agent_tts.backends.qwen3_tts.engine import Qwen3TtsEngine

        clip = tmp_path / "narrator.wav"
        clip.write_bytes(b"RIFFdata")
        captured = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b"audio"

        def fake_urlopen(request, timeout):
            captured["request"] = request
            return Response()

        monkeypatch.setattr(
            "mcp_agent_tts.backends.qwen3_tts.engine.urllib.request.urlopen",
            fake_urlopen,
        )

        payload = Qwen3TtsEngine(cfg)._post_tts(
            SimpleNamespace(base_url="http://127.0.0.1:9935"),
            "Hello.",
            voice="narrator",
            language="en",
            reference_clip=clip,
            reference_text="hello there",
        )

        assert payload == b"audio"
        request = captured["request"]
        assert request.headers["Content-type"].startswith("multipart/form-data; boundary=")
        body = request.data
        assert b'name="speaker_ref_text"' in body
        assert b"hello there" in body
        assert b'name="speaker_ref"; filename="narrator.wav"' in body
        # A predefined voice cannot be combined with speaker_ref.
        assert b'name="voice"' not in body


class TestSpeakerBackendValidation:
    def test_lfm3_uses_fixed_voice_and_no_clip(self, cfg, fake_engine):
        cfg.lfm3_voice = "female"
        speaker = Speaker(cfg, fake_engine)
        payload = speaker.submit("Hello.", backend=BACKEND_LFM3, voice="male", language="en")
        speaker.wait()
        speaker.stop_worker()

        assert payload["backend"] == BACKEND_LFM3
        assert payload["model"] == "lfm3"
        assert payload["voice"] == "male"
        call = fake_engine.calls[0]
        assert call["backend"] == BACKEND_LFM3
        assert call["voice"] == "male"
        assert "reference_clip" not in call

    def test_lfm3_rejects_reference_clip_before_queueing(self, cfg, fake_engine):
        speaker = Speaker(cfg, fake_engine)
        with pytest.raises(ToolFault) as exc:
            speaker.submit("Hello.", backend=BACKEND_LFM3, reference_clip="narrator.wav")
        assert exc.value.reason == "voice_cloning_unsupported"
        assert fake_engine.calls == []

    def test_lfm3_rejects_chatterbox_model(self, cfg, fake_engine):
        speaker = Speaker(cfg, fake_engine)
        with pytest.raises(ToolFault) as exc:
            speaker.submit("Hello.", backend=BACKEND_LFM3, model="nano")
        assert exc.value.reason == "unknown_model"
        assert fake_engine.calls == []

    def test_unknown_backend_is_reported(self, cfg, fake_engine):
        speaker = Speaker(cfg, fake_engine)
        with pytest.raises(ToolFault) as exc:
            speaker.submit("Hello.", backend="elevenlabs")
        assert exc.value.reason == "unknown_backend"
        assert fake_engine.calls == []
