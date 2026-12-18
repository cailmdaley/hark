"""Linux ONNX streaming ASR, local Parakeet refiner fallback, and PulseAudio mic tests."""

from types import SimpleNamespace
import numpy as np
import pytest

from hark import cli
from hark.capture import PulseMicSource, SAMPLE_RATE
from hark.live_voice import VoiceTrack
from hark.onnx_asr import OnnxAsr, OnnxStreamingSession, ParakeetRefiner, _normalize_language


class FakeOnlineStream:
    def __init__(self):
        self.options = {}
        self.samples = []
        self.finished = False

    def set_option(self, key, value):
        self.options[key] = value

    def accept_waveform(self, sr, samples):
        assert sr == SAMPLE_RATE
        self.samples.append(np.array(samples, dtype=np.float32))

    def input_finished(self):
        self.finished = True


class FakeOnlineRecognizer:
    def __init__(self, script):
        self.script = list(script)
        self.stream = None
        self.tokens = []
        self.timestamps = []
        self.ready = 0

    def create_stream(self):
        self.stream = FakeOnlineStream()
        return self.stream

    def is_ready(self, stream):
        return self.ready > 0

    def decode_stream(self, stream):
        self.ready -= 1
        if self.script:
            toks, times = self.script.pop(0)
            self.tokens.extend(toks)
            self.timestamps.extend(times)

    def get_result_all(self, stream):
        return SimpleNamespace(tokens=list(self.tokens), timestamps=list(self.timestamps), start_time=0.0)


def test_onnx_streaming_session_emits_incremental_tokens_and_tracks_mel_offset():
    rec = FakeOnlineRecognizer([
        ([" Hel", "lo"], [0.2, 0.36]),
        ([" world"], [0.8]),
    ])
    asr = OnnxAsr(rec)
    session = asr.create_speaker_streaming_session(None, language="en-US")
    assert rec.stream.options == {"language": "en"}

    rec.ready = 1
    deltas = session.feed(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
    assert session._mel_offset == 50
    assert len(deltas) == 1
    assert deltas[0].speaker == "speaker_0"
    assert [(t.text, round(t.start, 2), round(t.end, 2)) for t in deltas[0].tokens] == [
        (" Hel", 0.2, 0.36),
        ("lo", 0.36, 0.44),
    ]

    rec.ready = 1
    deltas = session.feed(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), final=True)
    assert rec.stream.finished
    assert session._mel_offset == 100
    assert [(t.text, round(t.start, 2), round(t.end, 2)) for t in deltas[0].tokens] == [
        (" world", 0.8, 0.88),
    ]


def test_voice_track_works_with_onnx_asr_and_parakeet_refiner():
    rec = FakeOnlineRecognizer([([" hel", "lo"], [0.3, 0.4])])
    asr = OnnxAsr(rec)
    calls = []

    class FakeOfflineStream:
        def __init__(self):
            self.result = SimpleNamespace(text="  Hello there.  ")

        def accept_waveform(self, sr, samples):
            calls.append((sr, len(samples)))

    class FakeOfflineRecognizer:
        def create_stream(self):
            return FakeOfflineStream()

        def decode_stream(self, stream):
            pass

    refiner = ParakeetRefiner(FakeOfflineRecognizer())
    track = VoiceTrack("mic", asr, None, speaker_label=lambda s: "S1", gap=1.0, refiner=refiner)
    rec.ready = 1
    track.feed(np.full(int(0.5 * SAMPLE_RATE), 0.02, dtype=np.float32))
    track.feed(np.zeros(int(3.0 * SAMPLE_RATE), dtype=np.float32))
    out = track.flush(force=True)
    assert len(out) == 1
    assert out[0].text == "Hello there."
    assert calls and calls[0][0] == SAMPLE_RATE


def test_pulse_mic_source_builds_parec_command_without_stall_timeout():
    src = PulseMicSource()
    assert src.name == "mic"
    assert src.stall_sec is None
    assert src.command[:5] == ["parec", "--raw", "--format=s16le", f"--rate={SAMPLE_RATE}", "--channels=1"]
    assert PulseMicSource("rex_microphone").command[-1] == "--device=rex_microphone"


def test_normalize_language():
    assert _normalize_language(None) is None
    assert _normalize_language("auto") is None
    assert _normalize_language("en-US") == "en"
    assert _normalize_language("fr_FR") == "fr"


def test_load_refiner_falls_back_to_local_onnx_when_no_operator_module(tmp_path, monkeypatch):
    from hark import live_voice, onnx_asr

    monkeypatch.delenv("HARK_VOICE_EAR", raising=False)
    monkeypatch.setattr(live_voice.Path, "expanduser", lambda self: tmp_path / "missing_voice_ear.py")
    monkeypatch.setattr(onnx_asr, "load_local_refiner", lambda language=None: (lambda pcm: "local-parakeet"))
    refiner = live_voice.load_refiner(language="en-US")
    assert refiner(np.zeros(1600, dtype=np.float32)) == "local-parakeet"


def test_device_capture_available_uses_pulse_on_linux(monkeypatch):
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli, "_pulse_available", lambda: True)
    assert cli._device_capture_available() is True
    monkeypatch.setattr(cli, "_pulse_available", lambda: False)
    assert cli._device_capture_available() is False


def test_long_delivery_quiet_caps_run_wait_and_trims_trailing_silence():
    rec = FakeOnlineRecognizer([([" hel", "lo"], [0.3, 0.4])])
    asr = OnnxAsr(rec)
    seen = []
    track = VoiceTrack("mic", asr, None, speaker_label=lambda _: "me", gap=15.0,
                       refiner=lambda samples: seen.append(len(samples)) or "Hello.")
    rec.ready = 1
    track.feed(np.full(int(0.5 * SAMPLE_RATE), 0.02, dtype=np.float32))
    track.feed(np.zeros(int(10.5 * SAMPLE_RATE), dtype=np.float32))
    out = track.flush()
    assert len(out) == 1 and out[0].text == "Hello."
    # Trailing silence is trimmed rather than passing 10+ s of silence to the refiner.
    assert seen and seen[0] < int(2.0 * SAMPLE_RATE)
