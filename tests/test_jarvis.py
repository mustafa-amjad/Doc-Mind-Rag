"""The voice view's clips: only a real WAV the browser sent is passed on to Whisper."""
import base64
import io
import wave

from docmind.jarvis import MAX_CLIP_BYTES, clip_from_event


def tiny_wav() -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(b"\x00\x00" * 1600)
    return out.getvalue()


def test_wav_clip_is_decoded():
    audio = tiny_wav()
    assert clip_from_event({"id": 1, "wav": base64.b64encode(audio).decode()}) == audio


def test_not_a_clip_gives_nothing():
    assert clip_from_event(None) == b""
    assert clip_from_event({"id": 1}) == b""
    assert clip_from_event({"id": 1, "wav": "not base64!"}) == b""
    assert clip_from_event({"id": 1, "wav": base64.b64encode(b"hello").decode()}) == b""  # not a WAV


def test_oversized_clip_is_refused():
    big = b"RIFF" + b"\x00" * (MAX_CLIP_BYTES + 1)
    assert clip_from_event({"id": 1, "wav": base64.b64encode(big).decode()}) == b""


def test_stop_words_stop_but_questions_go_through():
    from docmind.jarvis import is_stop_command
    for said in ("Stop.", "stop it", "Okay, stop.", "That's enough.", "Stop talking please", "Wait", "Never mind."):
        assert is_stop_command(said), said
    for said in ("Do gift cards expire?", "Stop orders: how do they work for pickup items?", "When does the warehouse close?"):
        assert not is_stop_command(said), said
