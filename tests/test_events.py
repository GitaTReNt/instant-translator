"""The data types that flow between pipeline components."""
import pytest

from livesubs.events import FRAME_BYTES, AudioChunk, Caption


def test_an_audio_chunk_knows_its_duration_and_start_from_its_end():
    frame = AudioChunk(b"\x00" * FRAME_BYTES, end=10.0)
    assert frame.duration == pytest.approx(0.02)
    assert frame.start == pytest.approx(9.98)

    # One second of 16 kHz 16-bit audio: the start is the engine's `end - len / 2 / 16000`, exactly.
    second = AudioChunk(b"\x00\x00" * 16000, end=101.0)
    assert second.duration == 1.0
    assert second.start == 100.0

    assert AudioChunk(b"", end=5.0).start == 5.0


def test_a_caption_is_complete_only_when_source_and_translation_are_both_final():
    def caption(src_final, tgt_final):
        return Caption(1, "Hello", 1.0, 2.0, tgt="你好", src_final=src_final, tgt_final=tgt_final)

    assert caption(True, True).complete
    assert not caption(True, False).complete
    assert not caption(False, True).complete
    assert not caption(False, False).complete


def test_a_new_caption_has_final_source_text_and_no_translation():
    caption = Caption(id=3, src="Hello", start=1.0, end=2.0)

    assert caption.tgt is None
    assert caption.tgt_end is None
    assert caption.src_final
    assert not caption.tgt_final
    assert not caption.complete
