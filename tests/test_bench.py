"""The offline bench: exact times on a frozen clock, the metrics on hand-written revisions, the command line."""
import json
import logging
import sys
import threading
import types
import wave

import numpy as np
import pytest

from livesubs import bench, engine, settings
from livesubs.clock import SimClock
from livesubs.events import AudioChunk, Caption, Transcript, Word
from livesubs.settings import DEFAULTS
from livesubs.translators import DeepLClient

SR = 16000


def noise(amplitude, seconds, seed):
    rng = np.random.default_rng(seed)
    return (np.clip(rng.normal(0, amplitude, int(SR * seconds)), -1, 1) * 32767).astype(np.int16)


def write_wav(path, *parts):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(np.concatenate(parts).tobytes())
    return str(path)


@pytest.fixture
def wav(tmp_path):
    """4.7 s: 1.0 s quiet, 1.5 s loud, 1.0 s quiet, 1.2 s loud. Quiet first: the VAD calibrates on the first second."""
    return write_wav(
        tmp_path / "lecture.wav", noise(0.001, 1.0, 1), noise(0.1, 1.5, 2), noise(0.001, 1.0, 3), noise(0.1, 1.2, 4)
    )


# What was "said" in that file, as positions in the recording.
SCRIPT = {
    "cost_s": 0.5,
    "cost_rtf": 0.0,
    "segments": [
        {"start": 1.0, "end": 2.5, "text": " Hello everyone.",
         "words": [[" Hello", 1.0, 1.6], [" everyone.", 1.6, 2.5]]},
        {"start": 3.5, "end": 4.7, "text": " Let us begin.",
         "words": [[" Let", 3.5, 3.8], [" us", 3.8, 4.0], [" begin.", 4.0, 4.7]]},
    ],
}
NO_WORDS = dict(SCRIPT, segments=[{k: v for k, v in s.items() if k != "words"} for s in SCRIPT["segments"]])
SETTINGS = dict(DEFAULTS, low_power_mode=False)  # the VAD settings as saved: 600 ms / 350 ms


def frozen(seconds=0.0):
    """A timer that stands still: the simulated clock then moves only through sleep()."""
    return lambda: seconds


class FakeTimer:
    """Stands in for time.perf_counter: time passes only when a test double spends it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def spend(self, seconds):
        self.t += seconds


class SlowTranslator:
    """Looks like a translator that computed for `cost` seconds."""

    def __init__(self, timer, cost):
        self.timer = timer
        self.cost = cost

    def translate(self, text, context=""):
        self.timer.spend(self.cost)
        return "译：" + text


class EveryN:
    """A chunker that closes a chunk after every n frames, whatever is in them."""

    def __init__(self, n):
        self.n = n
        self.held = []

    def process(self, pcm16):
        self.held.append(pcm16)
        if len(self.held) < self.n:
            return None
        done = b"".join(self.held)
        self.held = []
        return done


class FlushingRecognizer:
    """One final transcript per chunk, and one more when the audio ends, like a streaming recognizer."""

    def __init__(self):
        self.heard_until = 0.0

    def accept(self, audio):
        self.heard_until = audio.end
        yield Transcript(" a b.", origin=audio.start, start=0.0, end=audio.duration, audio_end=audio.end)

    def flush(self):
        yield Transcript(" tail.", origin=self.heard_until, start=0.0, end=0.5, audio_end=self.heard_until + 0.5)


def times(report, *keys):
    return [tuple(row[k] for k in keys) for row in report["captions"]]


# ------------------------------------------------- reference runs, frozen clock

@pytest.mark.parametrize("script", [SCRIPT, NO_WORDS], ids=["word times", "no word times"])
def test_a_frozen_clock_gives_the_exact_time_of_every_caption(wav, script):
    report = bench.run_bench(wav, SETTINGS, script=script, timer=frozen())

    # The VAD closes an utterance 0.34 s after its last word; the scripted recognizer then takes 0.5 s.
    assert times(report, "start_s", "end_s", "audio_end_s", "first_at_s", "src_at_s") == [
        (1.0, 2.5, 2.84, 3.34, 3.34),
        (3.5, 4.7, 5.04, 5.54, 5.54),
    ]
    assert [row["src"] for row in report["captions"]] == ["Hello everyone.", "Let us begin."]
    assert report["clock"] == "simulated"
    assert report["audio"] == {"path": "lecture.wav", "duration_s": 4.7, "tail_silence_s": 0.85}
    assert report["run"]["captioned_until_s"] == 4.7
    summary = report["summary"]
    assert summary["captions"] == 2
    assert summary["source_lag_s"]["n"] == 54  # 30 + 24 slices of 50 ms
    assert summary["after_last_word_s"] == {"n": 2, "mean": 0.84, "p50": 0.84, "p90": 0.84, "p95": 0.84, "max": 0.84}
    assert summary["wait_for_audio_s"]["mean"] == 0.34
    assert summary["recognize_s"]["mean"] == 0.5
    if script is SCRIPT:
        assert summary["word_lag_s"] == {"n": 5, "mean": 1.88, "p50": 1.74, "p90": 2.22, "p95": 2.28, "max": 2.34}
    else:
        assert summary["word_lag_s"] is None  # nothing to say about words the recognizer did not time


def test_a_run_without_translation_reports_no_translation_figures(wav):
    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, timer=frozen())

    assert report["pipeline"]["translator"] == {"name": "none"}
    assert [(row["tgt_at_s"], row["tgt_lag_s"], row["tgt"]) for row in report["captions"]] == [(None, None, None)] * 2
    assert report["summary"]["translation_lag_s"] is None
    assert report["summary"]["translate_s"] is None
    assert report["summary"]["failed_translations"] == 0
    # Each caption still went out twice, as in the app; the second revision carries an empty translation.
    assert [[rev["tgt_final"] for rev in row["revisions"]] for row in report["captions"]] == [[False, True]] * 2


def test_a_recognizer_slower_than_the_speech_shows_up_as_a_growing_backlog(wav):
    report = bench.run_bench(wav, SETTINGS, script=dict(SCRIPT, cost_s=3.0), timer=frozen())

    # The second utterance was complete at 5.04 s but had to wait until the first was done at 5.84 s.
    assert times(report, "audio_end_s", "src_at_s") == [(2.84, 5.84), (5.04, 8.84)]
    # It came out after the file had ended, and still was not closed by the end of the audio.
    assert report["summary"]["closed_by_flush"] == 0
    assert report["summary"]["recognize_s"]["max"] == 3.8


def test_translate_cost_stands_in_for_a_translator_that_takes_that_long(wav):
    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, translate_cost_s=0.4, timer=frozen())

    assert times(report, "src_at_s", "tgt_at_s") == [(3.34, 3.74), (5.54, 5.94)]
    assert [row["tgt"] for row in report["captions"]] == ["Hello everyone.", "Let us begin."]  # the text, unchanged
    assert report["pipeline"]["translator"] == {"name": "FixedCostTranslator", "cost_s": 0.4}
    assert report["summary"]["translate_s"]["mean"] == 0.4
    assert report["summary"]["translation_lag_s"]["n"] == 54
    assert report["summary"]["failed_translations"] == 0


def test_time_a_translator_spends_computing_is_measured_on_the_simulated_clock(wav):
    timer = FakeTimer()

    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, translator=SlowTranslator(timer, 0.2), timer=timer)

    assert times(report, "src_at_s", "tgt_at_s") == [(3.34, 3.54), (5.54, 5.74)]
    assert [row["tgt"] for row in report["captions"]] == ["译：Hello everyone.", "译：Let us begin."]
    assert times(report, "src_lag_s", "tgt_lag_s") == [(1.59, 1.79), (1.44, 1.64)]
    assert report["summary"]["translate_s"] == {"n": 2, "mean": 0.2, "p50": 0.2, "p90": 0.2, "p95": 0.2, "max": 0.2}
    assert report["pipeline"]["translator"] == {"name": "SlowTranslator"}


def test_the_default_settings_are_measured_in_low_power_mode_as_the_app_runs_them(wav):
    report = bench.run_bench(wav, dict(DEFAULTS), script=SCRIPT, timer=frozen())

    # engine_config_from_settings is in the path: 900 ms / 450 ms, and with those the VAD loses
    # the second utterance of this file. The bench shows that; it does not paper over it.
    assert report["config"]["min_chunk_ms"] == 900 and report["config"]["max_sil_ms"] == 450
    assert report["audio"]["tail_silence_s"] == 0.95
    assert report["summary"]["captions"] == 1
    assert report["run"]["captioned_until_s"] == 2.5
    assert "1 captions; speech captioned up to 2.5 s of 4.7 s" in bench.format_table(report)


# --------------------------------------------------------- the scripted recognizer

RECORDING_STARTS = 100.0  # clock time of the first sample


def scripted(segments, **cost):
    clock = SimClock(timer=frozen())
    source = types.SimpleNamespace(epoch=RECORDING_STARTS)
    return bench.ScriptedRecognizer(segments, clock, source, **cost), clock


def audio(start, end):
    """The audio between two positions in the recording, as a chunk on the clock."""
    return AudioChunk(b"\x00\x00" * round((end - start) * SR), end=RECORDING_STARTS + end)


def test_a_scripted_segment_is_recognized_by_the_first_chunk_that_reaches_its_end_and_not_before():
    recognizer, _ = scripted(SCRIPT["segments"])

    early = list(recognizer.accept(audio(0.5, 2.25)))  # holds most of the first sentence, but not its end
    first = list(recognizer.accept(audio(1.0, 2.5)))
    again = list(recognizer.accept(audio(1.0, 2.5)))
    second = list(recognizer.accept(audio(3.0, 5.0)))

    assert early == [] and again == []  # never before it was spoken, and only once
    assert [t.text for t in first] == [" Hello everyone."]
    assert [t.text for t in second] == [" Let us begin."]
    # Times are relative to the chunk, like a real recognizer's; origin and audio_end are the chunk's.
    assert (first[0].origin, first[0].start, first[0].end, first[0].audio_end) == (101.0, 0.0, 1.5, 102.5)
    assert (second[0].origin, second[0].start, second[0].audio_end) == (103.0, 0.5, 105.0)
    assert second[0].end == pytest.approx(1.7)
    assert first[0].final and second[0].final
    assert list(recognizer.flush()) == []


def test_a_chunk_that_reaches_the_end_of_several_segments_gives_them_in_the_order_they_ended():
    recognizer, _ = scripted(list(reversed(NO_WORDS["segments"])))

    both = list(recognizer.accept(audio(0.0, 5.0)))

    assert [(t.text, t.start, t.end) for t in both] == [(" Hello everyone.", 1.0, 2.5), (" Let us begin.", 3.5, 4.7)]
    assert both[0].words == ()


def test_scripted_word_times_move_with_their_segment():
    recognizer, _ = scripted(SCRIPT["segments"])

    (transcript,) = recognizer.accept(audio(0.5, 3.0))

    assert (transcript.start, transcript.end) == (0.5, 2.0)
    assert [word.text for word in transcript.words] == [" Hello", " everyone."]
    hello, everyone = transcript.words
    assert (hello.start, hello.end) == (0.5, pytest.approx(1.1))
    assert (everyone.start, everyone.end) == (pytest.approx(1.1), 2.0)


def test_the_scripted_cost_is_spent_on_every_chunk_whether_or_not_it_holds_speech():
    recognizer, clock = scripted(SCRIPT["segments"], cost_s=0.5, cost_rtf=0.25)

    assert list(recognizer.accept(audio(0.0, 0.8))) == []  # nothing recognized: it still had to listen
    assert clock.now() == 0.7  # 0.5 + 0.25 * 0.8 s of audio

    assert len(list(recognizer.accept(audio(1.0, 3.0)))) == 1
    assert clock.now() == 1.7  # + 0.5 + 0.25 * 2.0
    assert recognizer.options == {"cost_s": 0.5, "cost_rtf": 0.25}


def test_a_script_key_this_version_does_not_know_is_refused(wav):
    with pytest.raises(ValueError, match="unknown key in the script: streaming"):
        bench.run_bench(wav, SETTINGS, script=dict(SCRIPT, streaming={"lookahead_s": 0.3}))


def test_the_word_tap_hands_transcripts_on_unchanged_and_lazily_and_notes_each_word_once():
    events = []
    clock = SimClock(timer=frozen())

    class Inner:
        """A streaming recognizer: the open segment is repeated, longer, until it is final."""

        def accept(self, chunk):
            for n, (words, final) in enumerate([
                ((Word(" one", 0.0, 0.4),), False),
                ((Word(" one", 0.0, 0.4), Word(" two.", 0.5, 0.9)), True),
                ((Word(" three", 1.0, 1.2), Word(" ?", None, None)), True),
            ]):
                events.append(f"decode {n}")
                clock.sleep(1.0)
                yield Transcript("", origin=50.0, start=0.0, end=1.0, audio_end=51.0, final=final, words=words)

        def flush(self):
            return iter(())

    tap = bench._WordTap(Inner(), clock)

    stream = tap.accept(AudioChunk(b"\x00" * 640, end=51.0))
    assert events == []  # nothing is decoded before it is asked for
    for transcript in stream:
        events.append(f"got {len(transcript.words)}")

    assert events == ["decode 0", "got 1", "decode 1", "got 2", "decode 2", "got 2"]
    # (spoken at, first given at): " one" keeps the time it was first given; the untimed token is left out.
    assert tap.words == [(50.0, 1.0), (50.5, 2.0), (51.0, 3.0)]
    assert list(tap.flush()) == []


# --------------------------------------------------------------------- summarise

def test_a_caption_that_grows_is_charged_for_each_stretch_of_speech_when_it_appeared():
    # One id: tentative growth, the commit, and a translation that arrives later.
    revisions = [
        Caption(1, "hello", 10.0, 10.5, src_final=False, audio_end=10.7, emitted_at=10.9),
        Caption(1, "hello every", 10.0, 11.0, src_final=False, audio_end=11.2, emitted_at=11.4),
        Caption(1, "Hello everyone.", 10.0, 11.5, src_final=True, audio_end=11.8, emitted_at=12.0),
        Caption(1, "Hello everyone.", 10.0, 11.5, tgt="大家好。", src_final=True, tgt_final=True, tgt_end=11.5,
                audio_end=11.8, emitted_at=12.6),
    ]

    rows, summary = bench.summarise(revisions, epoch=10.0)

    (row,) = rows
    assert row["src_lag_s"] == 0.683  # the three half seconds waited 0.65, 0.65 and 0.75 s on average
    assert row["tgt_lag_s"] == 1.85
    assert (row["first_at_s"], row["src_at_s"], row["tgt_at_s"]) == (0.9, 2.0, 2.6)
    assert (row["start_s"], row["end_s"], row["audio_end_s"]) == (0.0, 1.5, 1.8)
    assert (row["src"], row["tgt"]) == ("Hello everyone.", "大家好。")
    assert row["revisions"] == [
        {"at_s": 0.9, "end_s": 0.5, "audio_end_s": 0.7, "tgt_end_s": None, "src_final": False, "tgt_final": False},
        {"at_s": 1.4, "end_s": 1.0, "audio_end_s": 1.2, "tgt_end_s": None, "src_final": False, "tgt_final": False},
        {"at_s": 2.0, "end_s": 1.5, "audio_end_s": 1.8, "tgt_end_s": None, "src_final": True, "tgt_final": False},
        {"at_s": 2.6, "end_s": 1.5, "audio_end_s": 1.8, "tgt_end_s": 1.5, "src_final": True, "tgt_final": True},
    ]
    assert summary["after_first_word_s"]["mean"] == 0.9
    assert summary["after_last_word_s"]["mean"] == 0.5
    assert summary["translate_s"]["mean"] == 0.6

    # The order in which a sink received the revisions does not matter.
    assert bench.summarise(list(reversed(revisions)), epoch=10.0) == (rows, summary)


# Two ids: a tentative line that already holds the next sentence's first word, then the commit,
# a new id, a preview translation and the final ones.
TWO_IDS = [
    Caption(1, "hello every", 10.0, 10.5, src_final=False, audio_end=10.8, emitted_at=10.9),
    Caption(1, "hello everyone today", 10.0, 11.5, src_final=False, audio_end=11.8, emitted_at=11.9),
    Caption(1, "Hello everyone.", 10.0, 11.0, src_final=True, audio_end=12.3, emitted_at=12.4),
    Caption(2, "today we", 11.2, 12.0, src_final=False, audio_end=12.3, emitted_at=12.4),
    Caption(1, "Hello everyone.", 10.0, 11.0, tgt="大家好。", src_final=True, tgt_final=True, tgt_end=11.0,
            audio_end=12.3, emitted_at=12.8),
    Caption(2, "today we begin", 11.2, 12.5, src_final=False, audio_end=12.8, emitted_at=12.9),
    Caption(2, "today we begin", 11.2, 12.5, src_final=False, tgt="今天我们", tgt_end=12.0,
            audio_end=12.8, emitted_at=13.1),
    Caption(2, "Today we begin.", 11.2, 12.5, src_final=True, tgt="今天我们", tgt_end=12.0,
            audio_end=13.6, emitted_at=13.7),
    Caption(2, "Today we begin.", 11.2, 12.5, tgt="今天我们开始。", src_final=True, tgt_final=True, tgt_end=12.5,
            audio_end=13.6, emitted_at=14.0),
]
# (spoken at, given by the recognizer at) for: hello, every(one), today, we, begin
TWO_IDS_WORDS = [(10.0, 10.9), (10.4, 10.9), (11.2, 11.9), (11.7, 12.4), (12.1, 12.9)]


def test_speech_counts_as_shown_when_it_first_appeared_under_whichever_caption_id():
    rows, summary = bench.summarise(TWO_IDS, epoch=10.0, words=TWO_IDS_WORDS)

    one, two = rows
    # "today" was on screen at 11.9 inside caption 1's tentative line, half a second before caption 2 existed.
    assert (two["first_at_s"], two["src_at_s"], two["tgt_at_s"]) == (1.9, 3.7, 4.0)
    assert (one["first_at_s"], one["src_at_s"], one["tgt_at_s"]) == (0.9, 2.4, 2.8)
    assert summary["after_first_word_s"] == {"n": 2, "mean": 0.8, "p50": 0.8, "p90": 0.88, "p95": 0.89, "max": 0.9}
    assert (one["src_lag_s"], two["src_lag_s"]) == (0.9, 0.627)
    # The preview covered caption 2 up to 12.0 from 13.1; the rest waited for the final translation at 14.0.
    assert (one["tgt_lag_s"], two["tgt_lag_s"]) == (2.3, 1.596)
    assert summary["word_lag_s"] == {"n": 5, "mean": 0.72, "p50": 0.7, "p90": 0.86, "p95": 0.88, "max": 0.9}
    assert summary["source_lag_s"]["n"] == 46 and summary["translation_lag_s"]["n"] == 46
    assert summary["captions"] == 2
    assert summary["closed_by_flush"] == 0 and summary["failed_translations"] == 0


def test_a_caption_closed_only_by_the_end_of_the_audio_is_marked_and_left_out_of_what_the_end_decides():
    rows, summary = bench.summarise(TWO_IDS, epoch=10.0, words=TWO_IDS_WORDS, flushed={2})

    assert [row["closed_by_flush"] for row in rows] == [False, True]
    assert summary["closed_by_flush"] == 1
    assert summary["after_last_word_s"]["n"] == 1 and summary["wait_for_audio_s"]["n"] == 1
    assert summary["translation_lag_s"]["n"] == 20  # caption 1 only
    # What does not depend on where the audio ended still counts both captions.
    assert summary["source_lag_s"]["n"] == 46
    assert summary["recognize_s"]["n"] == 2 and summary["after_first_word_s"]["n"] == 2
    assert rows[1]["tgt_lag_s"] == 1.596


def test_without_translation_the_translation_figures_are_null_even_if_revisions_carry_text():
    rows, summary = bench.summarise(TWO_IDS, epoch=10.0, translated=False)

    assert [(row["tgt_at_s"], row["tgt_lag_s"], row["tgt"]) for row in rows] == [(None, None, None)] * 2
    assert summary["translation_lag_s"] is None and summary["translate_s"] is None
    assert summary["failed_translations"] == 0
    assert summary["source_lag_s"]["n"] == 46


def test_caption_text_can_be_left_out_of_the_rows():
    rows, _ = bench.summarise(TWO_IDS, epoch=10.0, include_text=False)

    assert all("src" not in row and "tgt" not in row for row in rows)
    assert rows[1]["tgt_at_s"] == 4.0


def test_a_first_revision_of_one_word_with_no_length_still_counts():
    # What a streaming recognizer gives for a single-token first word: start == end.
    first = Caption(1, "Good", 0.84, 0.84, src_final=False, audio_end=1.2, emitted_at=1.241)
    final = Caption(1, "Good.", 0.84, 0.84, src_final=True, audio_end=2.0, emitted_at=2.1)

    rows, summary = bench.summarise([first, final], epoch=0.0, translated=False, words=[(0.84, 1.241)])

    assert rows[0]["first_at_s"] == 1.241
    assert summary["word_lag_s"] == {"n": 1, "mean": 0.401, "p50": 0.401, "p90": 0.401, "p95": 0.401, "max": 0.401}
    assert summary["after_first_word_s"]["max"] == 0.401
    assert summary["source_lag_s"] == summary["word_lag_s"]


def test_the_first_word_of_a_caption_says_when_it_appeared_even_if_no_slice_of_speech_does():
    # The same first revision, but the caption went on to have a length: no 50 ms slice of it lies
    # inside a revision of no length, so only the word's own time says the caption appeared at 1.241.
    first = Caption(1, "Good", 0.84, 0.84, src_final=False, audio_end=1.2, emitted_at=1.241)
    final = Caption(1, "Good day.", 0.84, 1.5, src_final=True, audio_end=2.0, emitted_at=2.1)
    words = [(0.84, 1.241), (1.2, 2.1)]

    rows, summary = bench.summarise([first, final], epoch=0.0, translated=False, words=words)

    assert (rows[0]["first_at_s"], rows[0]["src_at_s"]) == (1.241, 2.1)
    assert summary["after_first_word_s"]["max"] == 0.401
    assert summary["source_lag_s"]["max"] > 1.2  # every slice of the speech itself waited for the final text

    # Without word times the caption can only be said to have appeared with its final text.
    rows, _ = bench.summarise([first, final], epoch=0.0, translated=False)
    assert rows[0]["first_at_s"] == 2.1


def test_a_caption_that_never_became_final_gets_no_row_and_no_input_gives_null_statistics():
    tentative = Caption(1, "Good", 0.5, 0.9, src_final=False, audio_end=1.2, emitted_at=1.3)

    rows, summary = bench.summarise([tentative], epoch=0.0)
    assert rows == [] and summary["captions"] == 0

    rows, summary = bench.summarise([], epoch=0.0)
    assert rows == []
    assert summary == {
        "captions": 0, "closed_by_flush": 0, "failed_translations": 0,
        "word_lag_s": None, "source_lag_s": None, "translation_lag_s": None,
        "after_first_word_s": None, "after_last_word_s": None, "wait_for_audio_s": None,
        "recognize_s": None, "translate_s": None,
    }


def test_a_word_that_begins_where_the_previous_caption_ends_is_charged_to_its_own_caption():
    a = Caption(1, "A.", 1.0, 2.0, audio_end=3.0, emitted_at=3.5)
    b = Caption(2, "B.", 2.0, 2.5, audio_end=3.0, emitted_at=4.5)

    # "B." begins at 2.0, which caption 1 also covers, but the recognizer gave it only at 4.5.
    rows, summary = bench.summarise([a, b], epoch=0.0, translated=False, words=[(1.0, 3.5), (2.0, 4.5)])

    assert [row["first_at_s"] for row in rows] == [3.5, 4.5]
    assert summary["word_lag_s"]["max"] == 2.5
    assert summary["after_first_word_s"]["max"] == 2.5


# ------------------------------------------------------------ failed translations

def test_the_failure_marker_is_what_the_translation_clients_really_return():
    # No key, so no request is made; the constant in bench.py cannot drift from the clients.
    assert DeepLClient("").translate("x").startswith(bench.FAILED_PREFIX)


def test_translations_that_failed_are_counted_and_not_measured(wav):
    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, translator=DeepLClient(""), timer=frozen())

    assert report["summary"]["failed_translations"] == 2
    assert report["summary"]["translation_lag_s"] is None and report["summary"]["translate_s"] is None
    assert [row["tgt_lag_s"] for row in report["captions"]] == [None, None]
    assert report["pipeline"]["translator"]["name"] == "DeepLClient"
    assert "2 failed translations" in bench.format_table(report)


def test_an_empty_translation_of_a_caption_counts_as_failed(wav):
    class Silent:
        def translate(self, text, context=""):
            return ""

    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, translator=Silent(), timer=frozen())

    assert report["summary"]["failed_translations"] == 2
    assert report["summary"]["translation_lag_s"] is None


# -------------------------------------------------------------------- the report

def test_the_report_names_the_four_parts_that_ran_and_what_each_ran_with(wav):
    report = bench.run_bench(wav, SETTINGS, script=SCRIPT, translate_cost_s=0.1, timer=frozen())

    assert report["pipeline"] == {
        "chunker": {"name": "EnergyVadChunker", "min_chunk_ms": 600, "max_sil_ms": 350, "thresh_mult": 2.5},
        "recognizer": {"name": "ScriptedRecognizer", "cost_s": 0.5, "cost_rtf": 0.0},
        "segmenter": {"name": "WordGroupSegmenter"},
        "translator": {"name": "FixedCostTranslator", "cost_s": 0.1},
    }
    table = bench.format_table(report).splitlines()
    assert table[:4] == [
        "lecture.wav  4.7 s (+0.85 s silence)   clock: simulated",
        "recognizer: ScriptedRecognizer (cost_s=0.5, cost_rtf=0.0)",
        "chunker: EnergyVadChunker (min_chunk_ms=600, max_sil_ms=350, thresh_mult=2.5)",
        "segmenter: WordGroupSegmenter   translator: FixedCostTranslator (cost_s=0.1)",
    ]
    assert report["environment"]["python"] == ".".join(str(n) for n in sys.version_info[:3])


def test_the_report_says_which_model_was_really_loaded_next_to_what_was_asked_for(wav, monkeypatch):
    loaded = []

    class FakeWhisperModel:
        def __init__(self, name, **kwargs):
            loaded.append((name, kwargs))

        def transcribe(self, audio, **kwargs):
            return iter(()), None

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)

    report = bench.run_bench(wav, dict(SETTINGS, source_lang="JA", cpu_threads=0), timer=frozen())

    # What was asked for: the settings, after the low-power and language rules of the engine.
    assert report["config"]["model_name"] == "tiny.en" and report["config"]["cpu_threads"] == 0
    # What ran: load_whisper swapped the English-only model and chose a thread count.
    ((name, kwargs),) = loaded
    assert name == "tiny" and kwargs["cpu_threads"] > 0
    assert report["pipeline"]["recognizer"] == {
        "name": "WhisperRecognizer", "model": "tiny", **kwargs, "language": "ja",
    }
    assert f"recognizer: WhisperRecognizer (model=tiny, device=cpu, compute_type=int8, num_workers=1," \
           f" cpu_threads={kwargs['cpu_threads']}, language=ja)" in bench.format_table(report)
    assert report["summary"]["captions"] == 0  # the fake model hears nothing


def test_the_report_never_contains_an_api_key(wav):
    with_keys = dict(SETTINGS, deepl_key="deepl-secret:fx", libre_key="libre-secret")

    report = bench.run_bench(wav, with_keys, script=SCRIPT, translate_cost_s=0.1, timer=frozen())

    assert sorted(report["config"]) == sorted([
        "source_lang", "target_lang", "model_name", "device", "compute_type", "cpu_threads", "word_timestamps",
        "min_chunk_ms", "max_sil_ms", "vad_thresh_mult", "translator_provider", "deepl_api_base", "libre_api_base",
    ])
    assert report["config"]["deepl_api_base"] == "https://api-free.deepl.com"  # the key was read, and left out
    assert "secret" not in json.dumps(report)
    assert "secret" not in bench.format_table(report)


def test_a_caption_that_only_the_end_of_the_audio_closed_is_marked_in_the_report_and_the_table(wav):
    report = bench.run_bench(
        wav, SETTINGS, chunker=EveryN(50), recognizer=FlushingRecognizer(), translate_cost_s=0.1, timer=frozen()
    )

    rows = report["captions"]
    assert [row["src"] for row in rows] == ["a b."] * 5 + ["tail."]  # one per second of audio, then the flush
    assert [row["closed_by_flush"] for row in rows] == [False] * 5 + [True]
    assert report["summary"]["closed_by_flush"] == 1
    assert report["summary"]["after_last_word_s"]["n"] == 5
    assert report["summary"]["recognize_s"]["n"] == 6
    # Parts that do not describe themselves are named and nothing more; no VAD settings for another chunker.
    assert report["pipeline"]["chunker"] == {"name": "EveryN"}
    assert report["pipeline"]["recognizer"] == {"name": "FlushingRecognizer"}
    table = bench.format_table(report)
    assert "* closed only because the audio ended" in table
    assert [line.split()[4].endswith("*") for line in table.splitlines()[6:12]] == [False] * 5 + [True]


def test_no_footnote_when_no_caption_was_closed_by_the_end_of_the_audio(wav):
    table = bench.format_table(bench.run_bench(wav, SETTINGS, script=SCRIPT, timer=frozen()))

    assert "closed only because the audio ended" not in table
    assert "*" not in table
    assert table.splitlines()[-1].endswith("Simulated clock, one thread: cross-check with --realtime.")


# --------------------------------------------------------------------- parse_set

def test_set_accepts_values_of_the_type_the_setting_has():
    assert bench.parse_set(["cpu_threads=4", "vad_thresh_mult=3", "model_name=base.en", "low_power_mode=false"]) == {
        "cpu_threads": 4,
        "vad_thresh_mult": 3,
        "model_name": "base.en",  # not JSON: taken as the string it is
        "low_power_mode": False,
    }
    assert bench.parse_set(['source_lang="JA"', "deepl_key="]) == {"source_lang": "JA", "deepl_key": ""}
    assert bench.parse_set([]) == {}


@pytest.mark.parametrize(
    "pair",
    [
        "no_such_setting=1",  # not a settings.json key
        "low_power_mode",  # no value
        "low_power_mode=False",  # Python spelling: would otherwise be a non-empty string, which is true
        "low_power_mode=0",
        "cpu_threads=four",
        "cpu_threads=true",
        "min_chunk_ms=\"600\"",
    ],
)
def test_set_rejects_what_would_silently_measure_another_configuration(pair):
    with pytest.raises(ValueError, match="--set"):
        bench.parse_set([pair])


# ---------------------------------------------------------------- the command line

@pytest.fixture
def script_file(tmp_path):
    path = tmp_path / "script.json"
    path.write_text(json.dumps(SCRIPT), encoding="utf-8")
    return str(path)


SCHEMA_1 = {
    "top": {"schema", "audio", "clock", "config", "pipeline", "environment", "run", "captions", "summary"},
    "audio": {"path", "duration_s", "tail_silence_s"},
    "config": {
        "source_lang", "target_lang", "model_name", "device", "compute_type", "cpu_threads", "word_timestamps",
        "min_chunk_ms", "max_sil_ms", "vad_thresh_mult", "translator_provider", "deepl_api_base", "libre_api_base",
    },
    "pipeline": {"chunker", "recognizer", "segmenter", "translator"},
    "environment": {"livesubs", "python", "platform", "cpu_count"},
    "run": {
        "wall_s", "speed", "cpu_s", "cpu_per_audio_s", "model_load_s", "failed_chunks", "dropped_chunks",
        "dropped_audio_s", "captioned_until_s",
    },
    "caption": {
        "id", "start_s", "end_s", "audio_end_s", "first_at_s", "src_at_s", "tgt_at_s", "src_lag_s", "tgt_lag_s",
        "closed_by_flush", "src", "tgt", "revisions",
    },
    "revision": {"at_s", "end_s", "audio_end_s", "tgt_end_s", "src_final", "tgt_final"},
    "summary": {
        "captions", "closed_by_flush", "failed_translations", "word_lag_s", "source_lag_s", "translation_lag_s",
        "after_first_word_s", "after_last_word_s", "wait_for_audio_s", "recognize_s", "translate_s",
    },
    "statistic": {"n", "mean", "p50", "p90", "p95", "max"},
}


def test_the_command_prints_the_table_and_writes_the_report(wav, script_file, tmp_path, capsys):
    out = tmp_path / "report.json"

    status = bench.main(
        [wav, "--script", script_file, "--set", "low_power_mode=false", "--translate-cost", "0.4", "--json", str(out)]
    )

    assert status == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    lines = captured.out.splitlines()
    assert lines[0] == "lecture.wav  4.7 s (+0.85 s silence)   clock: simulated"
    assert lines[5].split() == ["#", "spoken", "(s)", "heard", "first", "final", "lag", "+transl", "text"]
    # One row per caption. The scripted costs are exact; only the VAD's own computing time is real here.
    assert [line.split()[:2] for line in lines[6:8]] == [["1", "1.00-2.50"], ["2", "3.50-4.70"]]
    assert lines[6].endswith("  Hello everyone.") and lines[7].endswith("  Let us begin.")
    assert lines[8] == ""
    assert lines[9].split() == ["seconds", "n", "mean", "p50", "p90", "p95", "max"]
    assert [line[:34].strip() for line in lines[10:18]] == [
        "word spoken -> word shown", "speech -> text covering it", "speech -> translation covering it",
        "first word -> first text", "last word -> final text", "waiting for more audio", "recognition", "translation",
    ]
    assert lines[19].startswith("2 captions; speech captioned up to 4.7 s of 4.7 s; 0 failed chunks, 0 dropped")

    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["schema"] == 1
    assert set(report) == SCHEMA_1["top"]
    for section in ("audio", "config", "pipeline", "environment", "run", "summary"):
        assert set(report[section]) == SCHEMA_1[section], section
    assert len(report["captions"]) == 2
    for row in report["captions"]:
        assert set(row) == SCHEMA_1["caption"]
        assert all(set(revision) == SCHEMA_1["revision"] for revision in row["revisions"])
    for key in SCHEMA_1["summary"] - {"captions", "closed_by_flush", "failed_translations"}:
        assert set(report["summary"][key]) == SCHEMA_1["statistic"], key
    assert report["config"]["min_chunk_ms"] == 600  # --set reached the configuration
    assert [row["src"] for row in report["captions"]] == ["Hello everyone.", "Let us begin."]
    assert report["summary"]["translate_s"]["mean"] >= 0.4  # the stand-in's cost, plus whatever computing took


def test_json_on_stdout_moves_the_table_to_stderr(wav, script_file, capsys):
    assert bench.main([wav, "--script", script_file, "--set", "low_power_mode=false", "--json", "-"]) == 0

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["schema"] == 1 and len(report["captions"]) == 2
    assert captured.err.startswith("lecture.wav  4.7 s")
    assert "Hello everyone." in captured.err


def test_no_text_keeps_what_was_said_out_of_the_table_and_the_report(wav, script_file, tmp_path, capsys):
    out = tmp_path / "report.json"

    assert bench.main([wav, "--script", script_file, "--set", "low_power_mode=false", "--no-text",
                       "--json", str(out)]) == 0

    written = out.read_text(encoding="utf-8")
    report = json.loads(written)
    assert len(report["captions"]) == 2
    assert all("src" not in row and "tgt" not in row for row in report["captions"])
    assert "Hello" not in written and "Hello" not in capsys.readouterr().out
    assert report["captions"][0]["start_s"] == 1.0  # the times are all still there


def test_saved_settings_are_used_only_when_asked_for(wav, script_file, tmp_path, monkeypatch, capsys):
    saved = tmp_path / "settings.json"
    saved.write_text(json.dumps({"low_power_mode": False, "min_chunk_ms": 700}), encoding="utf-8")
    monkeypatch.setattr(settings, "SETTINGS_PATH", str(saved))

    assert bench.main([wav, "--script", script_file]) == 0
    assert "chunker: EnergyVadChunker (min_chunk_ms=900, max_sil_ms=450, " in capsys.readouterr().out

    assert bench.main([wav, "--script", script_file, "--saved-settings", "--set", "max_sil_ms=400"]) == 0
    assert "chunker: EnergyVadChunker (min_chunk_ms=700, max_sil_ms=400, " in capsys.readouterr().out


def test_a_chunk_that_fails_gives_exit_status_1_and_still_a_report(wav, script_file, monkeypatch, capsys, caplog):
    real_accept = bench.ScriptedRecognizer.accept
    calls = []

    def accept(self, audio):
        calls.append(audio)
        if len(calls) == 1:
            raise RuntimeError("model fell over")
        return real_accept(self, audio)

    monkeypatch.setattr(bench.ScriptedRecognizer, "accept", accept)

    with caplog.at_level(logging.ERROR, logger="livesubs.pipeline"):
        status = bench.main([wav, "--script", script_file, "--set", "low_power_mode=false"])

    assert status == 1
    assert "Could not transcribe an audio chunk" in caplog.text
    out = capsys.readouterr().out
    assert "; 1 failed chunks, 0 dropped" in out
    assert "Let us begin." in out  # the chunk after the failed one was still handled


def test_a_translation_that_fails_gives_exit_status_1(wav, script_file, monkeypatch, capsys):
    built = []

    class Unreachable:
        def translate(self, text, context=""):
            return f"{bench.FAILED_PREFIX} {text}"

    def build_translator(**kwargs):
        built.append(kwargs["provider"])
        return Unreachable()

    monkeypatch.setattr(engine, "build_translator", build_translator)

    status = bench.main([wav, "--script", script_file, "--set", "low_power_mode=false",
                         "--translate", "--set", "translator_provider=libre"])

    assert status == 1
    assert built == ["libre"]  # --translate goes through the factory the app uses
    assert "; 2 failed translations" in capsys.readouterr().out


def bad_script(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(dict(SCRIPT, streaming={"lookahead_s": 0.3})), encoding="utf-8")
    return str(path)


def not_a_recording(tmp_path):
    path = tmp_path / "notes.wav"
    path.write_bytes(b"not RIFF data at all")
    return str(path)


def picture(tmp_path):
    path = tmp_path / "photo.ppm"
    path.write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")  # one black pixel
    return str(path)


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (lambda wav, script, tmp: [str(tmp / "missing.wav"), "--script", script],
         "livesubs-bench: FileNotFoundError: "),
        (lambda wav, script, tmp: [wav, "--script", script, "--set", "low_power_mode=False"],
         "livesubs-bench: ValueError: --set low_power_mode: expected a value like"),
        (lambda wav, script, tmp: [wav, "--script", script, "--set", "no_such_setting=1"],
         "livesubs-bench: ValueError: --set expects KEY=VALUE with a settings key"),
        # DeepL without a key: the app refuses to start like this, and so does the bench.
        (lambda wav, script, tmp: [wav, "--script", script, "--translate"],
         "livesubs-bench: ValueError: --translate with DeepL needs a key"),
        (lambda wav, script, tmp: [wav, "--script", bad_script(tmp)],
         "livesubs-bench: ValueError: unknown key in the script: streaming"),
        (lambda wav, script, tmp: [wav, "--script", str(tmp / "missing.json")],
         "livesubs-bench: FileNotFoundError: "),
        # Files the real decoder (PyAV) turns down: one that is not a recording, and a picture.
        (lambda wav, script, tmp: [not_a_recording(tmp), "--script", script],
         "livesubs-bench: InvalidDataError: "),
        (lambda wav, script, tmp: [picture(tmp), "--script", script],
         "livesubs-bench: ValueError: no audio stream in "),
    ],
    ids=["missing audio", "bad value", "unknown setting", "translate without a key", "bad script", "missing script",
         "not a recording", "no audio in the file"],
)
def test_a_run_that_cannot_start_gives_exit_status_2_and_one_line_on_stderr(
    wav, script_file, tmp_path, capsys, argv, message
):
    assert bench.main(argv(wav, script_file, tmp_path)) == 2

    captured = capsys.readouterr()
    assert captured.out == ""  # no table of a run that did not happen
    assert captured.err.startswith(message)
    assert captured.err.count("\n") == 1


def test_translate_and_translate_cost_together_are_a_usage_error(wav, script_file, capsys):
    with pytest.raises(SystemExit) as stopped:
        bench.main([wav, "--script", script_file, "--translate-cost", "0.3", "--translate"])

    assert stopped.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err


# --------------------------------------------- real time, on the threaded pipeline

class BreaksAtFrame:
    """A chunker that fails on its n-th frame."""

    def __init__(self, n):
        self.left = n

    def process(self, pcm16):
        self.left -= 1
        if self.left == 0:
            raise RuntimeError("chunker blew up")
        return None


def test_an_error_that_ends_the_capture_thread_ends_a_real_time_run_as_it_ends_a_fast_one(wav, monkeypatch):
    reported = []
    monkeypatch.setattr(threading, "excepthook", lambda args: reported.append(args.thread.name))

    with pytest.raises(RuntimeError, match="chunker blew up"):
        bench.run_bench(wav, SETTINGS, script=SCRIPT, chunker=BreaksAtFrame(3), realtime=True)
    assert reported == ["audio-capture"]  # it happened on the capture thread, and was raised again after join()

    with pytest.raises(RuntimeError, match="chunker blew up"):
        bench.run_bench(wav, SETTINGS, script=SCRIPT, chunker=BreaksAtFrame(3))
    assert reported == ["audio-capture"]


def test_a_real_time_run_agrees_with_the_fast_run(tmp_path):
    # The only slow test: 1.8 s of audio and 0.85 s of silence, played at real speed.
    short = write_wav(tmp_path / "short.wav", noise(0.001, 1.0, 1), noise(0.1, 0.8, 2))
    script = {"cost_s": 0.1, "segments": [{"start": 1.0, "end": 1.8, "text": " Hi."}]}

    fast = bench.run_bench(short, SETTINGS, script=script)
    real = bench.run_bench(short, SETTINGS, script=script, realtime=True)

    assert (fast["clock"], real["clock"]) == ("simulated", "real")
    assert [row["src"] for row in real["captions"]] == [row["src"] for row in fast["captions"]] == ["Hi."]
    fast_at, real_at = fast["captions"][0]["src_at_s"], real["captions"][0]["src_at_s"]
    # Never earlier than the simulated run says (20 ms: one frame); the ceiling only catches a hang.
    assert fast_at - 0.02 <= real_at <= fast_at + 1.0
    assert real["run"]["dropped_chunks"] == 0 and real["run"]["failed_chunks"] == 0
    assert real["run"]["wall_s"] >= 2.6  # it really was played, not jumped over
    assert bench.format_table(real).splitlines()[-1].endswith("and the sound card's input delay.")
