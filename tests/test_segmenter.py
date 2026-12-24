"""WordGroupSegmenter: from what the recognizer says to caption lines."""
import pytest

from livesubs.events import Transcript, Word
from livesubs.segmenter import WordGroupSegmenter

ORIGIN = 100.0  # clock time the word and segment times are measured from


def transcript(*triples, text="ignored", start=0.0, end=1.0, audio_end=ORIGIN + 2.0, final=True):
    return Transcript(
        text=text,
        origin=ORIGIN,
        start=start,
        end=end,
        audio_end=audio_end,
        final=final,
        words=tuple(Word(t, s, e) for t, s, e in triples),
    )


def push(*triples, **kwargs):
    return list(WordGroupSegmenter().push(transcript(*triples, **kwargs)))


def test_a_pause_of_more_than_half_a_second_ends_the_caption_after_the_next_word():
    # 0.6 s of silence before "three": the group closes, and "three" is the
    # word that closes it, so it stays with the words before the pause.
    got = push((" one", 0.0, 0.25), (" two", 0.25, 0.5), (" three", 1.1, 1.25), (" four", 1.25, 1.5))
    assert [c.src for c in got] == ["one two three", "four"]
    assert (got[0].start, got[0].end) == (ORIGIN + 0.0, ORIGIN + 1.25)
    assert (got[1].start, got[1].end) == (ORIGIN + 1.25, ORIGIN + 1.5)

    # 0.4 s is not a pause.
    got = push((" one", 0.0, 0.25), (" two", 0.25, 0.5), (" three", 0.9, 1.25), (" four", 1.25, 1.5))
    assert [c.src for c in got] == ["one two three four"]


def test_a_pause_of_exactly_half_a_second_is_not_a_break_and_one_just_over_it_is():
    # The times are exact in binary, so 0.75 - 0.25 is 0.5 and not a hair more or less.
    got = push((" one", 0.0, 0.25), (" two", 0.75, 1.0), (" three", 1.0, 1.25))
    assert [c.src for c in got] == ["one two three"]

    got = push((" one", 0.0, 0.25), (" two", 0.78125, 1.0), (" three", 1.0, 1.25))  # 0.53125 s
    assert [c.src for c in got] == ["one two", "three"]


@pytest.mark.parametrize("mark", [".", "!", "?", ",", ";", ":", "。", "！", "？", "，", "；", "："])
def test_each_of_the_twelve_punctuation_marks_ends_a_caption(mark):
    # At the end of a word, and as a token of its own.
    got = push((" one" + mark, 0.0, 0.25), (" two", 0.25, 0.5), (mark, 0.5, 0.5), (" three", 0.5, 0.75))
    assert [c.src for c in got] == ["one" + mark, "two" + mark, "three"]


def test_full_width_punctuation_ends_a_caption():
    got = push(("你好，", 0.0, 0.5), ("今天", 0.5, 0.75), ("开始。", 0.75, 1.25), ("好吗？", 1.5, 2.0), ("好", 2.0, 2.25))
    assert [c.src for c in got] == ["你好，", "今天开始。", "好吗？", "好"]


def test_a_token_that_is_only_punctuation_ends_a_caption():
    got = push((" Hello", 0.0, 0.25), (" .", 0.25, 0.5), (" Next", 0.5, 0.75), ("!", 0.75, 1.0), (" end", 1.0, 1.25))
    assert [c.src for c in got] == ["Hello .", "Next!", "end"]
    assert (got[0].start, got[0].end) == (ORIGIN + 0.0, ORIGIN + 0.5)


def test_missing_and_zero_word_times_are_treated_alike():
    # No times at all: the caption sits at the origin and no gap is ever seen.
    (caption,) = push((" no", None, None), (" times", None, None))
    assert caption.src == "no times"
    assert (caption.start, caption.end) == (ORIGIN, ORIGIN)

    # An end of 0.0 counts as missing, like None: the caption ends where it starts.
    (caption,) = push((" late", 0.75, 0.0))
    assert (caption.start, caption.end) == (ORIGIN + 0.75, ORIGIN + 0.75)
    (caption,) = push((" late", 0.75, None))
    assert (caption.start, caption.end) == (ORIGIN + 0.75, ORIGIN + 0.75)

    # A word without times does not move the point a pause is measured from:
    # "c" starts 1.0 s after "a" ended, so it closes the group.
    got = push((" a", 0.0, 0.25), (" b", None, None), (" c", 1.25, 1.5), (" d", 1.5, 1.75))
    assert [c.src for c in got] == ["a b c", "d"]
    # A word that only has a start time is measured from that start.
    got = push((" a", 0.0, 0.25), (" b", 1.0, None), (" c", 1.25, 1.5), (" d", 1.5, 1.75))
    assert [c.src for c in got] == ["a b", "c d"]


def test_whitespace_only_text_yields_no_caption():
    segmenter = WordGroupSegmenter()

    assert list(segmenter.push(transcript((" ", 0.0, 0.25), ("  ", 0.25, 0.5)))) == []
    assert list(segmenter.push(transcript(text="   "))) == []
    assert list(segmenter.push(transcript(text=""))) == []

    # Inner whitespace is collapsed, and the skipped groups used up no id.
    (caption,) = segmenter.push(transcript((" two ", 0.0, 0.25), ("  words", 0.25, 0.5)))
    assert caption.src == "two words"
    assert caption.id == 1


def test_caption_ids_count_up_from_one_across_calls():
    segmenter = WordGroupSegmenter()

    first = list(segmenter.push(transcript((" One.", 0.0, 0.25), (" Two.", 0.25, 0.5))))
    second = list(segmenter.push(transcript(text=" Three.")))
    third = list(segmenter.push(transcript((" Four.", 0.0, 0.25))))

    assert [c.id for c in first + second + third] == [1, 2, 3, 4]
    assert [c.id for c in WordGroupSegmenter().push(transcript(text=" Again."))] == [1]  # per instance


def test_captions_carry_final_source_text_and_no_translation():
    (with_words,) = push((" Hello.", 0.25, 0.75), audio_end=ORIGIN + 3.5)
    (without_words,) = push(text=" Hello there. ", start=0.25, end=1.5, audio_end=ORIGIN + 3.5)

    assert without_words.src == "Hello there."
    assert (without_words.start, without_words.end) == (ORIGIN + 0.25, ORIGIN + 1.5)
    for caption in (with_words, without_words):
        assert caption.src_final
        assert not caption.tgt_final
        assert caption.tgt is None
        assert caption.tgt_end is None
        assert not caption.complete
        assert caption.audio_end == ORIGIN + 3.5


def test_a_reading_that_is_not_final_yields_nothing_and_neither_does_flush():
    segmenter = WordGroupSegmenter()

    assert list(segmenter.push(transcript((" Hello", 0.0, 0.25), final=False))) == []
    assert list(segmenter.push(transcript(text=" Hello every", final=False))) == []
    assert list(segmenter.flush()) == []

    # Nothing was kept from the tentative readings, not even an id.
    (caption,) = segmenter.push(transcript(text=" Hello everyone."))
    assert (caption.id, caption.src) == (1, "Hello everyone.")
