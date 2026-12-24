"""Caption segmentation for a sentence-level recognizer: today's grouping rules."""
from __future__ import annotations

from collections.abc import Iterator

from livesubs.events import Caption, Transcript, Word

MAX_WORDS = 8
MAX_GAP_S = 0.5
PUNC_BREAKS = frozenset({".", "!", "?", ",", ";", ":", "。", "！", "？", "，", "；", "："})


class WordGroupSegmenter:
    """With word timings: a caption ends at punctuation, at MAX_WORDS words, or with the first word after
    a pause longer than MAX_GAP_S. Without: one caption per transcript. Every caption it yields has its
    final source text."""

    def __init__(self) -> None:
        self._next_id = 1

    def push(self, transcript: Transcript) -> Iterator[Caption]:
        if not transcript.final:
            return  # a reading that may still change: nothing to show in whole-caption mode
        if transcript.words:
            group: list[Word] = []
            prev_end = None
            for w in transcript.words:
                token = (w.text or "").strip()
                group.append(w)
                end_with_punc = token in PUNC_BREAKS or (token and token[-1] in PUNC_BREAKS)
                reach_limit = len(group) >= MAX_WORDS
                gap_break = (prev_end is not None) and ((w.start or 0.0) - prev_end > MAX_GAP_S)
                if end_with_punc or reach_limit or gap_break:
                    yield from self._flush_group(transcript, group)
                prev_end = w.end or w.start or prev_end
            yield from self._flush_group(transcript, group)
        else:
            # No word timings (the default): one caption per segment.
            txt = (transcript.text or "").strip()
            if txt:
                yield self._caption(transcript, txt, transcript.start, transcript.end)

    def flush(self) -> Iterator[Caption]:
        return iter(())

    def _flush_group(self, transcript: Transcript, group: list[Word]) -> Iterator[Caption]:
        if not group:
            return
        text = "".join(w.text for w in group).strip()
        text = " ".join(text.split())
        gstart = group[0].start or 0.0
        gend = group[-1].end or gstart
        group.clear()
        if text:
            yield self._caption(transcript, text, float(gstart), float(gend))

    def _caption(self, transcript: Transcript, text: str, start: float, end: float) -> Caption:
        caption = Caption(
            id=self._next_id,
            src=text,
            start=transcript.origin + start,
            end=transcript.origin + end,
            audio_end=transcript.audio_end,
        )
        self._next_id += 1
        return caption
