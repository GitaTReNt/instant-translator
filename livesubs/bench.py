"""Offline latency bench: replay a recording through the app's own pipeline.

    livesubs-bench lecture.wav --json baseline.json

The recording goes through the pipeline the app builds (engine.build_pipeline)
with a file in place of the microphone. By default the clock is simulated: it
runs at real speed while the pipeline computes and jumps over the time the
pipeline would have spent waiting for speech, so a run takes as long as the
computing does and still reports when each caption would have appeared live.
"""
from __future__ import annotations

import argparse
import errno
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict
from numbers import Real
from typing import Any

import numpy as np

from livesubs import __version__
from livesubs.audio import WavFileSource
from livesubs.clock import MonotonicClock, SimClock
from livesubs.engine import build_pipeline, engine_config_from_settings
from livesubs.events import AudioChunk, Caption, Transcript, Word
from livesubs.interfaces import Chunker, Clock, Recognizer, Segmenter, Translator
from livesubs.local_translator_service import LocalTranslatorService
from livesubs.settings import DEFAULTS, load_settings
from livesubs.vad import EnergyVadChunker

SCHEMA = 1
SLICE_S = 0.05
FAILED_PREFIX = "[no-translation]"  # what the clients in translators.py return when they could not translate
_EPS = 1e-6
_SECRET_FIELDS = ("deepl_key", "libre_key")
_SCRIPT_KEYS = frozenset({"segments", "cost_s", "cost_rtf"})
_STAT_KEYS = ("mean", "p50", "p90", "p95", "max")


class NullTranslator:
    """No translation: the bench then measures recognition alone."""

    def translate(self, text: str, context: str = "") -> str:
        return ""


class FixedCostTranslator:
    """Stands in for a translator that takes cost_s per call: no key, no network, the text comes back unchanged."""

    def __init__(self, clock: Clock, cost_s: float) -> None:
        self._clock = clock
        self.options = {"cost_s": cost_s}

    def translate(self, text: str, context: str = "") -> str:
        self._clock.sleep(self.options["cost_s"])
        return text


class ScriptedRecognizer:
    """Says what a script tells it was spoken, at the cost the script gives. Needs no model.

    `segments` are dicts {"start": s, "end": s, "text": str, "words": [[text, start, end], ...] (optional)}
    with times as positions in the recording. A segment is recognized by the first accept() whose audio
    reaches its end. Every accept() costs cost_s + cost_rtf * (seconds of audio), spent with clock.sleep():
    a jump on a simulated clock, a real wait on a real one.
    """

    def __init__(self, segments: Sequence[Mapping[str, Any]], clock: Clock, source: Any,
                 cost_s: float = 0.0, cost_rtf: float = 0.0) -> None:
        self._pending = sorted(segments, key=lambda s: s["end"])
        self._clock = clock
        self._source = source  # anything with .epoch, the clock time at which the recording starts
        self.options = {"cost_s": cost_s, "cost_rtf": cost_rtf}

    def accept(self, audio: AudioChunk) -> Iterator[Transcript]:
        self._clock.sleep(self.options["cost_s"] + self.options["cost_rtf"] * audio.duration)
        shift = self._source.epoch - audio.start  # position in the recording -> seconds after the chunk start
        while self._pending and self._pending[0]["end"] + shift <= audio.duration + _EPS:
            seg = self._pending.pop(0)
            yield Transcript(
                text=seg["text"],
                origin=audio.start,
                start=float(seg["start"]) + shift,
                end=float(seg["end"]) + shift,
                audio_end=audio.end,
                words=tuple(Word(w, float(s) + shift, float(e) + shift) for w, s, e in seg.get("words", ())),
            )

    def flush(self) -> Iterator[Transcript]:
        return iter(())


def _is_number(value: Any) -> bool:
    try:
        return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:  # a whole number too large to be a time
        return False


def _is_list(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes))


def check_script(script: Any) -> None:
    """Raise ValueError unless `script` is one ScriptedRecognizer can play.

    A mistake that is found here ends the run before it starts. Found during the run, it would be
    counted as audio the recognizer failed on, or come out as a caption with impossible times.
    """
    if not isinstance(script, Mapping):
        raise ValueError("the script must be a JSON object")
    unknown = sorted(set(script) - _SCRIPT_KEYS)
    if unknown:
        raise ValueError(f"unknown key in the script: {', '.join(unknown)}")
    for key in ("cost_s", "cost_rtf"):
        if key in script and not (_is_number(script[key]) and script[key] >= 0):
            raise ValueError(f"script: '{key}' must be a number, zero or more")
    segments = script.get("segments", ())
    if not _is_list(segments):
        raise ValueError("script: 'segments' must be a list")
    for i, seg in enumerate(segments):
        where = f"script: segments[{i}]"
        if not isinstance(seg, Mapping):
            raise ValueError(f"{where} must be an object")
        for key in ("start", "end"):
            if not _is_number(seg.get(key)):
                raise ValueError(f"{where}: '{key}' must be a number")
        if seg["end"] < seg["start"]:
            raise ValueError(f"{where}: 'end' is before 'start'")
        if not isinstance(seg.get("text"), str):
            raise ValueError(f"{where}: 'text' must be a string")
        words = seg.get("words", ())
        if not (_is_list(words) and all(
            _is_list(w) and len(w) == 3 and isinstance(w[0], str) and _is_number(w[1]) and _is_number(w[2])
            for w in words
        )):
            raise ValueError(f"{where}: 'words' must be a list of [text, start, end]")
        for j, (_, start, end) in enumerate(words):
            if end < start:
                raise ValueError(f"{where}: words[{j}] ends before it starts")
            if j and start < words[j - 1][1]:
                raise ValueError(f"{where}: words[{j}] starts before the word it follows")


class _WordTap:
    """Hands a recognizer's output on unchanged and notes each word once: when it was spoken, and when the
    recognizer first gave it."""

    def __init__(self, inner: Recognizer, clock: Clock) -> None:
        self.inner = inner
        self._clock = clock
        self._segment = 0
        self._seen: dict[tuple[int, int], tuple[float, float]] = {}

    @property
    def words(self) -> list[tuple[float, float]]:
        return list(self._seen.values())

    def _note(self, transcripts: Iterable[Transcript]) -> Iterator[Transcript]:
        for transcript in transcripts:
            now = self._clock.now()
            for i, word in enumerate(transcript.words):
                if word.start is not None:
                    self._seen.setdefault((self._segment, i), (transcript.origin + word.start, now))
            if transcript.final:
                self._segment += 1
            yield transcript

    def accept(self, audio: AudioChunk) -> Iterator[Transcript]:
        return self._note(self.inner.accept(audio))

    def flush(self) -> Iterator[Transcript]:
        return self._note(self.inner.flush())


class _FirstShown:
    """When each moment of speech first had text on screen: the earliest emission among the spans that
    contain it. spans: (from, until, emitted_at), one per caption revision, whatever its id."""

    def __init__(self, spans: Iterable[tuple[float, float, float]]) -> None:
        a = np.asarray(list(spans), dtype=float).reshape(-1, 3)
        self._from, self._until, self._at = a[:, 0], a[:, 1], a[:, 2]

    def at(self, times: Sequence[float], not_before: Sequence[float] | None = None) -> np.ndarray:
        """Per time, in ascending order: when it was first shown (inf: never). not_before: per time,
        emissions earlier than this do not count."""
        times = np.asarray(times, dtype=float)
        out = np.full(len(times), np.inf)
        for i in range(0, len(times), 256):  # in blocks: only the spans near a block are compared with it
            t = times[i:i + 256]
            near = (self._from <= t[-1] + _EPS) & (self._until >= t[0] - _EPS)
            at = self._at[near]
            inside = (self._from[near] <= t[:, None] + _EPS) & (t[:, None] <= self._until[near] + _EPS)
            if not_before is not None:
                inside &= at >= np.asarray(not_before[i:i + 256], dtype=float)[:, None] - _EPS
            out[i:i + 256] = np.where(inside, at, np.inf).min(axis=1, initial=np.inf)
        return out


def _slices(start: float, end: float) -> np.ndarray:
    """The centres of the ~50 ms slices of [start, end]; one point when it has no length."""
    length = max(0.0, end - start)
    n = max(1, round(length / SLICE_S))
    return start + (np.arange(n) + 0.5) * length / n


def _translation_ok(caption: Caption) -> bool:
    return bool(caption.tgt) and not caption.tgt.startswith(FAILED_PREFIX)


def _stats(values: Iterable[float]) -> dict | None:
    a = np.asarray(list(values), dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return None
    return {
        "n": len(a),
        "mean": round(float(a.mean()), 3),
        "p50": round(float(np.percentile(a, 50)), 3),
        "p90": round(float(np.percentile(a, 90)), 3),
        "p95": round(float(np.percentile(a, 95)), 3),
        "max": round(float(a.max()), 3),
    }


def _mean(a: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    return round(float(a.mean()), 3) if len(a) else None


def summarise(captions: Sequence[Caption], epoch: float, *, translated: bool = True, include_text: bool = True,
              words: Sequence[tuple[float, float]] = (), flushed: Collection[int] = ()) -> tuple[list[dict], dict]:
    """Per-caption rows and summary statistics from every caption revision a run emitted.

    words: (spoken at, given by the recognizer at) per recognized word, both clock times.
    flushed: ids of captions whose source text became final only because the audio ended.
    """
    def rel(t: float) -> float:
        return round(t - epoch, 3)

    captions = sorted(captions, key=lambda c: c.emitted_at)  # stable: equal stamps keep their order
    shown_src = _FirstShown((c.start, c.end, c.emitted_at) for c in captions)
    shown_tgt = _FirstShown((c.start, c.tgt_end, c.emitted_at) for c in captions
                            if c.tgt_end is not None and _translation_ok(c))
    spoken = given = word_shown = np.empty(0)
    if words:
        spoken, given = (np.asarray(x, dtype=float) for x in zip(*sorted(words), strict=True))
        word_shown = shown_src.at(spoken, not_before=given)
    by_id: dict[int, list[Caption]] = {}
    for c in captions:
        by_id.setdefault(c.id, []).append(c)

    rows: list[dict] = []
    src_lags: list[float] = []
    tgt_lags: list[float] = []
    plain: dict[str, list[float]] = {
        k: [] for k in ("after_first_word_s", "after_last_word_s", "wait_for_audio_s", "recognize_s", "translate_s")
    }
    failed_translations = 0
    for cid in sorted(by_id):
        revs = by_id[cid]
        src = next((r for r in revs if r.src_final), None)
        if src is None:
            continue  # never reached final source text (cut off at the end of the audio)
        done = next((r for r in revs if r.complete), None) if translated else None
        last = done or src
        by_flush = cid in flushed

        centres = _slices(last.start, last.end)
        src_at = shown_src.at(centres)
        first_at = float(src_at.min())  # finite, unless the caption ends before it starts and so covers no slice
        i = int(np.searchsorted(spoken, last.start - _EPS))
        if i < len(spoken) and spoken[i] <= last.end + _EPS:
            # The recognizer timed its words: the caption's first word says it exactly. (A first
            # revision that holds one word of no length contains no slice centre.)
            first_at = min(first_at, float(word_shown[i]))
        src_lags.extend(src_at - centres)
        row = {
            "id": cid,
            "start_s": rel(last.start),
            "end_s": rel(last.end),
            "audio_end_s": rel(src.audio_end),
            "first_at_s": rel(first_at) if math.isfinite(first_at) else None,
            "src_at_s": rel(src.emitted_at),
            "tgt_at_s": None if done is None else rel(done.emitted_at),
            "src_lag_s": _mean(src_at - centres),
            "tgt_lag_s": None,
            "closed_by_flush": by_flush,
        }
        if done is not None and _translation_ok(done):
            tgt_lag = shown_tgt.at(centres) - centres
            row["tgt_lag_s"] = _mean(tgt_lag)
            plain["translate_s"].append(done.emitted_at - src.emitted_at)
            if not by_flush:
                tgt_lags.extend(tgt_lag)
        elif done is not None:
            failed_translations += 1
        if include_text:
            row["src"] = last.src
            row["tgt"] = last.tgt if done is not None else None
        row["revisions"] = [
            {"at_s": rel(r.emitted_at), "end_s": rel(r.end), "audio_end_s": rel(r.audio_end),
             "tgt_end_s": None if r.tgt_end is None else rel(r.tgt_end),
             "src_final": r.src_final, "tgt_final": r.tgt_final}
            for r in revs
        ]
        plain["after_first_word_s"].append(first_at - last.start)
        plain["recognize_s"].append(src.emitted_at - src.audio_end)
        if not by_flush:  # when the audio ends decides these two, not the pipeline
            plain["after_last_word_s"].append(src.emitted_at - last.end)
            plain["wait_for_audio_s"].append(src.audio_end - last.end)
        rows.append(row)

    summary = {
        "captions": len(rows),
        "closed_by_flush": sum(r["closed_by_flush"] for r in rows),
        "failed_translations": failed_translations,
        "word_lag_s": _stats(word_shown - spoken),
        "source_lag_s": _stats(src_lags),
        "translation_lag_s": _stats(tgt_lags),
        **{k: _stats(v) for k, v in plain.items()},
    }
    return rows, summary


def _describe(part: Any, **more: Any) -> dict:
    """A component for the report: its class, and what it says it runs with (an optional `options` dict)."""
    return {"name": type(part).__name__, **getattr(part, "options", {}), **more}


def run_bench(
    path: str,
    settings: Mapping[str, Any],
    *,
    script: Mapping[str, Any] | None = None,
    chunker: Chunker | None = None,
    recognizer: Recognizer | None = None,
    segmenter: Segmenter | None = None,
    translator: Translator | None = None,
    translate: bool = False,
    translate_cost_s: float | None = None,
    realtime: bool = False,
    tail_silence_s: float | None = None,
    include_text: bool = True,
    timer: Callable[[], float] = time.perf_counter,
) -> dict:
    """Replay `path` through the pipeline the app would build from `settings`; return the report."""
    config = engine_config_from_settings(settings)
    clock: Clock = MonotonicClock() if realtime else SimClock(timer)
    if tail_silence_s is None:
        tail_silence_s = config.max_sil_ms / 1000 + 0.5  # enough for the pause rule to close the last utterance
    source = WavFileSource(path, clock, tail_silence_s=tail_silence_s)
    if script is not None:
        check_script(script)
        recognizer = ScriptedRecognizer(script.get("segments", ()), clock, source,
                                        cost_s=float(script.get("cost_s", 0.0)), cost_rtf=float(script.get("cost_rtf", 0.0)))
    if translator is None and translate_cost_s is not None:
        translator = FixedCostTranslator(clock, translate_cost_s)
    if translator is None and not translate:
        translator = NullTranslator()
    translated = not isinstance(translator, NullTranslator)

    captions: list[Caption] = []
    flushed: set[int] = set()

    def record(caption: Caption) -> None:
        if pipeline.finishing and caption.src_final and not caption.tgt_final:
            flushed.add(caption.id)
        captions.append(caption)

    t0 = time.perf_counter()
    pipeline = build_pipeline(config, [record], source=source, chunker=chunker, recognizer=recognizer,
                              segmenter=segmenter, translator=translator, clock=clock)
    load_s = time.perf_counter() - t0  # loading the model is not part of the session
    tap = _WordTap(pipeline.recognizer, clock)
    pipeline.recognizer = tap

    wall0, cpu0 = time.perf_counter(), time.process_time()
    if realtime:
        pipeline.start()
        pipeline.join()
        if pipeline.capture_error is not None:
            raise pipeline.capture_error  # the inline run would have raised it too
    else:
        pipeline.run()
    wall_s, cpu_s = time.perf_counter() - wall0, time.process_time() - cpu0

    rows, summary = summarise(captions, source.epoch, translated=translated, include_text=include_text,
                              words=tap.words, flushed=flushed)
    vad = {}
    if isinstance(pipeline.chunker, EnergyVadChunker):  # vad.py does not describe itself
        vad = {"min_chunk_ms": config.min_chunk_ms, "max_sil_ms": config.max_sil_ms, "thresh_mult": config.vad_thresh_mult}
    return {
        "schema": SCHEMA,
        "audio": {"path": os.path.basename(path), "duration_s": round(source.duration, 3),
                  "tail_silence_s": tail_silence_s},
        "clock": "real" if realtime else "simulated",
        "config": {k: v for k, v in asdict(config).items() if k not in _SECRET_FIELDS},
        "pipeline": {
            "chunker": _describe(pipeline.chunker, **vad),
            "recognizer": _describe(tap.inner),
            "segmenter": _describe(pipeline.segmenter),
            "translator": _describe(pipeline.translator) if translated else {"name": "none"},
        },
        "environment": {"livesubs": __version__, "python": platform.python_version(),
                        "platform": platform.platform(), "cpu_count": os.cpu_count()},
        "run": {
            "wall_s": round(wall_s, 3),
            "speed": round(source.duration / wall_s, 2) if wall_s > 0 else None,
            "cpu_s": round(cpu_s, 3),
            "cpu_per_audio_s": round(cpu_s / source.duration, 3) if source.duration else None,
            "model_load_s": round(load_s, 3),
            "failed_chunks": pipeline.failed_chunks,
            "dropped_chunks": pipeline.dropped_chunks,
            "dropped_audio_s": round(pipeline.dropped_audio_s, 3),
            "captioned_until_s": max((r["end_s"] for r in rows), default=0.0),
        },
        "captions": rows,
        "summary": summary,
    }


_SUMMARY_ROWS = (
    ("word_lag_s", "word spoken -> word shown"),
    ("source_lag_s", "speech -> text covering it"),
    ("translation_lag_s", "speech -> translation covering it"),
    ("after_first_word_s", "  first word -> first text"),
    ("after_last_word_s", "  last word -> final text"),
    ("wait_for_audio_s", "    waiting for more audio"),
    ("recognize_s", "    recognition"),
    ("translate_s", "    translation"),
)


def format_table(report: dict, text_width: int = 44) -> str:
    audio, run, summary = report["audio"], report["run"], report["summary"]

    def part(key: str) -> str:
        info = dict(report["pipeline"][key])
        name = info.pop("name")
        return name + (" (" + ", ".join(f"{k}={v}" for k, v in info.items()) + ")" if info else "")

    lines = [
        f"{audio['path']}  {audio['duration_s']:.1f} s (+{audio['tail_silence_s']:.2f} s silence)   clock: {report['clock']}",
        f"recognizer: {part('recognizer')}",
        f"chunker: {part('chunker')}",
        f"segmenter: {part('segmenter')}   translator: {part('translator')}",
        "",
        f"{'#':>3} {'spoken (s)':>15} {'heard':>7} {'first':>7} {'final':>7}  {'lag':>6} {'+transl':>7}  text",
    ]
    for r in report["captions"]:
        transl = "" if r["tgt_at_s"] is None else f"{r['tgt_at_s'] - r['src_at_s']:.2f}"
        text = r.get("src", "")
        if len(text) > text_width:
            text = text[:text_width - 1] + "…"
        mark = "*" if r["closed_by_flush"] else " "
        # A caption that ends before it starts covers no moment of speech: nothing to say about when it showed.
        first = "-" if r["first_at_s"] is None else f"{r['first_at_s']:.2f}"
        lag = "-" if r["src_lag_s"] is None else f"{r['src_lag_s']:.2f}"
        lines.append(f"{r['id']:>3} {r['start_s']:>7.2f}-{r['end_s']:<7.2f} {r['audio_end_s']:>7.2f} {first:>7}"
                     f" {r['src_at_s']:>7.2f}{mark} {lag:>6} {transl:>7}  {text}")
    lines += ["", f"{'seconds':<34}{'n':>6}" + "".join(f"{k:>7}" for k in _STAT_KEYS)]
    for key, label in _SUMMARY_ROWS:
        s = summary[key]
        if s:
            lines.append(f"{label:<34}{s['n']:>6}" + "".join(f"{s[k]:>7.2f}" for k in _STAT_KEYS))
    lines += [
        "",
        f"{summary['captions']} captions; speech captioned up to {run['captioned_until_s']:.1f} s of"
        f" {audio['duration_s']:.1f} s; {run['failed_chunks']} failed chunks, {run['dropped_chunks']} dropped"
        f" ({run['dropped_audio_s']:.1f} s of audio); {summary['failed_translations']} failed translations",
        f"ran in {run['wall_s']:.1f} s ({run['speed']}x real time); CPU {run['cpu_per_audio_s']} core-s per"
        f" second of audio; model load {run['model_load_s']:.1f} s",
    ]
    if summary["closed_by_flush"]:
        lines.append("* closed only because the audio ended: not counted in 'last word -> final text',"
                     " 'waiting for more audio' or the translation lag.")
    lines.append("Not included: up to 0.12 s before the overlay polls, and the sound card's input delay."
                 + ("" if report["clock"] == "real" else " Simulated clock, one thread: cross-check with --realtime."))
    return "\n".join(lines)


def _seconds(text: str) -> float:
    """A length of time from the command line: a number, zero or more."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value >= 0):
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds, zero or more")
    return value


def parse_set(pairs: Sequence[str]) -> dict:
    """--set KEY=VALUE overrides: KEY is a settings.json key, VALUE is JSON (or a bare string) of that key's type."""
    out = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or key not in DEFAULTS:
            raise ValueError(f"--set expects KEY=VALUE with a settings key, got {pair!r}")
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
        default = DEFAULTS[key]
        if isinstance(default, str) and not isinstance(value, str):
            value = raw  # text that happens to read as a JSON number, true or null: an API key of digits
        if isinstance(default, bool):
            ok = isinstance(value, bool)
        elif isinstance(default, (int, float)):
            ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        else:
            ok = isinstance(value, str)
        if not ok:
            raise ValueError(f"--set {key}: expected a value like {json.dumps(default)}, got {raw!r}")
        out[key] = value
    return out


def _check_writable(path: str) -> None:
    """Raise what open(path, "w") would, as far as that can be told without creating or emptying the file."""
    if os.path.isdir(path):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), path)
    folder = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(folder):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)
    if not os.access(path if os.path.exists(path) else folder, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        # Output sent to a file on Windows is in the ANSI code page: text it lacks is written as \uXXXX
        # instead of ending the run with an error. (A stream put in place of the real one may not have this.)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    parser = argparse.ArgumentParser(
        prog="livesubs-bench",  # the description as a literal, not from __doc__: python -OO removes docstrings
        description="Offline latency bench: replay a recording through the app's own pipeline.",
    )
    parser.add_argument("audio", help="recording to replay: a 16 kHz 16-bit WAV, or anything FFmpeg can decode (m4a, mp3)")
    parser.add_argument("--json", metavar="PATH", help="also write the full report as JSON ('-': JSON on stdout, table on stderr)")
    parser.add_argument("--set", metavar="KEY=VALUE", action="append", default=[],
                        help="override a setting, e.g. --set model_name=base.en --set low_power_mode=false")
    parser.add_argument("--saved-settings", action="store_true",
                        help="start from this machine's saved settings instead of the defaults of a fresh install")
    translation = parser.add_mutually_exclusive_group()
    translation.add_argument("--translate", action="store_true",
                             help="translate with the configured translator (default: no translation, recognition only)")
    translation.add_argument("--translate-cost", metavar="SECONDS", type=_seconds,
                             help="stand-in translator that takes this long per caption: no key, no network")
    parser.add_argument("--script", metavar="PATH",
                        help="JSON script for a scripted recognizer in place of the speech model")
    parser.add_argument("--realtime", action="store_true",
                        help="play the file at real speed through the threaded pipeline, exactly as the app runs it")
    parser.add_argument("--no-text", action="store_true", help="leave caption text out of the table and the JSON")
    args = parser.parse_args(argv)

    try:
        settings = load_settings() if args.saved_settings else dict(DEFAULTS)
        settings.update(parse_set(args.set))
        provider = settings.get("translator_provider") or "deepl"
        provider = provider.strip().lower() if isinstance(provider, str) else ""  # as build_translator reads it
        if args.translate and provider == "deepl" and not settings.get("deepl_key"):
            # The app refuses to start like this; a run would report instant "translations" that all failed.
            raise ValueError("--translate with DeepL needs a key: use --saved-settings, choose another"
                             " translator_provider with --set, or measure with --translate-cost")
        if args.translate and provider == "libretranslate":
            # The app does not start like this either. A run would send every caption to MyMemory, the
            # client's fallback, and report those calls as LibreTranslate's.
            base = settings.get("libre_api_base", "http://127.0.0.1:5000")
            if not LocalTranslatorService(base_url=base).healthcheck():
                raise ValueError(f"--translate with LibreTranslate needs the service at {base} to answer: start it"
                                 " first (the bench does not), or measure with --translate-cost")
        script = None
        if args.script:
            with open(args.script, encoding="utf-8") as f:
                script = json.load(f)
        if args.json and args.json != "-":
            _check_writable(args.json)  # now, not after a long run
        report = run_bench(args.audio, settings, script=script, translate=args.translate,
                           translate_cost_s=args.translate_cost, realtime=args.realtime, include_text=not args.no_text)
    except Exception as e:
        print(f"livesubs-bench: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    table = format_table(report)
    try:
        if args.json == "-":
            print(table, file=sys.stderr)
            json.dump(report, sys.stdout, indent=2)  # ASCII only: complete and valid in whatever encoding stdout has
            print()
        else:
            print(table)
            if args.json:
                with open(args.json, "w", encoding="utf-8") as f:
                    json.dump(report, f, ensure_ascii=False, indent=2)
    except OSError as e:  # what _check_writable could not foresee
        print(f"livesubs-bench: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 1 if report["run"]["failed_chunks"] or report["summary"]["failed_translations"] else 0


if __name__ == "__main__":
    sys.exit(main())
