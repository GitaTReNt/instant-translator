"""The main window, driven without a display, microphone or model."""
import pytest

pytest.importorskip("PyQt6.QtWidgets", reason="PyQt6 is not installed", exc_type=ImportError)

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from livesubs import settings, ui  # noqa: E402
from livesubs.events import Caption  # noqa: E402
from livesubs.srt_writer import SrtWriter, TxtWriter  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication(["tests"])


@pytest.fixture
def make_window(qapp, monkeypatch):
    windows = []

    def factory(startup_mode=None, **overrides):
        stored = dict(settings.DEFAULTS, **overrides)
        monkeypatch.setattr(ui, "load_settings", lambda: dict(stored))
        monkeypatch.setattr(ui, "save_settings", lambda values: dict(settings.DEFAULTS, **values))
        window = ui.MainWindow(startup_mode=startup_mode)
        windows.append(window)
        return window

    yield factory
    for window in windows:
        window.timer.stop()
        window.close()
        window.overlay.close()


class FakeEngine:
    """Records what the window asks the engine for instead of loading a model."""

    created = []

    def __init__(self, config, sinks):
        self.config = config
        self.sinks = sinks
        self.started = False
        self.stopped = False
        FakeEngine.created.append(self)

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True


@pytest.fixture
def fake_engine(monkeypatch):
    FakeEngine.created = []
    monkeypatch.setattr(ui, "build_pipeline", FakeEngine)
    return FakeEngine


def caption(src="Hello world.", tgt="你好，世界。", start=10.0, end=11.5):
    return Caption(1, src, start, end, tgt=tgt, tgt_final=True)


def test_a_caption_from_the_engine_is_shown_and_saved(make_window, tmp_path):
    window = make_window()
    window.txt_writer = TxtWriter(str(tmp_path / "out.txt"))
    window.txt_writer.open()
    window.srt_writer = SrtWriter(str(tmp_path / "out.srt"), session_start_monotonic=9.0)
    window.srt_writer.open()

    window.output_q.put(caption())
    window._drain()
    window._close_writers()

    assert window.overlay.src_view.toPlainText().strip() == "Hello world."
    assert window.overlay.tgt_view.toPlainText().strip() == "你好，世界。"
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines()[1:] == ["Hello world.", "你好，世界。"]
    assert (tmp_path / "out.srt").read_text(encoding="utf-8") == (
        "1\n00:00:01,000 --> 00:00:02,500\nHello world.\n你好，世界。\n\n"
    )


def test_a_translation_identical_to_the_source_is_flagged(make_window):
    window = make_window()

    window.output_q.put(caption(src="Hello", tgt="hello"))
    window._drain()

    assert window.overlay.tgt_view.toPlainText().strip() == "[untranslated] hello"


def test_hiding_the_source_line_still_saves_it(make_window, tmp_path):
    window = make_window(show_source=False)
    window.txt_writer = TxtWriter(str(tmp_path / "out.txt"))
    window.txt_writer.open()

    window.output_q.put(caption())
    window._drain()
    window._close_writers()

    assert window.overlay.src_view.toPlainText() == ""
    assert "Hello world." in (tmp_path / "out.txt").read_text(encoding="utf-8")


def test_the_overlay_keeps_only_the_newest_lines(make_window):
    window = make_window(max_lines=3)

    for i in range(6):
        window.output_q.put(caption(src=f"line {i}", tgt=f"行 {i}"))
    window._drain()

    assert window.overlay.tgt_view.toPlainText().split() == ["行", "3", "行", "4", "行", "5"]


def test_a_caption_that_is_not_complete_is_neither_shown_nor_saved(make_window, tmp_path):
    # Every caption arrives twice: with its source text only, then with its translation.
    window = make_window()
    window.txt_writer = TxtWriter(str(tmp_path / "out.txt"))
    window.txt_writer.open()
    window.srt_writer = SrtWriter(str(tmp_path / "out.srt"), session_start_monotonic=9.0)
    window.srt_writer.open()

    window.output_q.put(Caption(1, "Hello world.", 10.0, 11.5))  # no translation yet
    window.output_q.put(Caption(2, "Hello wor", 10.0, 11.0, tgt="你好", src_final=False, tgt_final=True))  # tentative
    window._drain()

    assert window.output_q.empty()
    assert window.overlay.src_view.toPlainText() == ""
    assert window.overlay.tgt_view.toPlainText() == ""
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines()[1:] == []
    assert (tmp_path / "out.srt").read_text(encoding="utf-8") == ""

    window.output_q.put(Caption(1, "Hello world.", 10.0, 11.5))
    window.output_q.put(caption())  # the complete revision, behind an incomplete one in the same pass
    window._drain()
    window._close_writers()

    assert window.overlay.src_view.toPlainText().strip() == "Hello world."
    assert window.overlay.tgt_view.toPlainText().strip() == "你好，世界。"
    assert (tmp_path / "out.txt").read_text(encoding="utf-8").splitlines()[1:] == ["Hello world.", "你好，世界。"]
    assert (tmp_path / "out.srt").read_text(encoding="utf-8") == (
        "1\n00:00:01,000 --> 00:00:02,500\nHello world.\n你好，世界。\n\n"
    )


def test_start_with_default_settings_runs_the_low_power_configuration(make_window, fake_engine):
    window = make_window(translator_provider="mymemory")

    window.start()

    (engine,) = fake_engine.created
    assert engine.started
    assert window.engine is engine
    assert engine.config.model_name == "tiny.en"
    assert engine.config.word_timestamps is False  # low-power mode forces this off
    assert engine.config.min_chunk_ms == 900
    assert engine.config.max_sil_ms == 450
    assert engine.config.translator_provider == "mymemory"
    assert not window.btn_start.isEnabled() and window.btn_stop.isEnabled()

    window.stop()

    assert engine.stopped and window.engine is None
    assert window.btn_start.isEnabled() and not window.btn_stop.isEnabled()


def test_start_gives_the_engine_one_sink_the_put_of_the_output_queue(make_window, fake_engine):
    window = make_window(translator_provider="mymemory")

    window.start()

    (sink,) = fake_engine.created[0].sinks
    assert sink == window.output_q.put
    assert sink.__self__ is window.output_q


def test_an_english_only_model_is_swapped_for_auto_detect(make_window, fake_engine):
    window = make_window(translator_provider="mymemory", source_lang="AUTO", low_power_mode=False, model_name="small.en")

    window.start()

    assert fake_engine.created[0].config.model_name == "small"


def test_deepl_free_keys_go_to_the_free_endpoint(make_window, fake_engine):
    window = make_window(translator_provider="deepl", deepl_key="abc:fx")

    window.start()

    assert fake_engine.created[0].config.deepl_api_base == "https://api-free.deepl.com"


def test_deepl_without_a_key_refuses_to_start(make_window, fake_engine, monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args[1]))
    window = make_window(translator_provider="deepl", deepl_key="")

    window.start()

    assert shown == ["Missing API Key"]
    assert fake_engine.created == [] and window.engine is None


def test_an_engine_that_fails_to_start_is_reported_and_logged(make_window, monkeypatch, caplog):
    def broken_engine(config, sinks):
        raise RuntimeError("model file is corrupt")

    shown = []
    monkeypatch.setattr(ui, "build_pipeline", broken_engine)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: shown.append(args[1]))
    window = make_window(translator_provider="mymemory")

    with caplog.at_level("ERROR", logger="livesubs.ui"):
        window.start()

    assert shown == ["Engine Error"]
    assert window.engine is None and window.btn_start.isEnabled()
    assert "The recognition engine failed to start" in caplog.text
    assert "model file is corrupt" in caplog.text


def test_an_engine_that_fails_to_start_leaves_no_output_file_open(make_window, monkeypatch, tmp_path):
    opened = []

    def broken_engine(config, sinks):
        opened.extend([window.txt_writer, window.srt_writer])  # both files are open by now
        raise RuntimeError("model file is corrupt")

    monkeypatch.setattr(ui, "build_pipeline", broken_engine)
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: None)
    window = make_window(
        translator_provider="mymemory",
        save_txt=True,
        save_txt_path=str(tmp_path / "out.txt"),
        save_srt=True,
        save_srt_path=str(tmp_path / "out.srt"),
    )

    window.start()

    txt, srt = opened
    assert isinstance(txt, TxtWriter) and isinstance(srt, SrtWriter)
    assert txt._f is None and srt._f is None  # closed, so the files are not held until the app quits
    assert window.txt_writer is None and window.srt_writer is None
    assert window.engine is None and window.btn_start.isEnabled()


@pytest.mark.parametrize("mode, provider, autostart", [
    ("local", "libretranslate", True),
    ("cloud", "deepl", False),
])
def test_startup_mode_overrides_the_saved_translator(make_window, mode, provider, autostart):
    window = make_window(startup_mode=mode, translator_provider="mymemory")

    assert window.data["translator_provider"] == provider
    assert window.data["libre_autostart"] is autostart


def test_preferences_dialog_round_trips_every_setting(qapp):
    dialog = ui.Prefs(dict(settings.DEFAULTS))

    assert dialog.values() == settings.DEFAULTS
