"""TXT and SRT output files."""
import pytest

from livesubs.srt_writer import SrtWriter, TxtWriter, fmt_ts


@pytest.mark.parametrize("seconds, expected", [
    (0, "00:00:00,000"),
    (1.5, "00:00:01,500"),
    (59.9996, "00:01:00,000"),
    (61.25, "00:01:01,250"),
    (3661.007, "01:01:01,007"),
    (-3, "00:00:00,000"),
])
def test_fmt_ts(seconds, expected):
    assert fmt_ts(seconds) == expected


def test_srt_blocks_are_numbered_and_timed_from_the_session_start(tmp_path):
    path = tmp_path / "out.srt"
    writer = SrtWriter(str(path), session_start_monotonic=1000.0)
    writer.open()
    writer.write_caption(1001.0, 1002.5, "Hello", "你好")
    writer.write_caption(1003.0, 1004.0, "Bye", "")
    writer.close()

    assert path.read_text(encoding="utf-8") == (
        "1\n00:00:01,000 --> 00:00:02,500\nHello\n你好\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nBye\n\n"
    )


def test_srt_times_never_run_backwards_or_negative(tmp_path):
    path = tmp_path / "out.srt"
    writer = SrtWriter(str(path), session_start_monotonic=1000.0)
    writer.open()
    writer.write_caption(990.0, 985.0, "Early", "")
    writer.close()

    assert "00:00:00,000 --> 00:00:00,000" in path.read_text(encoding="utf-8")


def test_srt_creates_missing_folders(tmp_path):
    path = tmp_path / "new" / "folder" / "out.srt"
    writer = SrtWriter(str(path))
    writer.open()
    writer.close()

    assert path.exists()


def test_txt_has_a_header_then_source_and_translation_lines(tmp_path):
    path = tmp_path / "out.txt"
    writer = TxtWriter(str(path))
    writer.open()
    writer.write_line(" Hello ", "你好")
    writer.write_line("Only source", "")
    writer.close()

    header, *lines = path.read_text(encoding="utf-8").splitlines()
    assert header.startswith("# GuiLiveSubs session ")
    assert lines == ["Hello", "你好", "Only source"]


@pytest.mark.parametrize("writer", [TxtWriter(""), SrtWriter("")])
def test_a_writer_without_a_path_is_a_no_op(writer):
    writer.open()
    if isinstance(writer, TxtWriter):
        writer.write_line("a", "b")
    else:
        writer.write_caption(0.0, 1.0, "a", "b")
    writer.close()
    writer.close()  # closing twice is fine
