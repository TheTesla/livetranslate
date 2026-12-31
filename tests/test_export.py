from livetranslate.export import Line, to_srt, to_text

LINES = [Line(3661.5, 3663.25, "Guten Tag.", {"en": "Hello."}), Line(3663.0, 3665.0, "Danke."),
         Line(3670, 3670, "Ja.", {"en": "Yes."})]


def test_text_in_source_and_translation():
    assert to_text(LINES) == "Guten Tag.\nDanke.\nJa.\n"
    assert to_text(LINES, "en") == "Hello.\nYes.\n"
    assert to_text([]) == ""


def test_srt_time_format():
    assert to_srt(LINES[:1]) == "1\n01:01:01,500 --> 01:01:03,250\nGuten Tag.\n\n"


def test_srt_never_overlaps():
    assert "01:01:01,500 --> 01:01:03,000" in to_srt(LINES)


def test_missing_translation_is_skipped_and_numbers_stay_gapless():
    srt = to_srt(LINES, "en")
    assert "Danke" not in srt and srt.startswith("1\n") and "\n\n2\n" in srt


def test_very_short_line_stays_readable():
    assert "01:01:10,000 --> 01:01:11,000" in to_srt(LINES)


def test_line_breaks_inside_a_line_cannot_break_the_file():
    assert to_srt([Line(0, 2, "a\n\n2\nb")]).count("\n\n") == 1
