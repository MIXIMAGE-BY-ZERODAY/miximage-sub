"""Unit tests for Suno production sheet and Thai/English lyrics cleaning."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.lyrics_parser import (
    clean_lyrics,
    clean_lyrics_detailed,
    detect_dominant_language,
    extract_lyric_lines,
    read_lyrics_file,
)
from src.models import LyricsCleanOptions


def test_clean_full_thai_suno_production_sheet() -> None:
    suno_sheet = """
*ชื่อเพลง : คืนที่ดาวไม่หลับ (Sleepless Stars)
*สไตร์ : Thai Pop Ballad, Acoustic Guitar, Female Vocal, 74 BPM
*เนกทีป : EDM, Heavy Metal, Male Vocal, Autotune
*เนื้อเพลง :

[Intro]
(กีตาร์โปร่งบรรเลงเบาๆ 4 ห้อง)

[Verse 1]
มองดูดาวบนฟ้า~~~ ในคืนที่เงียบเหงา (ร้องเบาๆ นุ่มลึก)
ลมหนาวพัดมาเบา~เบา ใจยังคิดถึงเธอ

[Pre-Chorus]
（เสียงประสานแผ่วเบา）
ต่อให้เวลาจะผ่านไปนานแค่ไหน~

[Chorus]
ยังรักเธอเหมือนเดิม~~~ ไม่เคยเปลี่ยนไป ((ขึ้นเสียงสูง มีพลัง))
Still loving you tonight~ under the starlight [Strings swell]

［Guitar Solo］
(โซโล่กีตาร์ไฟฟ้า 8 ห้อง)

[Outro]
♪ หลับตาลงนะคนดี~~~ ♫ (กระซิบเบาๆ...)
[Fade out]
[End]

*ปกเพลง : หญิงสาวยืนมองท้องฟ้ายามค่ำคืนสไตล์อนิเมะ
"""
    result = clean_lyrics_detailed(suno_sheet)

    assert result.sliced_header is True
    assert result.detected_title == "คืนที่ดาวไม่หลับ (Sleepless Stars)"
    assert result.removed_tags_count >= 10

    expected_lines = [
        "มองดูดาวบนฟ้า ในคืนที่เงียบเหงา",
        "ลมหนาวพัดมาเบาเบา ใจยังคิดถึงเธอ",
        "ต่อให้เวลาจะผ่านไปนานแค่ไหน",
        "ยังรักเธอเหมือนเดิม ไม่เคยเปลี่ยนไป",
        "Still loving you tonight under the starlight",
        "หลับตาลงนะคนดี",
    ]
    assert result.lines == expected_lines
    assert "*ชื่อเพลง" not in result.cleaned_text
    assert "*สไตร์" not in result.cleaned_text
    assert "*เนกทีป" not in result.cleaned_text
    assert "*ปกเพลง" not in result.cleaned_text
    assert "[" not in result.cleaned_text
    assert "(" not in result.cleaned_text
    assert "~" not in result.cleaned_text


def test_clean_suno_metadata_without_explicit_lyrics_header() -> None:
    raw = """*ชื่อเพลง: รักสุดท้าย
*สไตล์: T-Pop Modern Synth
*เนกาทีฟ: Rock, Screaming
[Verse 1]
เธอคือความฝัน~~~ ที่ฉันตามหา (ร้องเต็มเสียง)
ไม่ว่าพรุ่งนี้จะเป็นอย่างไร~
"""
    result = clean_lyrics_detailed(raw)
    assert result.lines == [
        "เธอคือความฝัน ที่ฉันตามหา",
        "ไม่ว่าพรุ่งนี้จะเป็นอย่างไร",
    ]


def test_english_line_starting_with_word_lyrics_is_not_mistaken_for_header() -> None:
    raw = """Lyrics of our love still echo in the rain~
เมื่อฝนโปรยลงมาในคืนนี้ [Chorus] (softly)
"""
    result = clean_lyrics_detailed(raw)
    assert result.sliced_header is False
    assert result.lines == [
        "Lyrics of our love still echo in the rain",
        "เมื่อฝนโปรยลงมาในคืนนี้",
    ]


def test_ascii_word_tilde_separation_and_options_toggle() -> None:
    raw = "[Hook] oh~yeah รักเธอ~~~ (ad-lib)"
    assert clean_lyrics(raw) == "oh yeah รักเธอ"

    keep_parens_opts = LyricsCleanOptions(
        strip_brackets=True,
        strip_parentheses=False,
        strip_sustain_marks=True,
    )
    assert clean_lyrics(raw, options=keep_parens_opts) == "oh yeah รักเธอ (ad-lib)"


def test_only_tags_and_instrumental_directions_yields_empty_result() -> None:
    raw = """*ชื่อเพลง : Instrumental Demo
*เนื้อเพลง :
[Intro]
(เปียโนบรรเลงเดี่ยว)
~~~
[Outro]
"""
    result = clean_lyrics_detailed(raw)
    assert result.is_empty is True
    assert result.cleaned_text == ""
    assert result.lines == []


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp874"])
def test_read_lyrics_file_encodings(tmp_path: Path, encoding: str) -> None:
    sample = "*เนื้อเพลง:\n[Verse]\nคิดถึงเธอทุกคืน~~~ (เบาๆ)\n"
    txt_file = tmp_path / f"lyrics_{encoding}.txt"
    txt_file.write_bytes(sample.encode(encoding))

    loaded = read_lyrics_file(txt_file)
    lines = extract_lyric_lines(clean_lyrics(loaded))
    assert lines == ["คิดถึงเธอทุกคืน"]


def test_detect_dominant_language() -> None:
    assert detect_dominant_language("ยังรักเธอ Still loving you") == "th"
    assert detect_dominant_language("Still loving you under the starlight") == "en"
    assert detect_dominant_language("12345") == "th"
