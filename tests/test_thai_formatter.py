"""Unit tests for PyThaiNLP MV subtitle formatting, presets, hallucination filtering, and timing polish."""

from __future__ import annotations

import re

from src.models import ProcessingOptions, RawSegment, SubtitleCue, WordTiming
from src.thai_formatter import (
    filter_hallucinations,
    format_segments_to_mv_cues,
    polish_cue_timings,
    tokenize_mv_words,
    wrap_two_balanced_lines,
)


def _make_char_timed_segment(text: str, start: float, end: float) -> RawSegment:
    """Simulate Stable-TS subword timings across a Thai/bilingual lyric line."""
    tokens = tokenize_mv_words(text)
    non_space = [t for t in tokens if not t.isspace()]
    dur = max(0.2, end - start)
    step = dur / max(1, len(non_space))
    words: list[WordTiming] = []
    idx = 0
    for tok in tokens:
        if tok.isspace():
            continue
        w_s = start + idx * step
        w_e = start + (idx + 1) * step
        words.append(WordTiming(word=tok, start=w_s, end=w_e, probability=0.96))
        idx += 1
    return RawSegment(text=text, start=start, end=end, words=words)


def test_tokenize_mv_words_preserves_text_and_contractions() -> None:
    sample = "ยังรักเธอเหมือนเดิมๆ Please don't cry ในคืนที่ I'm lonely!"
    tokens = tokenize_mv_words(sample)

    assert "".join(tokens) == sample
    assert "don't" in tokens
    assert "I'm" in tokens
    # Repetition mark ๆ and trailing ! must remain attached to their preceding word
    assert any(tok.endswith("ๆ") and len(tok) > 1 for tok in tokens)
    assert any(tok.endswith("!") and len(tok) > 1 for tok in tokens)


def test_pop_ballad_preset_splits_long_thai_line_into_single_line_cues_without_breaking_words() -> None:
    long_line = (
        "มองดูดาวบนฟ้ายามค่ำคืนที่เงียบเหงาเหลือเกิน "
        "ในวันที่ไม่มีเธออยู่เคียงข้างกายเหมือนวันวาน"
    )
    known_words = [t for t in tokenize_mv_words(long_line) if not t.isspace()]
    seg = _make_char_timed_segment(long_line, start=10.0, end=17.2)

    opts = ProcessingOptions(preset="pop_ballad", breathing_gap_ms=75)
    cues = format_segments_to_mv_cues(
        segments=[seg],
        options=opts,
        is_lyrics_guided=True,
        media_duration=30.0,
    )

    assert len(cues) >= 2
    for cue in cues:
        # Standard Pop/Ballad must strictly produce 1 line per cue <= 38 chars
        assert cue.line_count == 1
        assert len(cue.text) <= 38
        assert cue.duration <= 4.5 + 1e-6

    # Reconstruct non-whitespace characters to prove zero spelling drift and zero broken words
    expected_compact = re.sub(r"\s+", "", long_line)
    actual_compact = re.sub(r"\s+", "", "".join(c.text for c in cues))
    assert actual_compact == expected_compact

    # Every boundary between consecutive cues must align with a valid PyThaiNLP word token boundary
    reconstructed_prefixes: set[str] = set()
    acc = ""
    for w in known_words:
        acc += w
        reconstructed_prefixes.add(acc)

    running = ""
    for cue in cues:
        running += re.sub(r"\s+", "", cue.text)
        assert running in reconstructed_prefixes


def test_rap_fast_preset_wraps_two_balanced_lines() -> None:
    rap_bar = (
        "วิ่งตามความฝันท่ามกลางแสงไฟในเมืองใหญ่ "
        "ไม่เคยหยุดพักแม้ใครจะบอกว่ามันไกลเกินไป"
    )
    seg = _make_char_timed_segment(rap_bar, start=4.0, end=7.8)
    opts = ProcessingOptions(preset="rap_fast", breathing_gap_ms=60)

    cues = format_segments_to_mv_cues(
        segments=[seg],
        options=opts,
        is_lyrics_guided=True,
        media_duration=20.0,
    )

    assert len(cues) == 1
    cue = cues[0]
    assert cue.line_count == 2
    for line in cue.lines:
        assert len(line) <= 44
    # Balanced check: difference between line 1 and line 2 should be modest
    assert abs(len(cue.lines[0]) - len(cue.lines[1])) <= 12


def test_wrap_two_balanced_lines_keeps_english_words_intact() -> None:
    bilingual = "คืนนี้ฉันยังคงคิดถึงเธอ Still dreaming about your smile under the moonlight"
    wrapped = wrap_two_balanced_lines(bilingual, max_chars_per_line=42)
    lines = wrapped.splitlines()
    assert len(lines) == 2
    assert "dreaming" in wrapped
    assert "moonlight" in wrapped


def test_hallucination_filter_removes_instrumental_artifacts_in_auto_mode() -> None:
    segments = [
        RawSegment(text="[ดนตรี]", start=0.0, end=4.0),
        RawSegment(text="มองดูดาวบนฟ้าในคืนนี้", start=5.0, end=7.8, avg_logprob=-0.2, no_speech_prob=0.05),
        RawSegment(text="ขอบคุณสำหรับการรับชมครับ", start=12.0, end=15.0, avg_logprob=-0.4, no_speech_prob=0.3),
        RawSegment(text="Thank you for watching!", start=16.0, end=18.0),
        RawSegment(text="ฮา ฮา ฮา ฮา ฮา ฮา", start=19.0, end=22.0, avg_logprob=-1.2, no_speech_prob=0.85),
    ]

    filtered = filter_hallucinations(segments)
    assert len(filtered) == 1
    assert filtered[0].text == "มองดูดาวบนฟ้าในคืนนี้"

    # In Lyrics-Guided mode, user lyrics are NEVER dropped by the hallucination filter
    guided_cues = format_segments_to_mv_cues(
        segments=[RawSegment(text="Thank you for watching my heart", start=2.0, end=4.5)],
        options=ProcessingOptions(preset="pop_ballad", suppress_hallucinations=True),
        is_lyrics_guided=True,
    )
    assert len(guided_cues) == 1
    assert guided_cues[0].text == "Thank you for watching my heart"


def test_timing_polish_enforces_breathing_gaps_and_silent_instrumental_breaks() -> None:
    draft = [
        # Stretched alignment before a 15-second guitar solo (10.0 -> 22.0 should cap to <= 4.5s)
        SubtitleCue(index=1, start=10.0, end=22.0, text="จบประโยคก่อนเข้าท่อนโซโล่กีตาร์"),
        # Two tight back-to-back cues after solo with slight overlap
        SubtitleCue(index=2, start=30.0, end=32.5, text="กลับมาร้องท่อนฮุกอีกครั้ง"),
        SubtitleCue(index=3, start=32.48, end=35.2, text="ยังรักเธอเหมือนเดิมไม่เปลี่ยนแปลง"),
    ]

    polished = polish_cue_timings(
        draft_cues=draft,
        breathing_gap_ms=80,
        max_cue_duration=4.5,
        media_duration=40.0,
    )

    assert len(polished) == 3
    # Cue 1 capped at 4.5s, leaving 14.5s..30.0s completely silent during guitar solo!
    assert polished[0].end == 14.5
    assert (polished[1].start - polished[0].end) >= 15.0

    # Exact 80ms breathing gap between Cue 2 and Cue 3, zero overlap
    gap_2_3 = round(polished[2].start - polished[1].end, 3)
    assert gap_2_3 >= 0.080
    assert polished[1].end < polished[2].start
