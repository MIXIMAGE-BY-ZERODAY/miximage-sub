"""Lyrics parser & cleaner for Suno production sheets and raw Thai/English song lyrics."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

from src.config import LyricsParseError
from src.models import CleanedLyricsResult, LyricsCleanOptions

# Detect title metadata before slicing so we can optionally surface it in logs/UI
_TITLE_LINE_RE = re.compile(
    r"^\s*(?:[\*\#\-\>\u2022]+\s*)?(?:ชื่อเพลง|song\s*title|title)\s*[:：\-—]+\s*(.+?)\s*$",
    re.IGNORECASE,
)

# Detect explicit "*เนื้อเพลง" / "เนื้อเพลง:" / "Lyrics:" section header
_LYRICS_HEADER_STARRED_RE = re.compile(
    r"^\s*(?:[\*\#]+)\s*\*{0,2}\s*(?:เนื้อเพลง|เนื้อร้อง|lyrics?)\s*\*{0,2}\s*(?:[:：\-—]+\s*(.*))?$",
    re.IGNORECASE,
)
_LYRICS_HEADER_PLAIN_RE = re.compile(
    r"^\s*(?:เนื้อเพลง|เนื้อร้อง|lyrics?)\s*(?:[:：]+\s*(.*))?$",
    re.IGNORECASE,
)

# Detect footer non-lyric blocks sometimes appended at the bottom of Suno sheets
_FOOTER_HEADER_RE = re.compile(
    r"^\s*\*+\s*(?:ปกเพลง|ภาพปก|เครดิต|หมายเหตุ|คำแนะนำ|cover\s*prompt|image\s*prompt|notes?)(?=\s|[:：\-—\(\[\*]|$).*$",
    re.IGNORECASE,
)

# Detect standalone starred or key:value Suno metadata lines even when *เนื้อเพลง was omitted
# Note: Do not use \b after Thai words because Python `re` treats Thai combining tone/karan marks
# (e.g. ์ in สไตล์) as non-word characters.
_STARRED_METADATA_LINE_RE = re.compile(
    r"^\s*\*+\s*(?:"
    r"ชื่อเพลง|สไตร์|สไตล์|แนวเพลง|เนกทีป|เนกาทีฟ|ไม่เอา|ความยาว|จังหวะ|คีย์|โทน|อารมณ์|"
    r"เสียงร้อง|นักร้อง|ศิลปิน|ผู้แต่ง|ดนตรี|โปรดิวเซอร์|หมายเหตุ|ปกเพลง|ภาพปก|เครดิต|"
    r"title|song\s*title|style(?:\s+of\s+music)?|music\s+style|genre|"
    r"negative(?:\s+prompt)?|exclude(?:\s+styles?)?|bpm|tempo|key|mood|vocal(?:s)?|prompt"
    r")(?=\s|[:：\-—\(\[\*]|$).*$",
    re.IGNORECASE,
)

_KEYVAL_METADATA_LINE_RE = re.compile(
    r"^\s*(?:"
    r"ชื่อเพลง|สไตร์|สไตล์|แนวเพลง|เนกทีป|เนกาทีฟ|ไม่เอา|"
    r"song\s*title|style\s+of\s+music|music\s+style|negative\s+prompt|exclude\s+styles?"
    r")\s*[:：\-—].*$",
    re.IGNORECASE,
)

_HORIZONTAL_RULE_RE = re.compile(r"^\s*[-=_*~]{3,}\s*$")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")

# Single-line and bounded multi-line bracket / parenthesis matchers (ASCII & Fullwidth)
_SQUARE_BRACKET_RE = re.compile(r"\[[^\[\]]{0,400}\]|［[^［］]{0,400}］")
_PAREN_RE = re.compile(r"\([^()]{0,400}\)|（[^（）]{0,400}）")

# Catch unclosed standalone structural section tags e.g. "[Verse 1" or "(Intro"
_UNCLOSED_SECTION_TAG_RE = re.compile(
    r"^\s*[\[\(（［]\s*(?:"
    r"intro|outro|verse|chorus|pre[\s\-]?chorus|post[\s\-]?chorus|hook|bridge|solo|"
    r"instrumental|interlude|break|drop|end|ending|fade\s*out|guitar\s*solo|piano\s*solo|"
    r"อินโทร|เอาท์โทร|ท่อนฮุก|ท่อนแยก|ดนตรี|โซโล่|จบเพลง"
    r")(?=\s|[:：\-—\]\)）］0-9]|$)[^\n]*$",
    re.IGNORECASE,
)

# Sustain marks (~ and Unicode wave variants) plus decorative music note symbols
_SUSTAIN_AND_ORNAMENT_RE = re.compile(r"[~～〰∼♪♫♬♩]+")

# A valid lyric line must retain at least one Thai character, letter, or digit
_HAS_SPOKEN_CHAR_RE = re.compile(r"[A-Za-z0-9\u0E00-\u0E7F]")


def read_lyrics_file(file_path: Path | str) -> str:
    """Read a `.txt` lyrics file safely supporting UTF-8, UTF-8-SIG, UTF-16, and Thai CP874."""
    path = Path(file_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise LyricsParseError(
            user_message_th=f"ไม่พบไฟล์เนื้อเพลงที่อัปโหลด: {path.name}",
            detail=f"Lyrics file does not exist: {path}",
        )

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return ""

    # Check BOM-prefixed UTF-16 first; never try BOM-less UTF-16 before CP874 because
    # arbitrary even-length single-byte Thai CP874 strings would decode into mojibake CJK codepoints.
    if raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            return raw_bytes.decode("utf-16")
        except UnicodeDecodeError:
            pass

    for encoding in ("utf-8-sig", "utf-8", "cp874", "tis-620"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise LyricsParseError(
        user_message_th=(
            f"ไม่สามารถอ่านรหัสอักขระของไฟล์เนื้อเพลง '{path.name}' ได้ "
            "กรุณาบันทึกไฟล์เป็น UTF-8 (.txt)"
        ),
        detail=f"Failed decoding {path} with utf-8/utf-16/cp874",
    )


def _match_lyrics_header(line: str) -> tuple[bool, str]:
    """Check if a line is a '*เนื้อเพลง' / 'Lyrics:' section header and return any inline remainder."""
    m_star = _LYRICS_HEADER_STARRED_RE.match(line)
    if m_star:
        return True, (m_star.group(1) or "").strip()

    m_plain = _LYRICS_HEADER_PLAIN_RE.match(line)
    if m_plain:
        return True, (m_plain.group(1) or "").strip()

    return False, ""


def _strip_nested_pattern(text: str, pattern: re.Pattern[str]) -> tuple[str, int]:
    """Iteratively remove all occurrences (including nested pairs) of `pattern`."""
    total_removed = 0
    current = text
    for _ in range(8):
        current, count = pattern.subn(" ", current)
        if count == 0:
            break
        total_removed += count
    return current, total_removed


def clean_lyrics_detailed(
    raw_text: str,
    options: Optional[LyricsCleanOptions] = None,
) -> CleanedLyricsResult:
    """Clean Suno metadata headers, `[...]` cues, `(...)` vocal directions, and `~` sustain marks."""
    opts = options or LyricsCleanOptions()
    if not raw_text or not raw_text.strip():
        return CleanedLyricsResult(
            raw_text=raw_text or "",
            cleaned_text="",
            lines=[],
            detected_title=None,
            sliced_header=False,
            removed_tags_count=0,
        )

    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    raw_lines = normalized.split("\n")

    detected_title: Optional[str] = None
    for line in raw_lines[:20]:
        m_title = _TITLE_LINE_RE.match(line)
        if m_title:
            candidate_title = m_title.group(1).strip()
            if candidate_title:
                detected_title = candidate_title
                break

    sliced_header = False
    working_lines = list(raw_lines)

    if opts.slice_from_lyrics_header:
        for idx, line in enumerate(working_lines):
            is_header, trailing = _match_lyrics_header(line)
            if is_header:
                sliced_header = True
                after_header = working_lines[idx + 1 :]
                if trailing:
                    working_lines = [trailing, *after_header]
                else:
                    working_lines = after_header
                break

    # Trim footer prompt blocks (e.g. *ปกเพลง / *ภาพปก) and standalone metadata headers
    filtered_lines: list[str] = []
    for line in working_lines:
        if opts.strip_metadata_lines and _FOOTER_HEADER_RE.match(line):
            break
        if _HORIZONTAL_RULE_RE.match(line):
            continue
        if opts.strip_metadata_lines and (
            _STARRED_METADATA_LINE_RE.match(line) or _KEYVAL_METADATA_LINE_RE.match(line)
        ):
            continue
        filtered_lines.append(line)

    body = "\n".join(filtered_lines)
    removed_tags = 0

    if opts.strip_brackets:
        body, n_brackets = _strip_nested_pattern(body, _SQUARE_BRACKET_RE)
        removed_tags += n_brackets

    if opts.strip_parentheses:
        body, n_parens = _strip_nested_pattern(body, _PAREN_RE)
        removed_tags += n_parens

    cleaned_stanza_lines: list[str] = []
    sung_lines: list[str] = []

    for raw_line in body.split("\n"):
        line = raw_line.strip()
        if not line:
            cleaned_stanza_lines.append("")
            continue

        if opts.strip_brackets or opts.strip_parentheses:
            if _UNCLOSED_SECTION_TAG_RE.match(line):
                removed_tags += 1
                continue

        # Strip leading markdown bullet asterisks if someone wrote "* รักเธอ..."
        line = re.sub(r"^\s*[\*\u2022]+\s+", "", line)

        if opts.strip_sustain_marks:
            # If ~ sits directly between two ASCII letters with no space (e.g. "oh~yeah"),
            # replace with a single space; otherwise remove sustain marks cleanly ("ฟ้า~~~" -> "ฟ้า").
            line = re.sub(r"(?<=[A-Za-z])[~～〰∼]+(?=[A-Za-z])", " ", line)
            line = _SUSTAIN_AND_ORNAMENT_RE.sub("", line)

        # Collapse multiple horizontal spaces and trim stray spacing before common punctuation
        line = re.sub(r"[ \t]{2,}", " ", line).strip()

        if not line or not _HAS_SPOKEN_CHAR_RE.search(line):
            continue

        cleaned_stanza_lines.append(line)
        sung_lines.append(line)

    if opts.collapse_blank_lines:
        collapsed: list[str] = []
        prev_blank = True
        for line in cleaned_stanza_lines:
            if line == "":
                if not prev_blank:
                    collapsed.append("")
                prev_blank = True
            else:
                collapsed.append(line)
                prev_blank = False
        while collapsed and collapsed[-1] == "":
            collapsed.pop()
        cleaned_text = "\n".join(collapsed)
    else:
        cleaned_text = "\n".join(cleaned_stanza_lines).strip()

    return CleanedLyricsResult(
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        lines=sung_lines,
        detected_title=detected_title,
        sliced_header=sliced_header,
        removed_tags_count=removed_tags,
    )


def clean_lyrics(
    raw_text: str,
    options: Optional[LyricsCleanOptions] = None,
) -> str:
    """Convenience wrapper returning the cleaned lyrics string."""
    return clean_lyrics_detailed(raw_text=raw_text, options=options).cleaned_text


def extract_lyric_lines(cleaned_or_edited_text: str) -> list[str]:
    """Extract non-empty sung lyric lines from user-reviewed cleaned lyrics text."""
    if not cleaned_or_edited_text:
        return []
    lines: list[str] = []
    for raw_line in cleaned_or_edited_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        cleaned = re.sub(r"[ \t]{2,}", " ", _ZERO_WIDTH_RE.sub("", raw_line)).strip()
        if cleaned and _HAS_SPOKEN_CHAR_RE.search(cleaned):
            lines.append(cleaned)
    return lines


def detect_dominant_language(text: str) -> str:
    """Detect whether lyric text is primarily Thai ('th') or English ('en')."""
    thai_chars = len(re.findall(r"[\u0E00-\u0E7F]", text))
    latin_chars = len(re.findall(r"[A-Za-z]", text))
    if thai_chars > 0:
        return "th"
    if latin_chars > 0:
        return "en"
    return "th"
