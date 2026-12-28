"""Strict .SRT and .VTT subtitle serializer, parser, validator, and file exporter."""

from __future__ import annotations

import math
import re
from pathlib import Path

from src.audio_utils import sanitize_media_stem
from src.config import SubtitleFormatError
from src.models import SubtitleCue

_SRT_TS_RE = re.compile(r"^(\d{2,}):(\d{2}):(\d{2}),(\d{3})$")
_VTT_TS_FULL_RE = re.compile(r"^(\d{2,}):(\d{2}):(\d{2})\.(\d{3})$")
_VTT_TS_SHORT_RE = re.compile(r"^(\d{2}):(\d{2})\.(\d{3})$")


def _seconds_to_ms(seconds: float) -> int:
    if math.isnan(seconds) or math.isinf(seconds) or seconds < -1e-6:
        raise SubtitleFormatError(
            user_message_th=f"ค่าเวลาซับไตเติลไม่ถูกต้อง ({seconds})",
            detail=f"Invalid timestamp seconds: {seconds}",
        )
    return max(0, int(round(seconds * 1000.0)))


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into strict SRT timestamp `HH:MM:SS,mmm`."""
    total_ms = _seconds_to_ms(seconds)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_vtt_timestamp(seconds: float) -> str:
    """Format seconds into strict WebVTT timestamp `HH:MM:SS.mmm`."""
    total_ms = _seconds_to_ms(seconds)
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{millis:03d}"


def parse_timestamp(raw_ts: str, fmt: str = "any") -> float:
    """Parse an SRT (`HH:MM:SS,mmm`) or VTT (`HH:MM:SS.mmm` / `MM:SS.mmm`) timestamp to seconds."""
    token = raw_ts.strip()
    hours = 0
    minutes = 0
    secs = 0
    millis = 0

    if fmt in {"srt", "any"}:
        m_srt = _SRT_TS_RE.match(token)
        if m_srt:
            hours, minutes, secs, millis = (int(g) for g in m_srt.groups())
            return _validate_time_parts(hours, minutes, secs, millis, token)
        if fmt == "srt":
            raise SubtitleFormatError(
                user_message_th=f"รูปแบบเวลา .SRT ไม่ถูกต้อง: '{token}' (ต้องเป็น HH:MM:SS,mmm)",
                detail=f"Invalid SRT timestamp: {token!r}",
            )

    if fmt in {"vtt", "any"}:
        m_vtt = _VTT_TS_FULL_RE.match(token)
        if m_vtt:
            hours, minutes, secs, millis = (int(g) for g in m_vtt.groups())
            return _validate_time_parts(hours, minutes, secs, millis, token)
        m_short = _VTT_TS_SHORT_RE.match(token)
        if m_short:
            minutes, secs, millis = (int(g) for g in m_short.groups())
            return _validate_time_parts(0, minutes, secs, millis, token)

    raise SubtitleFormatError(
        user_message_th=f"รูปแบบเวลาซับไตเติลไม่ถูกต้อง: '{token}'",
        detail=f"Timestamp {token!r} did not match format={fmt!r}",
    )


def _validate_time_parts(
    hours: int,
    minutes: int,
    secs: int,
    millis: int,
    raw_token: str,
) -> float:
    if minutes >= 60 or secs >= 60 or millis >= 1000 or hours < 0:
        raise SubtitleFormatError(
            user_message_th=f"ค่านาทีหรือวินาทีในเวลา '{raw_token}' เกินขอบเขตที่กำหนด",
            detail=f"Out-of-range timestamp components in {raw_token!r}",
        )
    return hours * 3600.0 + minutes * 60.0 + secs + (millis / 1000.0)


def normalize_and_reindex_cues(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Return a clean copy of cues with normalized line endings and sequential 1-based indices."""
    normalized: list[SubtitleCue] = []
    for idx, cue in enumerate(cues, start=1):
        clean_lines = [
            line.strip()
            for line in cue.text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        ]
        normalized.append(
            SubtitleCue(
                index=idx,
                start=round(cue.start, 3),
                end=round(cue.end, 3),
                text="\n".join(clean_lines),
            )
        )
    return normalized


def validate_cues(
    cues: list[SubtitleCue],
    allow_empty: bool = False,
    strict_indices: bool = True,
) -> list[str]:
    """Strictly validate a sequence of SubtitleCue objects; return non-fatal warnings."""
    if not cues:
        if allow_empty:
            return []
        raise SubtitleFormatError(
            user_message_th="ไม่พบรายการซับไตเติล กรุณาตรวจสอบว่าไฟล์มีเสียงร้องหรือเนื้อเพลงถูกต้อง",
            detail="Empty cue list passed to validate_cues",
        )

    warnings: list[str] = []
    prev_end_ms = -1

    for expected_idx, cue in enumerate(cues, start=1):
        if strict_indices and cue.index != expected_idx:
            raise SubtitleFormatError(
                user_message_th=f"ลำดับคิวซับไตเติลไม่ต่อเนื่องที่คิว #{cue.index} (คาดหวัง #{expected_idx})",
                detail=f"Non-sequential cue index {cue.index} != {expected_idx}",
            )

        clean_text = cue.text.strip()
        if not clean_text:
            raise SubtitleFormatError(
                user_message_th=f"คิวซับไตเติลที่ #{cue.index} ไม่มีข้อความ",
                detail=f"Empty text in cue #{cue.index}",
            )

        if "-->" in clean_text:
            raise SubtitleFormatError(
                user_message_th=f"คิวซับไตเติลที่ #{cue.index} มีเครื่องหมาย '-->' ซึ่งไม่อนุญาตในมาตรฐาน SRT/VTT",
                detail=f"Forbidden '-->' token in cue #{cue.index} payload",
            )

        start_ms = _seconds_to_ms(cue.start)
        end_ms = _seconds_to_ms(cue.end)

        if end_ms <= start_ms:
            raise SubtitleFormatError(
                user_message_th=(
                    f"คิวที่ #{cue.index} มีเวลาจบ ({cue.end:.3f}s) น้อยกว่าหรือเท่ากับเวลาเริ่ม ({cue.start:.3f}s)"
                ),
                detail=f"Cue #{cue.index} end_ms ({end_ms}) <= start_ms ({start_ms})",
            )

        if prev_end_ms >= 0 and start_ms < prev_end_ms:
            raise SubtitleFormatError(
                user_message_th=(
                    f"เวลาซับไตเติลซ้อนทับกันระหว่างคิวที่ #{cue.index - 1} และคิวที่ #{cue.index}"
                ),
                detail=f"Cue #{cue.index} start_ms ({start_ms}) overlaps previous end_ms ({prev_end_ms})",
            )

        if cue.line_count > 2:
            warnings.append(
                f"คิวที่ #{cue.index} มี {cue.line_count} บรรทัด (มาตรฐาน MV แนะนำไม่เกิน 1–2 บรรทัด)"
            )

        prev_end_ms = end_ms

    return warnings


def serialize_srt(cues: list[SubtitleCue], allow_empty: bool = False) -> str:
    """Serialize SubtitleCue items into strict UTF-8 SubRip (.SRT) text."""
    ready = normalize_and_reindex_cues(cues)
    validate_cues(ready, allow_empty=allow_empty, strict_indices=True)
    if not ready:
        return ""

    blocks: list[str] = []
    for cue in ready:
        start_ts = format_srt_timestamp(cue.start)
        end_ts = format_srt_timestamp(cue.end)
        blocks.append(f"{cue.index}\n{start_ts} --> {end_ts}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"


def serialize_vtt(cues: list[SubtitleCue], allow_empty: bool = False) -> str:
    """Serialize SubtitleCue items into strict UTF-8 WebVTT (.VTT) text."""
    ready = normalize_and_reindex_cues(cues)
    validate_cues(ready, allow_empty=allow_empty, strict_indices=True)
    if not ready:
        return "WEBVTT\n"

    blocks: list[str] = ["WEBVTT"]
    for cue in ready:
        start_ts = format_vtt_timestamp(cue.start)
        end_ts = format_vtt_timestamp(cue.end)
        blocks.append(f"{cue.index}\n{start_ts} --> {end_ts}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"


def parse_srt(srt_text: str) -> list[SubtitleCue]:
    """Strictly parse and validate an .SRT string into a list of SubtitleCue objects."""
    if srt_text is None:
        raise SubtitleFormatError(
            user_message_th="ข้อมูลไฟล์ .SRT ว่างเปล่า",
            detail="None passed to parse_srt",
        )

    cleaned = srt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise SubtitleFormatError(
            user_message_th="ไฟล์ .SRT ไม่มีข้อมูลซับไตเติล",
            detail="Empty SRT content",
        )

    raw_blocks = re.split(r"\n\s*\n", cleaned)
    cues: list[SubtitleCue] = []

    for block_num, block in enumerate(raw_blocks, start=1):
        lines = [ln.rstrip() for ln in block.split("\n") if ln.strip() != ""]
        if len(lines) < 3:
            raise SubtitleFormatError(
                user_message_th=f"โครงสร้างไฟล์ .SRT ผิดพลาดที่บล็อกลำดับที่ {block_num}",
                detail=f"SRT block #{block_num} has fewer than 3 lines: {block!r}",
            )

        try:
            idx = int(lines[0].strip())
        except ValueError as exc:
            raise SubtitleFormatError(
                user_message_th=f"หมายเลขคิวในไฟล์ .SRT ไม่ใช่ตัวเลขที่บล็อกที่ {block_num}: '{lines[0]}'",
                detail=f"Invalid SRT index line {lines[0]!r}",
            ) from exc

        timing_line = lines[1].strip()
        if "-->" not in timing_line:
            raise SubtitleFormatError(
                user_message_th=f"ไม่พบเครื่องหมาย '-->' คั่นเวลาในไฟล์ .SRT คิวที่ #{idx}",
                detail=f"Missing '-->' in SRT timing line: {timing_line!r}",
            )

        parts = timing_line.split("-->")
        if len(parts) != 2:
            raise SubtitleFormatError(
                user_message_th=f"บรรทัดระบุเวลาในไฟล์ .SRT ผิดรูปแบบที่คิว #{idx}",
                detail=f"Malformed SRT timing line: {timing_line!r}",
            )

        start_sec = parse_timestamp(parts[0].strip(), fmt="srt")
        end_token = parts[1].strip().split()[0]
        end_sec = parse_timestamp(end_token, fmt="srt")
        payload = "\n".join(ln.strip() for ln in lines[2:] if ln.strip())

        cues.append(SubtitleCue(index=idx, start=start_sec, end=end_sec, text=payload))

    validate_cues(cues, allow_empty=False, strict_indices=True)
    return cues


def parse_vtt(vtt_text: str) -> list[SubtitleCue]:
    """Strictly parse and validate a WebVTT (.VTT) string into a list of SubtitleCue objects."""
    if vtt_text is None:
        raise SubtitleFormatError(
            user_message_th="ข้อมูลไฟล์ .VTT ว่างเปล่า",
            detail="None passed to parse_vtt",
        )

    cleaned = vtt_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise SubtitleFormatError(
            user_message_th="ไฟล์ .VTT ไม่มีข้อมูล",
            detail="Empty VTT content",
        )

    blocks = re.split(r"\n\s*\n", cleaned)
    header_line = blocks[0].split("\n")[0].strip()
    if not (header_line == "WEBVTT" or header_line.startswith("WEBVTT ") or header_line.startswith("WEBVTT\t")):
        raise SubtitleFormatError(
            user_message_th="ไฟล์ .VTT ต้องขึ้นต้นด้วยส่วนหัว 'WEBVTT'",
            detail=f"Missing WEBVTT header; got {header_line!r}",
        )

    cues: list[SubtitleCue] = []
    cue_counter = 0

    for block in blocks[1:]:
        lines = [ln.rstrip() for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue

        first_head = lines[0].strip()
        if first_head.startswith(("NOTE", "STYLE", "REGION")):
            continue

        if "-->" in first_head:
            timing_line = first_head
            payload_lines = lines[1:]
            cue_counter += 1
            cue_index = cue_counter
        elif len(lines) >= 2 and "-->" in lines[1]:
            cue_counter += 1
            try:
                cue_index = int(first_head)
            except ValueError:
                cue_index = cue_counter
            timing_line = lines[1].strip()
            payload_lines = lines[2:]
        else:
            raise SubtitleFormatError(
                user_message_th=f"โครงสร้างคิวในไฟล์ .VTT ผิดพลาดใกล้บล็อก '{first_head}'",
                detail=f"Invalid VTT block without '-->': {block!r}",
            )

        parts = timing_line.split("-->")
        if len(parts) != 2:
            raise SubtitleFormatError(
                user_message_th=f"บรรทัดระบุเวลาในไฟล์ .VTT ผิดรูปแบบ: '{timing_line}'",
                detail=f"Malformed VTT timing line: {timing_line!r}",
            )

        start_sec = parse_timestamp(parts[0].strip(), fmt="vtt")
        # WebVTT allows cue settings after end timestamp (e.g. "00:00:04.000 align:center")
        end_token = parts[1].strip().split()[0]
        end_sec = parse_timestamp(end_token, fmt="vtt")
        payload = "\n".join(ln.strip() for ln in payload_lines if ln.strip())

        cues.append(SubtitleCue(index=cue_index, start=start_sec, end=end_sec, text=payload))

    reindexed = normalize_and_reindex_cues(cues)
    validate_cues(reindexed, allow_empty=False, strict_indices=True)
    return reindexed


def validate_srt(srt_text: str) -> list[SubtitleCue]:
    """Validate raw .SRT string and return parsed cues."""
    return parse_srt(srt_text)


def validate_vtt(vtt_text: str) -> list[SubtitleCue]:
    """Validate raw .VTT string and return parsed cues."""
    return parse_vtt(vtt_text)


def export_subtitle_files(
    cues: list[SubtitleCue],
    output_dir: Path | str,
    media_stem: str,
) -> tuple[Path, Path, str, str]:
    """Write validated `<media_stem>.srt` and `<media_stem>.vtt` UTF-8 files to disk."""
    safe_stem = sanitize_media_stem(media_stem)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    srt_content = serialize_srt(cues)
    vtt_content = serialize_vtt(cues)

    srt_path = out_dir / f"{safe_stem}.srt"
    vtt_path = out_dir / f"{safe_stem}.vtt"

    srt_path.write_text(srt_content, encoding="utf-8", newline="\n")
    vtt_path.write_text(vtt_content, encoding="utf-8", newline="\n")

    return srt_path, vtt_path, srt_content, vtt_content
