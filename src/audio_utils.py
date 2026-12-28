"""Media validation, FFprobe inspection, FFmpeg WAV extraction, and temp workspace cleanup."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Optional, Type

from src.config import (
     SUPPORTED_MEDIA_EXTENSIONS,
    AudioExtractionError,
    MediaValidationError,
)

logger = logging.getLogger(__name__)

_INVALID_FILENAME_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


@dataclass(frozen=True)
class MediaProbeInfo:
    """Metadata extracted from a media container via ffprobe."""

    duration: float
    has_audio: bool
    codec_name: str
    sample_rate: int
    channels: int


def sanitize_media_stem(media_path: Path | str) -> str:
    """Return a filesystem-safe stem preserving Thai and English characters."""
    raw_stem = Path(media_path).stem.strip()
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", raw_stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or "subtitle_output"


def _resolve_binary(binary_name_or_path: str) -> Optional[str]:
    candidate = Path(binary_name_or_path)
    if candidate.is_file():
        return str(candidate)
    return shutil.which(binary_name_or_path)


def check_ffmpeg_available(
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> tuple[str, str]:
    """Verify both ffmpeg and ffprobe binaries exist and execute properly."""
    resolved_ffmpeg = _resolve_binary(ffmpeg_bin)
    resolved_ffprobe = _resolve_binary(ffprobe_bin)

    if not resolved_ffmpeg or not resolved_ffprobe:
        missing = []
        if not resolved_ffmpeg:
            missing.append(f"ffmpeg ({ffmpeg_bin})")
        if not resolved_ffprobe:
            missing.append(f"ffprobe ({ffprobe_bin})")
        raise AudioExtractionError(
            user_message_th=(
                "ไม่พบโปรแกรม FFmpeg / FFprobe ในระบบ กรุณาติดตั้ง FFmpeg ก่อนใช้งาน "
                "(บน Google Colab รัน: !apt-get install -y ffmpeg)"
            ),
            detail=f"Missing binaries: {', '.join(missing)}",
        )

    return resolved_ffmpeg, resolved_ffprobe


def validate_media_file(media_path: Path | str) -> Path:
    """Validate that the uploaded media path exists, is non-empty, and has a supported format."""
    if not media_path:
        raise MediaValidationError(
            user_message_th="กรุณาอัปโหลดไฟล์เพลงหรือวิดีโอ MV ก่อนเริ่มสร้างซับไตเติล",
            detail="Empty media_path provided",
        )

    path = Path(media_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        raise MediaValidationError(
            user_message_th=f"ไม่พบไฟล์มีเดียที่อัปโหลด: {path.name}",
            detail=f"File does not exist: {path}",
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise MediaValidationError(
            user_message_th=f"ไฟล์มีเดีย '{path.name}' มีขนาด 0 ไบต์ (ไฟล์ว่างเปล่าหรือเสียหาย)",
            detail=f"Zero-byte file: {path}",
        )

    ext = path.suffix.lower()
    if ext not in SUPPORTED_MEDIA_EXTENSIONS:
        allowed_str = ", ".join(SUPPORTED_MEDIA_EXTENSIONS)
        raise MediaValidationError(
            user_message_th=(
                f"ไม่รองรับนามสกุลไฟล์ '{ext or '(ไม่มีนามสกุล)'}' "
                f"กรุณาอัปโหลดไฟล์เสียงหรือวิดีโอ เช่น MP3, WAV, FLAC, M4A, MP4, MOV, MKV"
            ),
            detail=f"Unsupported extension {ext!r}; supported: {allowed_str}",
        )

    return path


def probe_media(
    media_path: Path | str,
    ffprobe_bin: str = "ffprobe",
) -> MediaProbeInfo:
    """Inspect duration and audio stream availability using ffprobe."""
    path = validate_media_file(media_path)
    resolved_ffprobe = _resolve_binary(ffprobe_bin)
    if not resolved_ffprobe:
        raise AudioExtractionError(
            user_message_th="ไม่พบโปรแกรม FFprobe ในระบบ กรุณาติดตั้ง FFmpeg ก่อนใช้งาน",
            detail=f"ffprobe binary not found: {ffprobe_bin}",
        )

    cmd = [
        resolved_ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=codec_type,codec_name,sample_rate,channels,duration",
        "-of",
        "json",
        str(path),
    ]

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError(
            user_message_th="การตรวจสอบไฟล์มีเดียใช้เวลานานเกินกำหนด ไฟล์อาจเสียหาย",
            detail=f"ffprobe timed out on {path}: {exc}",
        ) from exc
    except OSError as exc:
        raise AudioExtractionError(
            user_message_th="ไม่สามารถเรียกใช้งาน FFprobe เพื่อตรวจสอบไฟล์เสียงได้",
            detail=f"OS error invoking ffprobe: {exc}",
        ) from exc

    if proc.returncode != 0:
        raise AudioExtractionError(
            user_message_th=f"ไม่สามารถอ่านข้อมูลไฟล์มีเดีย '{path.name}' ได้ (ไฟล์อาจเสียหายหรือเข้ารหัสไม่ถูกต้อง)",
            detail=f"ffprobe failed (code={proc.returncode}): {proc.stderr.strip()}",
        )

    try:
        payload = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise AudioExtractionError(
            user_message_th="ข้อมูลโครงสร้างไฟล์มีเดียจาก FFprobe ผิดพลาด",
            detail=f"Invalid ffprobe JSON: {exc}",
        ) from exc

    streams = payload.get("streams") or []
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    if not audio_streams:
        raise MediaValidationError(
            user_message_th=(
                f"ไฟล์ '{path.name}' ไม่มีแทร็กเสียง (Audio Stream) "
                "กรุณาอัปโหลดไฟล์เพลงหรือวิดีโอที่มีเสียงร้อง/ดนตรี"
            ),
            detail=f"No audio streams found in {path}",
        )

    primary_audio = audio_streams[0]
    fmt = payload.get("format") or {}

    duration = 0.0
    for raw_dur in (fmt.get("duration"), primary_audio.get("duration")):
        if raw_dur is not None:
            try:
                val = float(raw_dur)
                if val > 0:
                    duration = val
                    break
            except (TypeError, ValueError):
                continue

    if duration <= 0.05:
        raise MediaValidationError(
            user_message_th=f"ไฟล์มีเดีย '{path.name}' มีความยาวสั้นเกินไปหรือไม่สามารถระบุความยาวได้",
            detail=f"Invalid duration probed ({duration}s) for {path}",
        )

    try:
        sample_rate = int(primary_audio.get("sample_rate") or 0)
    except (TypeError, ValueError):
        sample_rate = 0

    try:
        channels = int(primary_audio.get("channels") or 0)
    except (TypeError, ValueError):
        channels = 0

    return MediaProbeInfo(
        duration=duration,
        has_audio=True,
        codec_name=str(primary_audio.get("codec_name") or "unknown"),
        sample_rate=sample_rate,
        channels=channels,
    )


def probe_media_duration(
    media_path: Path | str,
    ffprobe_bin: str = "ffprobe",
) -> float:
    """Convenience helper returning validated media duration in seconds."""
    return probe_media(media_path=media_path, ffprobe_bin=ffprobe_bin).duration


def _run_ffmpeg_wav_extract(
    input_path: Path,
    output_wav: Path,
    sample_rate: int,
    channels: int,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    resolved_ffmpeg = _resolve_binary(ffmpeg_bin)
    if not resolved_ffmpeg:
        raise AudioExtractionError(
            user_message_th="ไม่พบโปรแกรม FFmpeg ในระบบ กรุณาติดตั้ง FFmpeg ก่อนใช้งาน",
            detail=f"ffmpeg binary not found: {ffmpeg_bin}",
        )

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolved_ffmpeg,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(channels),
        str(output_wav),
    ]

    logger.info(
        "Extracting WAV (%d Hz, %d ch) from %s -> %s",
        sample_rate,
        channels,
        input_path.name,
        output_wav.name,
    )

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioExtractionError(
            user_message_th="การแปลงไฟล์เสียงด้วย FFmpeg ใช้เวลานานเกินกำหนด",
            detail=f"ffmpeg timed out extracting {input_path}: {exc}",
        ) from exc
    except OSError as exc:
        raise AudioExtractionError(
            user_message_th="ไม่สามารถเรียกใช้งาน FFmpeg เพื่อแปลงไฟล์เสียงได้",
            detail=f"OS error invoking ffmpeg: {exc}",
        ) from exc

    if proc.returncode != 0 or not output_wav.exists() or output_wav.stat().st_size == 0:
        raise AudioExtractionError(
            user_message_th="เกิดข้อผิดพลาดในการแยกเสียงจากไฟล์มีเดียด้วย FFmpeg",
            detail=(
                f"ffmpeg failed (code={proc.returncode}) for {input_path}: "
                f"{proc.stderr.strip()}"
            ),
        )

    return output_wav


def extract_wav_for_demucs(
    media_path: Path | str,
    output_wav: Path | str,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract 44.1kHz stereo 16-bit PCM WAV optimized for Demucs htdemucs vocal isolation."""
    return _run_ffmpeg_wav_extract(
        input_path=Path(media_path),
        output_wav=Path(output_wav),
        sample_rate=44100,
        channels=2,
        ffmpeg_bin=ffmpeg_bin,
    )


def extract_wav_for_asr(
    audio_path: Path | str,
    output_wav: Path | str,
    ffmpeg_bin: str = "ffmpeg",
) -> Path:
    """Extract 16kHz mono 16-bit PCM WAV optimized for Faster-Whisper & Stable-TS."""
    return _run_ffmpeg_wav_extract(
        input_path=Path(audio_path),
        output_wav=Path(output_wav),
        sample_rate=16000,
        channels=1,
        ffmpeg_bin=ffmpeg_bin,
    )


def prune_stale_directories(base_dir: Path, max_age_sec: int = 21600) -> int:
    """Delete old per-run directories under base_dir older than max_age_sec."""
    if not base_dir.exists():
        return 0

    now = time.time()
    removed = 0
    for child in base_dir.iterdir():
        if not child.is_dir():
            continue
        try:
            age = now - child.stat().st_mtime
            if age > max_age_sec:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


class WorkspaceTempManager:
    """Context manager managing isolated per-run temporary directories and guaranteed cleanup."""

    def __init__(
        self,
        base_temp_dir: Path,
        cleanup_on_exit: bool = True,
    ) -> None:
        self.base_temp_dir = base_temp_dir
        self.cleanup_on_exit = cleanup_on_exit
        self.run_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        self.run_dir = (self.base_temp_dir / "runs" / self.run_id).resolve()

    def __enter__(self) -> Path:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        return self.run_dir

    def cleanup(self) -> None:
        """Delete the per-run temporary directory containing heavy intermediate WAV files."""
        if self.run_dir.exists():
            shutil.rmtree(self.run_dir, ignore_errors=True)
            logger.debug("Cleaned up temporary run directory: %s", self.run_dir)

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        if self.cleanup_on_exit:
            self.cleanup()
