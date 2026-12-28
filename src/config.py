"""Application configuration, hardware detection, structured logging, and custom errors."""

from __future__ import annotations

import gc
import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

SUPPORTED_MODELS: tuple[str, ...] = (
    "large-v3-turbo",
    "large-v3",
    "medium",
    "small",
)
SUPPORTED_DEVICES: tuple[str, ...] = ("auto", "cuda", "cpu")
SUPPORTED_LANGUAGES: tuple[str, ...] = ("th", "en", "auto")
SUPPORTED_PRESETS: tuple[str, ...] = ("pop_ballad", "rap_fast")
SUPPORTED_MEDIA_EXTENSIONS: tuple[str, ...] = (
    ".mp3",
    ".wav",
    ".flac",
    ".m4a",
    ".aac",
    ".ogg",
    ".opus",
    ".wma",
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".avi",
    ".m4v",
)


class SubtitleStudioError(Exception):
    """Base application exception carrying a Thai user-facing message and backend detail."""

    def __init__(
        self,
        user_message_th: str,
        detail: str = "",
        stage: str = "general",
    ) -> None:
        self.user_message_th = user_message_th
        self.detail = detail or user_message_th
        self.stage = stage
        super().__init__(f"[{stage}] {user_message_th} | {self.detail}")


class MediaValidationError(SubtitleStudioError):
    """Raised when uploaded audio/video file is missing, empty, or unsupported."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="media_validation")


class AudioExtractionError(SubtitleStudioError):
    """Raised when FFmpeg/FFprobe is unavailable or fails to decode media."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="audio_extraction")


class VocalSeparationError(SubtitleStudioError):
    """Raised when Demucs vocal isolation subprocess fails or times out."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="vocal_separation")


class LyricsParseError(SubtitleStudioError):
    """Raised when provided lyrics file cannot be decoded or cleaned properly."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="lyrics_parser")


class TranscriptionError(SubtitleStudioError):
    """Raised when Faster-Whisper / Stable-TS transcription or forced alignment fails."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="transcription")


class SubtitleFormatError(SubtitleStudioError):
    """Raised when SRT/VTT serialization, parsing, or validation fails."""

    def __init__(self, user_message_th: str, detail: str = "") -> None:
        super().__init__(user_message_th=user_message_th, detail=detail, stage="subtitle_io")


def _parse_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None or not value.strip():
        return default
    return value.strip().lower() in {"1", "true", "yes", "on", "y"}


def _parse_int(value: Optional[str], default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        logger.warning("Invalid integer env value %r; falling back to %d", value, default)
        return default


@dataclass
class AppConfig:
    """Centralized runtime configuration loaded from environment variables."""

    hf_token: Optional[str] = field(default=None, repr=False)
    app_temp_dir: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "mv_subtitle_studio"
    )
    output_dir: Path = field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "mv_subtitle_studio" / "exports"
    )
    default_model: str = "large-v3-turbo"
    default_device: str = "auto"
    gradio_share: bool = False
    gradio_port: int = 7860
    demucs_model: str = "htdemucs"
    demucs_timeout_sec: int = 1800
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    max_export_age_sec: int = 21600

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "AppConfig":
        """Load AppConfig from environment variables (and optional .env file)."""
        if env_file is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            load_dotenv(override=False)

        raw_token = os.getenv("HF_TOKEN", "").strip() or None
        if raw_token:
            os.environ["HF_TOKEN"] = raw_token

        raw_temp = os.getenv("APP_TEMP_DIR", "").strip()
        temp_dir = (
            Path(raw_temp).expanduser().resolve()
            if raw_temp
            else (Path(tempfile.gettempdir()) / "mv_subtitle_studio").resolve()
        )

        raw_out = os.getenv("APP_OUTPUT_DIR", "").strip()
        output_dir = (
            Path(raw_out).expanduser().resolve()
            if raw_out
            else (temp_dir / "exports").resolve()
        )

        raw_model = os.getenv("DEFAULT_MODEL", "large-v3-turbo").strip()
        default_model = raw_model if raw_model in SUPPORTED_MODELS else "large-v3-turbo"
        if raw_model not in SUPPORTED_MODELS:
            logger.warning(
                "Unsupported DEFAULT_MODEL=%r; falling back to 'large-v3-turbo'",
                raw_model,
            )

        raw_device = os.getenv("DEFAULT_DEVICE", "auto").strip().lower()
        default_device = raw_device if raw_device in SUPPORTED_DEVICES else "auto"

        return cls(
            hf_token=raw_token,
            app_temp_dir=temp_dir,
            output_dir=output_dir,
            default_model=default_model,
            default_device=default_device,
            gradio_share=_parse_bool(os.getenv("GRADIO_SHARE"), default=False),
            gradio_port=_parse_int(os.getenv("GRADIO_PORT"), default=7860),
            demucs_model=os.getenv("DEMUCS_MODEL", "htdemucs").strip() or "htdemucs",
            demucs_timeout_sec=_parse_int(os.getenv("DEMUCS_TIMEOUT_SEC"), default=1800),
            ffmpeg_bin=os.getenv("FFMPEG_BIN", "ffmpeg").strip() or "ffmpeg",
            ffprobe_bin=os.getenv("FFPROBE_BIN", "ffprobe").strip() or "ffprobe",
        )

    def ensure_directories(self) -> None:
        """Create temporary working directory and export directory if needed."""
        self.app_temp_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)


def is_cuda_available() -> bool:
    """Safely check whether a usable CUDA GPU is available for PyTorch / CTranslate2."""
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return True
    except Exception:
        pass

    try:
        import ctranslate2

        get_count = getattr(ctranslate2, "get_cuda_device_count", None)
        if callable(get_count) and int(get_count()) > 0:
            return True
    except Exception:
        pass

    return False


def detect_compute_backend(requested_device: str = "auto") -> tuple[str, str]:
    """Resolve (device, compute_type) for Faster-Whisper & Demucs.

    Uses ("cuda", "float16") when CUDA is available (e.g. Google Colab T4),
    and falls back cleanly to ("cpu", "int8") when no GPU is detected.
    """
    normalized = (requested_device or "auto").strip().lower()
    if normalized == "cpu":
        return ("cpu", "int8")

    cuda_ok = is_cuda_available()
    if normalized == "cuda":
        if cuda_ok:
            return ("cuda", "float16")
        logger.warning(
            "CUDA device was requested, but no CUDA GPU is available. Falling back to CPU (int8)."
        )
        return ("cpu", "int8")

    if cuda_ok:
        return ("cuda", "float16")
    return ("cpu", "int8")


def get_hardware_summary(requested_device: str = "auto") -> str:
    """Return a concise Thai/English summary of active compute hardware for UI display."""
    device, compute_type = detect_compute_backend(requested_device)
    if device == "cuda":
        try:
            import torch

            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return f"🟢 GPU พร้อมใช้งาน: {gpu_name} ({vram_gb:.1f} GB VRAM) • โหมด {compute_type}"
        except Exception:
            return f"🟢 GPU พร้อมใช้งาน: CUDA • โหมด {compute_type}"
    return f"🟡 โหมดประมวลผล: CPU Fallback ({compute_type}) • ไม่พบการ์ดจอ CUDA"


def release_gpu_memory() -> None:
    """Force Python garbage collection and empty PyTorch CUDA caches if initialized."""
    gc.collect()
    try:
        import sys

        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
            if hasattr(torch_mod.cuda, "ipc_collect"):
                torch_mod.cuda.ipc_collect()
    except Exception as exc:
        logger.debug("Non-fatal error while clearing CUDA cache: %s", exc)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure structured application logging."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    else:
        root.setLevel(level)
