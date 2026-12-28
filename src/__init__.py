"""Thai MV & Song Subtitle Studio core package."""

from src.config import (
    AppConfig,
    AudioExtractionError,
    LyricsParseError,
    MediaValidationError,
    SubtitleFormatError,
    SubtitleStudioError,
    TranscriptionError,
    VocalSeparationError,
)
from src.models import (
    CleanedLyricsResult,
    LyricsCleanOptions,
    PipelineResult,
    PresetSpec,
    ProcessingOptions,
    RawSegment,
    SubtitleCue,
    WordTiming,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AppConfig",
    "SubtitleStudioError",
    "MediaValidationError",
    "AudioExtractionError",
    "VocalSeparationError",
    "LyricsParseError",
    "TranscriptionError",
    "SubtitleFormatError",
    "WordTiming",
    "RawSegment",
    "SubtitleCue",
    "PresetSpec",
    "LyricsCleanOptions",
    "CleanedLyricsResult",
    "ProcessingOptions",
    "PipelineResult",
]
