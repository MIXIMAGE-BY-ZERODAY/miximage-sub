"""Core typed data structures for Thai MV & Song Subtitle Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class PresetSpec:
    """Formatting specification for an MV subtitle preset."""

    name: str
    label_th: str
    max_lines: int
    target_min_chars: int
    max_chars_per_line: int
    target_min_duration: float
    max_duration: float
    default_breathing_gap_ms: int


PRESET_SPECS: dict[str, PresetSpec] = {
    "pop_ballad": PresetSpec(
        name="pop_ballad",
        label_th="Standard Pop / Ballad (1 บรรทัด/คิว • ~15–38 ตัวอักษร)",
        max_lines=1,
        target_min_chars=15,
        max_chars_per_line=38,
        target_min_duration=2.0,
        max_duration=4.5,
        default_breathing_gap_ms=75,
    ),
    "rap_fast": PresetSpec(
        name="rap_fast",
        label_th="Rap / Fast Bars (สูงสุด 2 บรรทัด/คิว • ~38–44 ตัวอักษร/บรรทัด)",
        max_lines=2,
        target_min_chars=20,
        max_chars_per_line=42,
        target_min_duration=1.2,
        max_duration=4.5,
        default_breathing_gap_ms=60,
    ),
}


def get_preset_spec(preset_name: str) -> PresetSpec:
    """Look up a PresetSpec by name, defaulting safely to 'pop_ballad'."""
    return PRESET_SPECS.get((preset_name or "pop_ballad").strip().lower(), PRESET_SPECS["pop_ballad"])


@dataclass
class WordTiming:
    """Single word or sub-phrase token with aligned start/end timestamps in seconds."""

    word: str
    start: float
    end: float
    probability: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class RawSegment:
    """Raw ASR or forced-alignment segment prior to MV line-wrapping and cue polish."""

    text: str
    start: float
    end: float
    words: list[WordTiming] = field(default_factory=list)
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass
class SubtitleCue:
    """Final formatted broadcast subtitle cue ready for SRT/VTT export."""

    index: int
    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def lines(self) -> list[str]:
        return [line.strip() for line in self.text.splitlines() if line.strip()]

    @property
    def line_count(self) -> int:
        return len(self.lines)

    @property
    def max_line_length(self) -> int:
        cue_lines = self.lines
        return max((len(line) for line in cue_lines), default=0)

    def to_table_row(self) -> list[object]:
        """Convert cue to a row suitable for the interactive Gradio Dataframe editor."""
        return [self.index, round(self.start, 3), round(self.end, 3), self.text]


@dataclass
class LyricsCleanOptions:
    """Configuration flags controlling Suno / raw song sheet lyrics cleaning."""

    slice_from_lyrics_header: bool = True
    strip_metadata_lines: bool = True
    strip_brackets: bool = True
    strip_parentheses: bool = True
    strip_sustain_marks: bool = True
    collapse_blank_lines: bool = True


@dataclass
class CleanedLyricsResult:
    """Detailed result returned by the lyrics parser."""

    raw_text: str
    cleaned_text: str
    lines: list[str]
    detected_title: Optional[str] = None
    sliced_header: bool = False
    removed_tags_count: int = 0

    @property
    def is_empty(self) -> bool:
        return len(self.lines) == 0


@dataclass
class ProcessingOptions:
    """End-to-end options for a single MV subtitle generation job."""

    model_name: str = "large-v3-turbo"
    language: str = "th"
    preset: str = "pop_ballad"
    use_vocal_separation: bool = True
    device: str = "auto"
    breathing_gap_ms: int = 75
    min_cue_duration: float = 0.65
    max_cue_duration: float = 4.5
    max_chars_per_line: Optional[int] = None
    suppress_hallucinations: bool = True
    cleanup_temp_files: bool = True
    lyrics_clean_options: LyricsCleanOptions = field(default_factory=LyricsCleanOptions)

    def resolved_max_chars(self) -> int:
        spec = get_preset_spec(self.preset)
        if self.max_chars_per_line is not None and self.max_chars_per_line >= 10:
            return int(self.max_chars_per_line)
        return spec.max_chars_per_line

    def resolved_max_lines(self) -> int:
        return get_preset_spec(self.preset).max_lines

    def resolved_language(self) -> Optional[str]:
        lang = (self.language or "").strip().lower()
        if not lang or lang == "auto":
            return None
        return lang


@dataclass
class PipelineResult:
    """Output bundle produced by the SubtitlePipeline orchestrator."""

    mode: str
    media_stem: str
    media_duration: float
    device_used: str
    compute_type_used: str
    model_used: str
    preset_used: str
    vocal_separated: bool
    raw_lyrics: str
    cleaned_lyrics: str
    cues: list[SubtitleCue]
    srt_content: str
    vtt_content: str
    srt_path: Path
    vtt_path: Path
    warnings: list[str] = field(default_factory=list)
    elapsed_sec: float = 0.0
