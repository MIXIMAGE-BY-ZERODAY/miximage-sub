"""End-to-end pipeline, subprocess isolation, CPU fallback, and Gradio UI smoke tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
import wave
import math
import struct
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest

from src.config import AppConfig, MediaValidationError, detect_compute_backend
from src.models import ProcessingOptions, RawSegment, WordTiming
from src.pipeline import SubtitlePipeline
from src.subtitle_io import parse_srt, parse_vtt
from src.vocal_separator import build_demucs_command
from ui.gradio_app import create_gradio_app, handle_clean_lyrics


def _write_synthetic_stereo_wav(
    target_path: Path,
    duration_sec: float = 6.0,
    sample_rate: int = 44100,
) -> Path:
    """Create a valid PCM stereo WAV file without external network/model assets."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = int(duration_sec * sample_rate)
    with wave.open(str(target_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            sample = int(8000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            packed = struct.pack("<hh", sample, sample)
            frames.extend(packed)
        wf.writeframes(bytes(frames))
    return target_path


def test_build_demucs_command_uses_isolated_python_subprocess(tmp_path: Path) -> None:
    in_wav = tmp_path / "input_44k_stereo.wav"
    out_dir = tmp_path / "demucs_out"
    cmd = build_demucs_command(
        input_wav=in_wav,
        output_dir=out_dir,
        model_name="htdemucs",
        device="cuda",
    )

    assert cmd[0] == sys.executable
    assert cmd[1:4] == ["-m", "demucs", "--two-stems=vocals"]
    assert "-n" in cmd and "htdemucs" in cmd
    assert "-d" in cmd and "cuda" in cmd
    assert str(in_wav) == cmd[-1]


def test_cpu_fallback_detection_when_cuda_unavailable() -> None:
    assert detect_compute_backend("cpu") == ("cpu", "int8")
    with patch("src.config.is_cuda_available", return_value=False):
        assert detect_compute_backend("auto") == ("cpu", "int8")
        assert detect_compute_backend("cuda") == ("cpu", "int8")
    with patch("src.config.is_cuda_available", return_value=True):
        assert detect_compute_backend("auto") == ("cuda", "float16")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for media pipeline test")
def test_pipeline_lyrics_guided_mode_end_to_end_and_temp_cleanup(tmp_path: Path) -> None:
    temp_root = tmp_path / "temp_work"
    export_root = tmp_path / "exports"
    config = AppConfig(
        app_temp_dir=temp_root,
        output_dir=export_root,
        default_model="small",
        default_device="cpu",
    )

    media_file = _write_synthetic_stereo_wav(
        tmp_path / "คืนที่ดาวไม่หลับ_MV.wav",
        duration_sec=8.0,
    )

    suno_lyrics = """
*ชื่อเพลง : คืนที่ดาวไม่หลับ
*สไตร์ : Thai Pop Ballad
*เนกทีป : EDM
*เนื้อเพลง :
[Intro]
(กีตาร์โปร่ง)
[Verse 1]
มองดูดาวบนฟ้า~~~ ในคืนที่เงียบเหงา (ร้องนุ่ม)
Still loving you tonight~
"""

    def _fake_demucs(
        input_wav: Path | str,
        output_dir: Path | str,
        model_name: str = "htdemucs",
        requested_device: str = "auto",
        timeout_sec: int = 1800,
    ) -> Path:
        in_p = Path(input_wav)
        assert in_p.is_file() and in_p.stat().st_size > 0
        vocals_out = Path(output_dir) / model_name / in_p.stem / "vocals.wav"
        return _write_synthetic_stereo_wav(vocals_out, duration_sec=8.0)

    def _fake_align(
        audio_16k_wav: Path | str,
        lyric_lines: list[str],
        model_name: str = "small",
        language: Optional[str] = "th",
        requested_device: str = "cpu",
        progress_callback: Any = None,
    ) -> tuple[list[RawSegment], str, str]:
        wav_16k = Path(audio_16k_wav)
        assert wav_16k.is_file() and wav_16k.stat().st_size > 0
        assert lyric_lines == [
            "มองดูดาวบนฟ้า ในคืนที่เงียบเหงา",
            "Still loving you tonight",
        ]
        if progress_callback:
            progress_callback(0.5)
            progress_callback(1.0)
        segs = [
            RawSegment(
                text=lyric_lines[0],
                start=1.0,
                end=3.6,
                words=[
                    WordTiming(word="มองดูดาวบนฟ้า", start=1.0, end=2.2),
                    WordTiming(word="ในคืนที่เงียบเหงา", start=2.3, end=3.6),
                ],
            ),
            RawSegment(
                text=lyric_lines[1],
                start=3.65,
                end=6.4,
                words=[
                    WordTiming(word="Still", start=3.65, end=4.3),
                    WordTiming(word="loving", start=4.3, end=5.0),
                    WordTiming(word="you", start=5.0, end=5.5),
                    WordTiming(word="tonight", start=5.5, end=6.4),
                ],
            ),
        ]
        return segs, "cpu", "int8"

    progress_events: list[tuple[float, str]] = []

    with (
        patch("src.pipeline.separate_vocals_subprocess", side_effect=_fake_demucs) as mock_demucs,
        patch("src.pipeline.align_lyrics_with_audio", side_effect=_fake_align) as mock_align,
    ):
        pipeline = SubtitlePipeline(config=config)
        result = pipeline.run(
            media_path=media_file,
            raw_lyrics=suno_lyrics,
            options=ProcessingOptions(
                model_name="small",
                preset="pop_ballad",
                use_vocal_separation=True,
                device="cpu",
                breathing_gap_ms=80,
            ),
            progress_callback=lambda f, msg: progress_events.append((f, msg)),
        )

    assert mock_demucs.call_count == 1
    assert mock_align.call_count == 1
    assert result.mode == "lyrics_sync"
    assert result.vocal_separated is True
    assert result.media_stem == "คืนที่ดาวไม่หลับ_MV"
    assert result.srt_path.name == "คืนที่ดาวไม่หลับ_MV.srt"
    assert result.vtt_path.name == "คืนที่ดาวไม่หลับ_MV.vtt"
    assert result.srt_path.is_file()
    assert result.vtt_path.is_file()

    # Verify zero spelling drift & strict SRT/VTT validity
    parsed_srt = parse_srt(result.srt_content)
    parsed_vtt = parse_vtt(result.vtt_content)
    assert [c.text for c in parsed_srt] == [
        "มองดูดาวบนฟ้า ในคืนที่เงียบเหงา",
        "Still loving you tonight",
    ]
    assert parsed_srt == parsed_vtt
    assert round(parsed_srt[1].start - parsed_srt[0].end, 3) >= 0.080

    # Verify intermediate heavy WAV run folders were 100% cleaned up
    runs_dir = temp_root / "runs"
    remaining_runs = list(runs_dir.iterdir()) if runs_dir.exists() else []
    assert remaining_runs == []
    assert progress_events and progress_events[-1][0] == 1.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for media pipeline test")
def test_pipeline_auto_transcribe_filters_hallucinations(tmp_path: Path) -> None:
    config = AppConfig(
        app_temp_dir=tmp_path / "temp",
        output_dir=tmp_path / "out",
        default_model="small",
        default_device="cpu",
    )
    media_file = _write_synthetic_stereo_wav(tmp_path / "AutoSong.wav", duration_sec=7.0)

    def _fake_transcribe(
        audio_16k_wav: Path | str,
        model_name: str = "small",
        language: Optional[str] = "th",
        requested_device: str = "cpu",
        progress_callback: Any = None,
    ) -> tuple[list[RawSegment], str, str]:
        return (
            [
                RawSegment(text="[เพลง]", start=0.0, end=1.2),
                RawSegment(text="เสียงหัวใจยังเรียกหาเธอ", start=1.5, end=4.1),
                RawSegment(text="ขอบคุณที่รับชมนะครับ", start=4.8, end=6.5),
            ],
            "cpu",
            "int8",
        )

    with patch("src.pipeline.transcribe_audio_auto", side_effect=_fake_transcribe):
        pipeline = SubtitlePipeline(config=config)
        result = pipeline.run(
            media_path=media_file,
            raw_lyrics="",
            options=ProcessingOptions(
                model_name="small",
                use_vocal_separation=False,
                device="cpu",
            ),
        )

    assert result.mode == "auto_transcribe"
    assert result.vocal_separated is False
    assert len(result.cues) == 1
    assert result.cues[0].text == "เสียงหัวใจยังเรียกหาเธอ"
    assert result.srt_path.name == "AutoSong.srt"


def test_pipeline_rejects_missing_or_unsupported_media(tmp_path: Path) -> None:
    pipeline = SubtitlePipeline(config=AppConfig(app_temp_dir=tmp_path))

    with pytest.raises(MediaValidationError):
        pipeline.run(media_path=tmp_path / "missing_song.mp3")

    bad_ext = tmp_path / "notes.pdf"
    bad_ext.write_bytes(b"not media")
    with pytest.raises(MediaValidationError) as exc_info:
        pipeline.run(media_path=bad_ext)
    assert "ไม่รองรับนามสกุลไฟล์" in exc_info.value.user_message_th


def test_gradio_ui_smoke_build_and_cleaner_handler(tmp_path: Path) -> None:
    config = AppConfig(app_temp_dir=tmp_path / "tmp", output_dir=tmp_path / "exp")
    app = create_gradio_app(config=config, forced_device="cpu")
    assert app is not None

    cleaned, badge = handle_clean_lyrics(
        "*ชื่อเพลง: ทดสอบ\n*เนื้อเพลง:\n[Verse]\nรักเธอเสมอ~~~ (กระซิบ)",
        True,
        True,
        True,
        True,
    )
    assert cleaned == "รักเธอเสมอ"
    assert "Lyrics-Guided" in badge
