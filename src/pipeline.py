"""End-to-end MV subtitle generation orchestrator with progress callbacks and guaranteed cleanup."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable, Optional

from src.audio_utils import (
    WorkspaceTempManager,
    check_ffmpeg_available,
    extract_wav_for_asr,
    extract_wav_for_demucs,
    probe_media,
    prune_stale_directories,
    sanitize_media_stem,
    validate_media_file,
)
from src.config import (
    AppConfig,
    SubtitleStudioError,
    TranscriptionError,
    is_cuda_available,
    release_gpu_memory,
)
from src.lyrics_parser import (
    clean_lyrics_detailed,
    extract_lyric_lines,
    read_lyrics_file,
)
from src.models import (
    PipelineResult,
    ProcessingOptions,
    SubtitleCue,
)
from src.subtitle_io import export_subtitle_files, validate_cues
from src.thai_formatter import format_segments_to_mv_cues
from src.transcriber import align_lyrics_with_audio, transcribe_audio_auto
from src.vocal_separator import separate_vocals_subprocess

logger = logging.getLogger(__name__)

PipelineProgressCallback = Callable[[float, str], None]


def _notify(
    callback: Optional[PipelineProgressCallback],
    fraction: float,
    message_th: str,
) -> None:
    if callback is not None:
        clamped = max(0.0, min(1.0, float(fraction)))
        callback(clamped, message_th)


class SubtitlePipeline:
    """Orchestrates media preprocessing, Demucs isolation, Stable-TS alignment/ASR, and MV export."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig.from_env()

    def resolve_lyrics_inputs(
        self,
        raw_lyrics: Optional[str] = None,
        lyrics_file: Optional[Path | str] = None,
        edited_cleaned_lyrics: Optional[str] = None,
        options: Optional[ProcessingOptions] = None,
    ) -> tuple[str, str, list[str], list[str]]:
        """Resolve raw & cleaned lyrics from paste, `.txt` upload, or user-edited preview.

        Returns `(combined_raw_text, cleaned_text, lyric_lines, warnings)`.
        """
        opts = options or ProcessingOptions(
            model_name=self.config.default_model,
            device=self.config.default_device,
        )
        warnings: list[str] = []

        file_text = ""
        if lyrics_file is not None and str(lyrics_file).strip():
            file_text = read_lyrics_file(lyrics_file)

        pasted_text = (raw_lyrics or "").strip()
        combined_raw = pasted_text if pasted_text else file_text

        # If the user already reviewed/edited the cleaned preview box, honor their exact edits
        if edited_cleaned_lyrics is not None and edited_cleaned_lyrics.strip():
            # Still run light tag/header cleanup ONLY if the user pasted a raw Suno header directly into the preview box
            if "*เนื้อเพลง" in edited_cleaned_lyrics or "*สไตร์" in edited_cleaned_lyrics:
                parsed = clean_lyrics_detailed(
                    edited_cleaned_lyrics,
                    options=opts.lyrics_clean_options,
                )
                return combined_raw or edited_cleaned_lyrics, parsed.cleaned_text, parsed.lines, warnings

            lines = extract_lyric_lines(edited_cleaned_lyrics)
            cleaned_joined = "\n".join(lines)
            return combined_raw or edited_cleaned_lyrics, cleaned_joined, lines, warnings

        if combined_raw.strip():
            parsed = clean_lyrics_detailed(
                combined_raw,
                options=opts.lyrics_clean_options,
            )
            if parsed.is_empty:
                warnings.append(
                    "ข้อความเนื้อเพลงที่ระบุมีเฉพาะหัวข้อหรือแท็กดนตรี (ไม่มีประโยคร้อง) "
                    "ระบบจึงสลับเป็นโหมดแกะเนื้อเพลงอัตโนมัติ (Auto Transcribe)"
                )
            return combined_raw, parsed.cleaned_text, parsed.lines, warnings

        return "", "", [], warnings

    def run(
        self,
        media_path: Path | str,
        raw_lyrics: Optional[str] = None,
        lyrics_file: Optional[Path | str] = None,
        edited_cleaned_lyrics: Optional[str] = None,
        options: Optional[ProcessingOptions] = None,
        progress_callback: Optional[PipelineProgressCallback] = None,
    ) -> PipelineResult:
        """Execute the full MV subtitle pipeline with guaranteed temp/VRAM cleanup."""
        started_at = time.perf_counter()
        opts = options or ProcessingOptions(
            model_name=self.config.default_model,
            device=self.config.default_device,
        )

        self.config.ensure_directories()
        prune_stale_directories(self.config.output_dir, max_age_sec=self.config.max_export_age_sec)
        prune_stale_directories(
            self.config.app_temp_dir / "runs",
            max_age_sec=self.config.max_export_age_sec,
        )

        _notify(progress_callback, 0.03, "กำลังตรวจสอบไฟล์มีเดียและระบบ FFmpeg...")
        check_ffmpeg_available(
            ffmpeg_bin=self.config.ffmpeg_bin,
            ffprobe_bin=self.config.ffprobe_bin,
        )
        validated_media = validate_media_file(media_path)
        media_info = probe_media(
            media_path=validated_media,
            ffprobe_bin=self.config.ffprobe_bin,
        )
        media_stem = sanitize_media_stem(validated_media)

        _notify(progress_callback, 0.08, "กำลังเตรียมและทำความสะอาดเนื้อเพลง...")
        resolved_raw, resolved_cleaned, lyric_lines, warnings = self.resolve_lyrics_inputs(
            raw_lyrics=raw_lyrics,
            lyrics_file=lyrics_file,
            edited_cleaned_lyrics=edited_cleaned_lyrics,
            options=opts,
        )

        is_lyrics_guided = len(lyric_lines) > 0
        mode = "lyrics_sync" if is_lyrics_guided else "auto_transcribe"
        logger.info(
            "Starting pipeline mode=%s, media=%s (%.2fs), model=%s, preset=%s, demucs=%s",
            mode,
            validated_media.name,
            media_info.duration,
            opts.model_name,
            opts.preset,
            opts.use_vocal_separation,
        )

        temp_mgr = WorkspaceTempManager(
            base_temp_dir=self.config.app_temp_dir,
            cleanup_on_exit=opts.cleanup_temp_files,
        )

        try:
            with temp_mgr as run_dir:
                vocal_separated = False
                if opts.use_vocal_separation:
                    _notify(
                        progress_callback,
                        0.14,
                        "กำลังแปลงไฟล์เสียง 44.1kHz Stereo สำหรับแยกเสียงร้อง...",
                    )
                    demucs_in_wav = extract_wav_for_demucs(
                        media_path=validated_media,
                        output_wav=run_dir / "input_44k_stereo.wav",
                        ffmpeg_bin=self.config.ffmpeg_bin,
                    )

                    _notify(
                        progress_callback,
                        0.24,
                        "กำลังแยกเสียงร้องออกจากดนตรีด้วย Demucs (htdemucs)...",
                    )
                    vocals_wav = separate_vocals_subprocess(
                        input_wav=demucs_in_wav,
                        output_dir=run_dir / "demucs_out",
                        model_name=self.config.demucs_model,
                        requested_device=opts.device,
                        timeout_sec=self.config.demucs_timeout_sec,
                    )
                    vocal_separated = True

                    _notify(
                        progress_callback,
                        0.48,
                        "กำลังแปลงเสียงร้องเป็น 16kHz Mono สำหรับซิงค์เวลา...",
                    )
                    asr_16k_wav = extract_wav_for_asr(
                        audio_path=vocals_wav,
                        output_wav=run_dir / "vocals_16k_mono.wav",
                        ffmpeg_bin=self.config.ffmpeg_bin,
                    )
                else:
                    _notify(
                        progress_callback,
                        0.20,
                        "กำลังแยกเสียง 16kHz Mono ด้วย FFmpeg (ข้ามการแยกเสียงร้อง Demucs)...",
                    )
                    asr_16k_wav = extract_wav_for_asr(
                        audio_path=validated_media,
                        output_wav=run_dir / "mix_16k_mono.wav",
                        ffmpeg_bin=self.config.ffmpeg_bin,
                    )

                def _asr_subprogress(sub_ratio: float) -> None:
                    mapped = 0.52 + (0.30 * max(0.0, min(1.0, sub_ratio)))
                    label = (
                        f"กำลังซิงค์เวลาเนื้อเพลงด้วย {opts.model_name} ({int(sub_ratio * 100)}%)..."
                        if is_lyrics_guided
                        else f"กำลังแกะเนื้อเพลงด้วย {opts.model_name} ({int(sub_ratio * 100)}%)..."
                    )
                    _notify(progress_callback, mapped, label)

                if is_lyrics_guided:
                    _notify(
                        progress_callback,
                        0.52,
                        f"กำลังทำ Forced Alignment ซิงค์เนื้อเพลงด้วยโมเดล {opts.model_name}...",
                    )
                    raw_segments, device_used, compute_used = align_lyrics_with_audio(
                        audio_16k_wav=asr_16k_wav,
                        lyric_lines=lyric_lines,
                        model_name=opts.model_name,
                        language=opts.resolved_language(),
                        requested_device=opts.device,
                        progress_callback=_asr_subprogress,
                    )
                else:
                    _notify(
                        progress_callback,
                        0.52,
                        f"กำลังถอดเสียงเนื้อเพลงอัตโนมัติด้วยโมเดล {opts.model_name}...",
                    )
                    raw_segments, device_used, compute_used = transcribe_audio_auto(
                        audio_16k_wav=asr_16k_wav,
                        model_name=opts.model_name,
                        language=opts.resolved_language(),
                        requested_device=opts.device,
                        progress_callback=_asr_subprogress,
                    )

                _notify(
                    progress_callback,
                    0.85,
                    "กำลังตัดคำภาษาไทย (PyThaiNLP) และจัดรูปแบบซับไตเติลมาตรฐาน MV...",
                )
                cues: list[SubtitleCue] = format_segments_to_mv_cues(
                    segments=raw_segments,
                    options=opts,
                    is_lyrics_guided=is_lyrics_guided,
                    media_duration=media_info.duration,
                )

                if not cues:
                    raise TranscriptionError(
                        user_message_th=(
                            "ไม่พบประโยคเสียงร้องที่สามารถสร้างซับไตเติลได้ "
                            "(ไฟล์อาจเป็นเพลงบรรเลงล้วน หรือเสียงร้องเบามาก แนะนำให้แนบเนื้อเพลงเพื่อบังคับซิงค์)"
                        ),
                        detail="Zero cues remained after formatting and hallucination filtering",
                    )

                cue_warnings = validate_cues(cues, allow_empty=False, strict_indices=True)
                warnings.extend(cue_warnings)

                if opts.device != "cpu" and device_used == "cpu" and is_cuda_available():
                    warnings.append(
                        "ซิงค์ซับสำเร็จด้วยโหมดสำรอง CPU (int8) อัตโนมัติ "
                        "(เนื่องจากสภาพแวดล้อม GPU ขาดไลบรารี CUDA 12 บางตัว)"
                    )

                _notify(
                    progress_callback,
                    0.94,
                    f"กำลังบันทึกไฟล์ {media_stem}.srt และ {media_stem}.vtt...",
                )
                export_run_dir = self.config.output_dir / temp_mgr.run_id
                srt_path, vtt_path, srt_content, vtt_content = export_subtitle_files(
                    cues=cues,
                    output_dir=export_run_dir,
                    media_stem=media_stem,
                )

                elapsed = round(time.perf_counter() - started_at, 2)
                _notify(
                    progress_callback,
                    1.0,
                    f"สร้างซับไตเติลสำเร็จ ({len(cues)} คิว • ใช้เวลา {elapsed:.1f} วินาที)",
                )

                return PipelineResult(
                    mode=mode,
                    media_stem=media_stem,
                    media_duration=media_info.duration,
                    device_used=device_used,
                    compute_type_used=compute_used,
                    model_used=opts.model_name,
                    preset_used=opts.preset,
                    vocal_separated=vocal_separated,
                    raw_lyrics=resolved_raw,
                    cleaned_lyrics=resolved_cleaned,
                    cues=cues,
                    srt_content=srt_content,
                    vtt_content=vtt_content,
                    srt_path=srt_path,
                    vtt_path=vtt_path,
                    warnings=warnings,
                    elapsed_sec=elapsed,
                )
        except SubtitleStudioError:
            raise
        except Exception as exc:
            logger.exception("Unexpected error in SubtitlePipeline")
            raise SubtitleStudioError(
                user_message_th=f"เกิดข้อผิดพลาดที่ไม่คาดคิดระหว่างประมวลผล: {exc}",
                detail=repr(exc),
                stage="pipeline",
            ) from exc
        finally:
            release_gpu_memory()
