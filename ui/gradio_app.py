"""Complete Gradio Web UI for Thai MV & Song Subtitle Studio."""

from __future__ import annotations

import logging
import time
import uuid
from pathlib import Path
from typing import Any, Optional

import gradio as gr
import pandas as pd

from src.config import (
    SUPPORTED_MODELS,
    AppConfig,
    SubtitleFormatError,
    SubtitleStudioError,
    get_hardware_summary,
)
from src.lyrics_parser import clean_lyrics_detailed, read_lyrics_file
from src.models import PRESET_SPECS, LyricsCleanOptions, ProcessingOptions, SubtitleCue
from src.pipeline import SubtitlePipeline
from src.subtitle_io import export_subtitle_files, normalize_and_reindex_cues

logger = logging.getLogger(__name__)

EXAMPLE_SUNO_SHEET = """*ชื่อเพลง : คืนที่ดาวไม่หลับ (Sleepless Starlight)
*สไตร์ : Thai Pop Ballad, Acoustic Guitar, Emotional Vocal, Slow 74 BPM
*เนกทีป : EDM, Heavy Metal, Screaming, Autotune
*เนื้อเพลง :

[Intro]
(กีตาร์โปร่งบรรเลงเบาๆ 4 ห้อง)

[Verse 1]
มองดูดาวบนฟ้า~~~ ในคืนที่เงียบเหงา (ร้องนุ่มลึก)
ลมหนาวพัดมาเบา~เบา ใจยังคิดถึงเธอ

[Pre-Chorus]
(เสียงประสานแผ่วเบา)
ต่อให้เวลาจะผ่านไปนานแค่ไหน~

[Chorus]
ยังรักเธอเหมือนเดิม~~~ ไม่เคยเปลี่ยนไป (ขึ้นเสียงสูง มีพลัง)
Still loving you tonight~ under the starlight [Strings swell]

[Guitar Solo]
(โซโล่กีตาร์ไฟฟ้า 8 ห้อง)

[Outro]
หลับตาลงนะคนดี~~~ (กระซิบเบาๆ)
[Fade out]
[End]
"""

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Sarabun:wght@400;500;600;700&display=swap');

.gradio-container {
    font-family: 'Sarabun', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    max-width: 1440px !important;
}
.studio-header {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 55%, #4c1d95 100%);
    color: #ffffff !important;
    padding: 20px 26px;
    border-radius: 14px;
    margin-bottom: 12px;
    box-shadow: 0 6px 20px rgba(30, 27, 75, 0.18);
}
.studio-header h1, .studio-header p {
    color: #ffffff !important;
    margin: 0 !important;
}
.studio-header p {
    opacity: 0.92;
    margin-top: 6px !important;
    font-size: 0.98rem;
}
"""

PRESET_CHOICES: list[tuple[str, str]] = [
    (PRESET_SPECS["pop_ballad"].label_th, "pop_ballad"),
    (PRESET_SPECS["rap_fast"].label_th, "rap_fast"),
]

LANGUAGE_CHOICES: list[tuple[str, str]] = [
    ("ไทย / ไทยปนอังกฤษ (แนะนำสำหรับเพลงไทย & T-Pop)", "th"),
    ("ตรวจจับอัตโนมัติ / สองภาษา (Auto Detect)", "auto"),
    ("อังกฤษล้วน (English)", "en"),
]

MODEL_CHOICES: list[tuple[str, str]] = [
    ("large-v3-turbo (แนะนำ — เร็วและแม่นยำสูงบน Colab T4)", "large-v3-turbo"),
    ("large-v3 (ละเอียดสูงสุด — ใช้เวลาและ VRAM มากขึ้น)", "large-v3"),
    ("medium (สมดุลขนาดกลาง)", "medium"),
    ("small (น้ำหนักเบา — เหมาะสำหรับทดสอบบน CPU)", "small"),
]

TABLE_HEADERS: list[str] = [
    "ลำดับ (#)",
    "เวลาเริ่ม (วินาที)",
    "เวลาจบ (วินาที)",
    "ข้อความซับไตเติล",
]


def _extract_file_path(file_obj: Any) -> Optional[str]:
    """Normalize a Gradio File component value across Gradio v4 and v5."""
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, Path)):
        text = str(file_obj).strip()
        return text or None
    if isinstance(file_obj, dict):
        path_val = file_obj.get("path") or file_obj.get("name")
        return str(path_val).strip() if path_val else None
    name_attr = getattr(file_obj, "name", None)
    return str(name_attr).strip() if name_attr else None


def _coerce_table_rows(table_data: Any) -> list[list[Any]]:
    """Convert Gradio Dataframe payload (list, DataFrame, or dict) into plain rows."""
    if table_data is None:
        return []
    if isinstance(table_data, pd.DataFrame):
        return table_data.values.tolist()
    if isinstance(table_data, dict) and "data" in table_data:
        return list(table_data["data"] or [])
    if isinstance(table_data, list):
        return table_data
    return []


def _build_mode_badge_md(
    cleaned_text: str,
    detected_title: Optional[str] = None,
    sliced_header: bool = False,
    removed_tags: int = 0,
) -> str:
    lines = [ln.strip() for ln in (cleaned_text or "").splitlines() if ln.strip()]
    if lines:
        extras: list[str] = [f"**{len(lines)} บรรทัดร้อง**"]
        if detected_title:
            extras.append(f"ชื่อเพลงที่ตรวจพบ: *{detected_title}*")
        if sliced_header:
            extras.append("ตัดส่วนหัว Suno อัตโนมัติแล้ว")
        if removed_tags > 0:
            extras.append(f"ลบแท็ก `[]` / `()` ไป {removed_tags} จุด")
        meta_str = " • ".join(extras)
        return (
            f"🎯 **โหมดที่จะทำงาน: ซิงค์เวลาตามเนื้อเพลง (Lyrics-Guided Forced Alignment)** — "
            f"สะกดตรงต้นฉบับ 100% ({meta_str})"
        )
    return (
        "🎙️ **โหมดที่จะทำงาน: แกะเนื้อเพลงอัตโนมัติ (Auto Transcribe Mode)** — "
        "ยังไม่ได้ใส่เนื้อเพลง ระบบจะแยกเสียงร้องด้วย Demucs และถอดเนื้อร้องให้อัตโนมัติ"
    )


def handle_lyrics_file_upload(lyrics_file_obj: Any) -> tuple[str, str, str]:
    """Load an uploaded `.txt` lyrics file, populate raw box, and run live cleaner."""
    file_path = _extract_file_path(lyrics_file_obj)
    if not file_path:
        return gr.update(), gr.update(), gr.update()

    try:
        raw_text = read_lyrics_file(file_path)
        parsed = clean_lyrics_detailed(raw_text)
        badge = _build_mode_badge_md(
            cleaned_text=parsed.cleaned_text,
            detected_title=parsed.detected_title,
            sliced_header=parsed.sliced_header,
            removed_tags=parsed.removed_tags_count,
        )
        return raw_text, parsed.cleaned_text, badge
    except SubtitleStudioError as exc:
        gr.Warning(exc.user_message_th)
        return "", "", f"⚠️ **ข้อผิดพลาดไฟล์เนื้อเพลง:** {exc.user_message_th}"


def handle_clean_lyrics(
    raw_text: str,
    slice_header: bool,
    strip_brackets: bool,
    strip_parens: bool,
    strip_sustain: bool,
) -> tuple[str, str]:
    """Clean raw lyrics / Suno sheet according to active cleaning toggles."""
    opts = LyricsCleanOptions(
        slice_from_lyrics_header=bool(slice_header),
        strip_metadata_lines=bool(slice_header),
        strip_brackets=bool(strip_brackets),
        strip_parentheses=bool(strip_parens),
        strip_sustain_marks=bool(strip_sustain),
        collapse_blank_lines=True,
    )
    parsed = clean_lyrics_detailed(raw_text or "", options=opts)
    badge = _build_mode_badge_md(
        cleaned_text=parsed.cleaned_text,
        detected_title=parsed.detected_title,
        sliced_header=parsed.sliced_header,
        removed_tags=parsed.removed_tags_count,
    )
    return parsed.cleaned_text, badge


def handle_edited_preview_change(edited_cleaned_text: str) -> str:
    """Update sync mode indicator when user edits the cleaned lyrics preview directly."""
    return _build_mode_badge_md(cleaned_text=edited_cleaned_text or "")


def create_gradio_app(
    config: Optional[AppConfig] = None,
    forced_device: Optional[str] = None,
) -> gr.Blocks:
    """Construct the complete Gradio Blocks application."""
    app_config = config or AppConfig.from_env()
    effective_default_device = forced_device or app_config.default_device
    pipeline = SubtitlePipeline(config=app_config)
    hw_summary = get_hardware_summary(effective_default_device)

    default_model = (
        app_config.default_model
        if app_config.default_model in SUPPORTED_MODELS
        else "large-v3-turbo"
    )

    def run_subtitle_generation(
        media_file_obj: Any,
        lyrics_file_obj: Any,
        raw_lyrics_text: str,
        cleaned_lyrics_text: str,
        preset_key: str,
        model_name: str,
        language_code: str,
        use_demucs: bool,
        breathing_gap_ms: int,
        custom_max_chars: int,
        slice_header: bool,
        strip_brackets: bool,
        strip_parens: bool,
        strip_sustain: bool,
        progress: gr.Progress = gr.Progress(track_tqdm=False),
    ) -> tuple[str, list[list[Any]], str, str, Optional[str], Optional[str], str, str]:
        media_path = _extract_file_path(media_file_obj)
        lyrics_path = _extract_file_path(lyrics_file_obj)

        if not media_path:
            msg = "❌ **กรุณาอัปโหลดไฟล์เพลงหรือวิดีโอ MV ก่อนกดสร้างซับไตเติล**"
            gr.Warning("กรุณาอัปโหลดไฟล์เพลงหรือวิดีโอ MV ก่อนเริ่มประมวลผล")
            return msg, [], "", "", None, None, "subtitle_output", ""

        clean_opts = LyricsCleanOptions(
            slice_from_lyrics_header=bool(slice_header),
            strip_metadata_lines=bool(slice_header),
            strip_brackets=bool(strip_brackets),
            strip_parentheses=bool(strip_parens),
            strip_sustain_marks=bool(strip_sustain),
            collapse_blank_lines=True,
        )

        max_chars_override: Optional[int] = (
            int(custom_max_chars) if custom_max_chars and int(custom_max_chars) > 0 else None
        )

        proc_opts = ProcessingOptions(
            model_name=model_name or default_model,
            language=language_code or "th",
            preset=preset_key or "pop_ballad",
            use_vocal_separation=bool(use_demucs),
            device=effective_default_device,
            breathing_gap_ms=int(breathing_gap_ms),
            max_chars_per_line=max_chars_override,
            suppress_hallucinations=True,
            cleanup_temp_files=True,
            lyrics_clean_options=clean_opts,
        )

        def _ui_progress(frac: float, desc_th: str) -> None:
            progress(frac, desc=desc_th)

        try:
            result = pipeline.run(
                media_path=media_path,
                raw_lyrics=raw_lyrics_text,
                lyrics_file=lyrics_path,
                edited_cleaned_lyrics=cleaned_lyrics_text,
                options=proc_opts,
                progress_callback=_ui_progress,
            )
        except SubtitleStudioError as exc:
            logger.error("Pipeline error [%s]: %s", exc.stage, exc.detail)
            gr.Warning(exc.user_message_th)
            err_md = (
                f"### ❌ ไม่สามารถสร้างซับไตเติลได้\n"
                f"- **สาเหตุ:** {exc.user_message_th}\n"
                f"- **ขั้นตอนที่เกิดปัญหา:** `{exc.stage}`"
            )
            return err_md, [], "", "", None, None, "subtitle_output", ""

        mode_th = (
            "🎯 ซิงค์ตามเนื้อเพลง (Lyrics-Guided Forced Alignment)"
            if result.mode == "lyrics_sync"
            else "🎙️ แกะเนื้อเพลงอัตโนมัติ (Auto Transcribe)"
        )
        demucs_th = "แยกเสียงร้อง Demucs (htdemucs)" if result.vocal_separated else "ไม่แยกเสียงร้อง (Direct Mix)"
        preset_th = PRESET_SPECS.get(result.preset_used, PRESET_SPECS["pop_ballad"]).label_th

        summary_lines = [
            f"### ✅ สร้างซับไตเติลสำเร็จ — `{result.media_stem}`",
            f"- **โหมดการทำงาน:** {mode_th}",
            f"- **จำนวนซับไตเติล:** **{len(result.cues)} คิว** • ความยาวเพลง `{result.media_duration:.1f}` วินาที • ใช้เวลาประมวลผล `{result.elapsed_sec:.1f}` วินาที",
            f"- **ตั้งค่าที่ใช้:** `{result.model_used}` (`{result.device_used}` / `{result.compute_type_used}`) • {demucs_th}",
            f"- **รูปแบบ MV:** {preset_th}",
        ]
        if result.warnings:
            warn_bullets = "\n".join(f"  - ⚠️ {w}" for w in result.warnings)
            summary_lines.append(f"- **คำแนะนำเพิ่มเติม:**\n{warn_bullets}")

        table_rows = [cue.to_table_row() for cue in result.cues]
        return (
            "\n".join(summary_lines),
            table_rows,
            result.srt_content,
            result.vtt_content,
            str(result.srt_path),
            str(result.vtt_path),
            result.media_stem,
            result.cleaned_lyrics or cleaned_lyrics_text,
        )

    def apply_table_edits(
        table_data: Any,
        current_media_stem: str,
    ) -> tuple[str, list[list[Any]], str, str, Optional[str], Optional[str]]:
        """Validate user edits from the interactive Dataframe and re-export SRT/VTT files."""
        rows = _coerce_table_rows(table_data)
        if not rows:
            msg = "⚠️ **ไม่มีข้อมูลในตารางซับไตเติลให้บันทึก กรุณาสร้างซับไตเติลก่อน**"
            gr.Warning("ยังไม่มีรายการซับไตเติลในตาราง")
            return msg, [], "", "", None, None

        parsed_cues: list[SubtitleCue] = []
        for row_num, row in enumerate(rows, start=1):
            if not row or len(row) < 4:
                continue
            raw_start, raw_end, raw_text = row[1], row[2], row[3]
            text_str = "" if raw_text is None else str(raw_text).strip()
            if not text_str and (raw_start is None or str(raw_start).strip() == ""):
                continue

            try:
                start_val = float(raw_start)
                end_val = float(raw_end)
            except (TypeError, ValueError):
                err_msg = f"แถวที่ {row_num}: เวลาเริ่มและเวลาจบต้องเป็นตัวเลขวินาที (เช่น 12.450)"
                gr.Warning(err_msg)
                return f"### ❌ ข้อมูลเวลาไม่ถูกต้อง\n- {err_msg}", rows, gr.update(), gr.update(), gr.update(), gr.update()

            parsed_cues.append(
                SubtitleCue(
                    index=len(parsed_cues) + 1,
                    start=start_val,
                    end=end_val,
                    text=text_str,
                )
            )

        try:
            normalized = normalize_and_reindex_cues(parsed_cues)
            edit_dir = (
                app_config.output_dir
                / f"edit_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            )
            stem = (current_media_stem or "subtitle_output").strip() or "subtitle_output"
            srt_path, vtt_path, srt_text, vtt_text = export_subtitle_files(
                cues=normalized,
                output_dir=edit_dir,
                media_stem=stem,
            )
        except SubtitleFormatError as exc:
            gr.Warning(exc.user_message_th)
            err_md = (
                f"### ❌ บันทึกการแก้ไขไม่สำเร็จ\n"
                f"- **สาเหตุ:** {exc.user_message_th}\n"
                f"- กรุณาปรับเวลาไม่ให้ซ้อนทับกัน และให้เวลาจบมากกว่าเวลาเริ่ม"
            )
            return err_md, rows, gr.update(), gr.update(), gr.update(), gr.update()

        updated_rows = [c.to_table_row() for c in normalized]
        ok_md = (
            f"### 💾 อัปเดตไฟล์ซับไตเติลจากตารางเรียบร้อยแล้ว — `{stem}`\n"
            f"- ตรวจสอบความถูกต้องผ่านแล้ว จำนวน **{len(normalized)} คิว** พร้อมดาวน์โหลดทั้ง `.SRT` และ `.VTT`"
        )
        return ok_md, updated_rows, srt_text, vtt_text, str(srt_path), str(vtt_path)

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="violet",
        neutral_hue="slate",
    )

    with gr.Blocks(
        title="Thai MV & Song Subtitle Studio (.SRT / .VTT)",
        theme=theme,
        css=CUSTOM_CSS,
    ) as demo:
        media_stem_state = gr.State(value="subtitle_output")

        gr.HTML(
            f"""
            <div class="studio-header">
                <h1>🎵 Thai MV &amp; Song Subtitle Studio</h1>
                <p>สตูดิโอสร้างซับไตเติลเพลงและ MV ภาษาไทย / ไทย-อังกฤษ ระดับออกอากาศ (.SRT &amp; .VTT) • รองรับ Suno Prompt Sheet &amp; Demucs Vocal Isolation</p>
                <p style="margin-top:8px !important; font-size:0.88rem; opacity:0.85;">{hw_summary}</p>
            </div>
            """
        )

        with gr.Row():
            # ==================== LEFT COLUMN: INPUTS & SETTINGS ====================
            with gr.Column(scale=5):
                gr.Markdown("### 1️⃣ อัปโหลดไฟล์เพลงหรือวิดีโอ MV")
                media_input = gr.File(
                    label="ไฟล์เสียงหรือวิดีโอ (.mp3, .wav, .flac, .m4a, .mp4, .mov, .mkv, .webm)",
                    file_count="single",
                    type="filepath",
                )

                gr.Markdown(
                    "### 2️⃣ เนื้อเพลง / Suno Prompt Sheet *(ไม่บังคับ)*\n"
                    "หากใส่เนื้อเพลง ระบบจะตัดหัวข้อ `*ชื่อเพลง`, `*สไตร์`, `*เนกทีป`, `*เนื้อเพลง`, `[...]`, `(...)`, `~` "
                    "และล็อกเวลาตามคำร้องจริง 100% (หากเว้นว่าง ระบบจะแกะเนื้อร้องอัตโนมัติ)"
                )

                with gr.Row():
                    lyrics_file_input = gr.File(
                        label="อัปโหลดไฟล์เนื้อเพลง (.txt)",
                        file_types=[".txt"],
                        file_count="single",
                        type="filepath",
                        scale=3,
                    )
                    with gr.Column(scale=2):
                        load_sample_btn = gr.Button("📋 โหลดตัวอย่างใบงาน Suno", size="sm")
                        clear_lyrics_btn = gr.Button("🗑️ ล้างเนื้อเพลงทั้งหมด", size="sm")

                raw_lyrics_box = gr.Textbox(
                    label="วางเนื้อเพลงต้นฉบับ หรือใบงาน Suno เต็มรูปแบบ",
                    placeholder=(
                        "*ชื่อเพลง : คืนที่ดาวไม่หลับ\n"
                        "*สไตร์ : Thai Pop Ballad, Acoustic\n"
                        "*เนกทีป : EDM, Rap\n"
                        "*เนื้อเพลง :\n"
                        "[Verse 1]\n"
                        "มองดูดาวบนฟ้า~~~ ในคืนที่เงียบเหงา (ร้องเบาๆ)"
                    ),
                    lines=7,
                )

                with gr.Accordion("ตัวเลือกการทำความสะอาดเนื้อเพลง (Lyrics Cleaner Options)", open=False):
                    with gr.Row():
                        opt_slice_header = gr.Checkbox(
                            value=True,
                            label="ตัดหัวกระดาษ Suno (*ชื่อเพลง, *สไตร์, *เนกทีป, *เนื้อเพลง)",
                        )
                        opt_strip_brackets = gr.Checkbox(
                            value=True,
                            label="ลบแท็กโครงสร้างเพลง [...] เช่น [Verse], [Chorus]",
                        )
                    with gr.Row():
                        opt_strip_parens = gr.Checkbox(
                            value=True,
                            label="ลบคำกำกับเสียงร้องในวงเล็บ (...) ทั้งหมด",
                        )
                        opt_strip_sustain = gr.Checkbox(
                            value=True,
                            label="ลบเครื่องหมายลากเสียง ~ และสัญลักษณ์ตัวโน้ต",
                        )

                clean_btn = gr.Button("🧹 ทำความสะอาดเนื้อเพลงและอัปเดตตัวอย่าง", variant="secondary")

                mode_badge_md = gr.Markdown(_build_mode_badge_md(""))

                cleaned_lyrics_box = gr.Textbox(
                    label="ตัวอย่างเนื้อเพลงที่ทำความสะอาดแล้ว (ตรวจสอบและแก้ไขคำผิดได้ก่อนเริ่มซิงค์เวลา)",
                    placeholder="เนื้อเพลงที่ตัดหัวข้อและเครื่องหมายออกแล้วจะแสดงที่นี่ (สามารถพิมพ์แก้ไขได้โดยตรง)...",
                    lines=7,
                    interactive=True,
                )

                gr.Markdown("### 3️⃣ ตั้งค่าโมเดลและมาตรฐานซับไตเติล MV")
                preset_dropdown = gr.Dropdown(
                    choices=PRESET_CHOICES,
                    value="pop_ballad",
                    label="มาตรฐานการจัดบรรทัดซับไตเติล MV (Subtitle Preset)",
                )

                with gr.Row():
                    model_dropdown = gr.Dropdown(
                        choices=MODEL_CHOICES,
                        value=default_model,
                        label="โมเดล AI (Faster-Whisper + Stable-TS)",
                    )
                    language_dropdown = gr.Dropdown(
                        choices=LANGUAGE_CHOICES,
                        value="th",
                        label="ภาษาของเพลง",
                    )

                demucs_checkbox = gr.Checkbox(
                    value=True,
                    label="แยกเสียงร้องออกจากดนตรีด้วย Demucs (htdemucs --two-stems=vocals) • แนะนำอย่างยิ่งสำหรับเพลงที่มีดนตรี",
                )

                with gr.Accordion("ตั้งค่าจังหวะเวลาขั้นสูง (Advanced Timing & Wrapping)", open=False):
                    breathing_gap_slider = gr.Slider(
                        minimum=50,
                        maximum=150,
                        value=75,
                        step=5,
                        label="ระยะเว้นหายใจระหว่างคิวซับไตเติล (Breathing Gap: มิลลิวินาที • มาตรฐาน MV 50–100ms)",
                    )
                    custom_max_chars_number = gr.Number(
                        value=0,
                        minimum=0,
                        maximum=80,
                        precision=0,
                        label="กำหนดจำนวนตัวอักษรสูงสุดต่อบรรทัดเอง (ใส่ 0 เพื่อใช้ค่ามาตรฐานตาม Preset)",
                    )

                generate_btn = gr.Button(
                    "🚀 เริ่มสร้างซับไตเติล (.SRT & .VTT)",
                    variant="primary",
                    size="lg",
                )

            # ==================== RIGHT COLUMN: REVIEW, EDITOR & EXPORT ====================
            with gr.Column(scale=6):
                status_md = gr.Markdown(
                    "### 📋 สถานะการประมวลผล\n"
                    "อัปโหลดไฟล์เพลงหรือวิดีโอทางด้านซ้าย (พร้อมวางเนื้อเพลงถ้ามี) แล้วกดปุ่ม **เริ่มสร้างซับไตเติล**"
                )

                gr.Markdown(
                    "### ✏️ ตารางตรวจสอบและแก้ไขซับไตเติล (Interactive Cue Editor)\n"
                    "คลิกแก้ไขเวลาเริ่ม/จบ หรือข้อความในตารางได้โดยตรง แล้วกดปุ่ม **อัปเดตไฟล์ .SRT / .VTT จากตาราง**"
                )
                cue_table = gr.Dataframe(
                    headers=TABLE_HEADERS,
                    datatype=["number", "number", "number", "str"],
                    col_count=(4, "fixed"),
                    type="array",
                    interactive=True,
                    wrap=True,
                    line_breaks=True,
                    max_height=420,
                    label="รายการคิวซับไตเติล",
                )

                apply_edits_btn = gr.Button(
                    "💾 อัปเดตไฟล์ .SRT / .VTT จากตารางที่แก้ไข",
                    variant="secondary",
                )

                gr.Markdown("### 📥 ดาวน์โหลดไฟล์ซับไตเติล (ชื่อไฟล์ตรงกับไฟล์มีเดียต้นฉบับ)")
                with gr.Row():
                    srt_download = gr.File(label="ดาวน์โหลดไฟล์ .SRT", interactive=False)
                    vtt_download = gr.File(label="ดาวน์โหลดไฟล์ .VTT", interactive=False)

                with gr.Tabs():
                    with gr.TabItem("📄 ตัวอย่างโค้ด .SRT"):
                        srt_preview_box = gr.Textbox(
                            label="เนื้อหาไฟล์ SubRip (.SRT) — UTF-8",
                            lines=12,
                            interactive=False,
                            show_copy_button=True,
                        )
                    with gr.TabItem("🌐 ตัวอย่างโค้ด .VTT"):
                        vtt_preview_box = gr.Textbox(
                            label="เนื้อหาไฟล์ WebVTT (.VTT) — UTF-8",
                            lines=12,
                            interactive=False,
                            show_copy_button=True,
                        )

        # ==================== UI EVENT WIRING ====================
        clean_inputs = [
            raw_lyrics_box,
            opt_slice_header,
            opt_strip_brackets,
            opt_strip_parens,
            opt_strip_sustain,
        ]

        lyrics_file_input.change(
            fn=handle_lyrics_file_upload,
            inputs=[lyrics_file_input],
            outputs=[raw_lyrics_box, cleaned_lyrics_box, mode_badge_md],
        )

        raw_lyrics_box.change(
            fn=handle_clean_lyrics,
            inputs=clean_inputs,
            outputs=[cleaned_lyrics_box, mode_badge_md],
        )

        for toggle_comp in (
            opt_slice_header,
            opt_strip_brackets,
            opt_strip_parens,
            opt_strip_sustain,
        ):
            toggle_comp.change(
                fn=handle_clean_lyrics,
                inputs=clean_inputs,
                outputs=[cleaned_lyrics_box, mode_badge_md],
            )

        clean_btn.click(
            fn=handle_clean_lyrics,
            inputs=clean_inputs,
            outputs=[cleaned_lyrics_box, mode_badge_md],
        )

        cleaned_lyrics_box.input(
            fn=handle_edited_preview_change,
            inputs=[cleaned_lyrics_box],
            outputs=[mode_badge_md],
        )

        def _load_sample_sheet() -> tuple[str, str, str]:
            cleaned, badge = handle_clean_lyrics(
                EXAMPLE_SUNO_SHEET,
                True,
                True,
                True,
                True,
            )
            return EXAMPLE_SUNO_SHEET, cleaned, badge

        def _clear_all_lyrics() -> tuple[None, str, str, str]:
            return None, "", "", _build_mode_badge_md("")

        load_sample_btn.click(
            fn=_load_sample_sheet,
            inputs=[],
            outputs=[raw_lyrics_box, cleaned_lyrics_box, mode_badge_md],
        )

        clear_lyrics_btn.click(
            fn=_clear_all_lyrics,
            inputs=[],
            outputs=[lyrics_file_input, raw_lyrics_box, cleaned_lyrics_box, mode_badge_md],
        )

        generate_btn.click(
            fn=run_subtitle_generation,
            inputs=[
                media_input,
                lyrics_file_input,
                raw_lyrics_box,
                cleaned_lyrics_box,
                preset_dropdown,
                model_dropdown,
                language_dropdown,
                demucs_checkbox,
                breathing_gap_slider,
                custom_max_chars_number,
                opt_slice_header,
                opt_strip_brackets,
                opt_strip_parens,
                opt_strip_sustain,
            ],
            outputs=[
                status_md,
                cue_table,
                srt_preview_box,
                vtt_preview_box,
                srt_download,
                vtt_download,
                media_stem_state,
                cleaned_lyrics_box,
            ],
        )

        apply_edits_btn.click(
            fn=apply_table_edits,
            inputs=[cue_table, media_stem_state],
            outputs=[
                status_md,
                cue_table,
                srt_preview_box,
                vtt_preview_box,
                srt_download,
                vtt_download,
            ],
        )

    return demo
