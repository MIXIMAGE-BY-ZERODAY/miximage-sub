"""FastAPI REST server & router for Colab GPU Tunnel (`trycloudflare.com`) and Local Accelerator modes.

Provides:
- `create_subtitle_api_router`: Mountable `APIRouter` exposing `/api/health`, `/api/lyrics/clean`,
  `POST /api/jobs`, and `GET /api/jobs/{job_id}` so both local `server.py` and the unified
  MixImage Colab 3D Render + AI Subtitle Server share the exact same endpoints.
- CORS + Chrome Private Network Access (PNA) support so static web deployments
  (e.g. `mixsub.miximage.shop`, Cloudflare Pages, GitHub Pages) can connect seamlessly to both
  remote Colab `https://*.trycloudflare.com` tunnels and local `http://127.0.0.1:8000`.
- Asynchronous single-GPU job queue with real-time Thai progress reporting.
- Static frontend serving when `web/dist` is built locally.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.audio_utils import check_ffmpeg_available, sanitize_media_stem
from src.config import (
    SUPPORTED_MODELS,
    AppConfig,
    SubtitleStudioError,
    detect_compute_backend,
    get_hardware_summary,
)
from src.lyrics_parser import clean_lyrics_detailed
from src.models import LyricsCleanOptions, PipelineResult, ProcessingOptions
from src.pipeline import SubtitlePipeline
from src.transcriber import preload_cuda12_libraries

logger = logging.getLogger(__name__)


class CleanLyricsRequest(BaseModel):
    raw_text: str = ""
    slice_from_lyrics_header: bool = True
    strip_metadata_lines: bool = True
    strip_brackets: bool = True
    strip_parentheses: bool = True
    strip_sustain_marks: bool = True


@dataclass
class JobState:
    """Thread-safe state record for an asynchronous subtitle generation job."""

    job_id: str
    status: str = "queued"  # queued | running | completed | failed
    progress: float = 0.0
    message_th: str = "อยู่ในคิวรอประมวลผล..."
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    error_th: Optional[str] = None
    error_stage: Optional[str] = None
    result_payload: Optional[dict[str, Any]] = None


def _detect_gpu_details(requested_device: str = "auto") -> tuple[Optional[str], Optional[float]]:
    device, _ = detect_compute_backend(requested_device)
    if device != "cuda":
        return None, None
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            name = str(torch.cuda.get_device_name(0))
            vram = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
            return name, vram
    except Exception:
        pass
    return "CUDA GPU", None


def _is_colab_environment() -> bool:
    return bool(
        os.getenv("COLAB_RELEASE_TAG")
        or os.getenv("COLAB_GPU") is not None
        or Path("/content").is_dir()
    )


def _serialize_pipeline_result(res: PipelineResult) -> dict[str, Any]:
    return {
        "mode": res.mode,
        "media_stem": res.media_stem,
        "media_duration": round(res.media_duration, 3),
        "device_used": res.device_used,
        "compute_type_used": res.compute_type_used,
        "model_used": res.model_used,
        "preset_used": res.preset_used,
        "vocal_separated": res.vocal_separated,
        "raw_lyrics": res.raw_lyrics,
        "cleaned_lyrics": res.cleaned_lyrics,
        "cues": [
            {
                "index": c.index,
                "start": round(c.start, 3),
                "end": round(c.end, 3),
                "text": c.text,
            }
            for c in res.cues
        ],
        "srt_content": res.srt_content,
        "vtt_content": res.vtt_content,
        "warnings": res.warnings,
        "elapsed_sec": res.elapsed_sec,
    }


def create_subtitle_api_router(
    config: Optional[AppConfig] = None,
    forced_device: Optional[str] = None,
) -> APIRouter:
    """Create the `/api/*` router for AI Subtitle Sync & Suno Lyrics Cleaning."""
    app_config = config or AppConfig.from_env()
    app_config.ensure_directories()
    default_device = forced_device or app_config.default_device

    pipeline = SubtitlePipeline(config=app_config)
    # Single-worker executor ensures two concurrent requests never collide in 15GB T4/L4 VRAM
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="subtitle_gpu_worker")
    jobs: dict[str, JobState] = {}
    jobs_lock = threading.Lock()

    router = APIRouter()

    def _prune_old_jobs(max_age_sec: int = 7200) -> None:
        now = time.time()
        with jobs_lock:
            expired = [
                jid
                for jid, st in jobs.items()
                if st.status in {"completed", "failed"} and (now - st.updated_at) > max_age_sec
            ]
            for jid in expired:
                jobs.pop(jid, None)

    @router.get("/api/health")
    def get_health() -> dict[str, Any]:
        device, compute_type = detect_compute_backend(default_device)
        gpu_name, vram_gb = _detect_gpu_details(default_device)

        ffmpeg_ok = True
        try:
            check_ffmpeg_available(
                ffmpeg_bin=app_config.ffmpeg_bin,
                ffprobe_bin=app_config.ffprobe_bin,
            )
        except SubtitleStudioError:
            ffmpeg_ok = False

        with jobs_lock:
            active_count = sum(1 for j in jobs.values() if j.status in {"queued", "running"})

        cuda12_libs = preload_cuda12_libraries() if device == "cuda" else []

        return {
            "status": "ok",
            "service": "mv-subtitle-studio",
            "version": "1.3.0",
            "runtime": "colab" if _is_colab_environment() else "local",
            "device": device,
            "compute_type": compute_type,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "cuda12_libs_loaded": cuda12_libs,
            "hardware_summary_th": get_hardware_summary(default_device),
            "ffmpeg_ready": ffmpeg_ok,
            "supported_models": list(SUPPORTED_MODELS),
            "active_jobs": active_count,
        }

    @router.post("/api/lyrics/clean")
    def clean_lyrics_endpoint(req: CleanLyricsRequest) -> dict[str, Any]:
        opts = LyricsCleanOptions(
            slice_from_lyrics_header=req.slice_from_lyrics_header,
            strip_metadata_lines=req.strip_metadata_lines,
            strip_brackets=req.strip_brackets,
            strip_parentheses=req.strip_parentheses,
            strip_sustain_marks=req.strip_sustain_marks,
            collapse_blank_lines=True,
        )
        parsed = clean_lyrics_detailed(req.raw_text, options=opts)
        return {
            "cleaned_text": parsed.cleaned_text,
            "lines": parsed.lines,
            "line_count": len(parsed.lines),
            "detected_title": parsed.detected_title,
            "sliced_header": parsed.sliced_header,
            "removed_tags_count": parsed.removed_tags_count,
            "recommended_mode": "auto_transcribe" if parsed.is_empty else "lyrics_sync",
        }

    @router.post("/api/jobs", status_code=202)
    async def submit_subtitle_job(
        media_file: UploadFile = File(...),
        raw_lyrics: str = Form(""),
        cleaned_lyrics: str = Form(""),
        preset: str = Form("pop_ballad"),
        model_name: str = Form("large-v3-turbo"),
        language: str = Form("th"),
        use_vocal_separation: bool = Form(True),
        breathing_gap_ms: int = Form(75),
        max_chars_per_line: int = Form(0),
        device: str = Form("auto"),
    ) -> dict[str, Any]:
        _prune_old_jobs()

        orig_filename = (media_file.filename or "uploaded_song.mp3").strip()
        orig_ext = Path(orig_filename).suffix.lower() or ".mp3"
        safe_stem = sanitize_media_stem(orig_filename)

        job_id = f"job_{int(time.time())}_{uuid.uuid4().hex[:8]}"
        upload_stage_dir = (app_config.app_temp_dir / "uploads" / job_id).resolve()
        upload_stage_dir.mkdir(parents=True, exist_ok=True)
        staged_media_path = upload_stage_dir / f"{safe_stem}{orig_ext}"

        try:
            with staged_media_path.open("wb") as out_f:
                shutil.copyfileobj(media_file.file, out_f)
        except Exception as exc:
            shutil.rmtree(upload_stage_dir, ignore_errors=True)
            raise HTTPException(
                status_code=400,
                detail=f"ไม่สามารถบันทึกไฟล์มีเดียที่อัปโหลดได้: {exc}",
            ) from exc
        finally:
            await media_file.close()

        if not staged_media_path.exists() or staged_media_path.stat().st_size == 0:
            shutil.rmtree(upload_stage_dir, ignore_errors=True)
            raise HTTPException(
                status_code=400,
                detail="ไฟล์มีเดียที่อัปโหลดว่างเปล่า (0 ไบต์) กรุณาเลือกไฟล์ใหม่",
            )

        effective_device = device if (device and device != "auto") else default_device
        max_chars_override: Optional[int] = (
            int(max_chars_per_line)
            if max_chars_per_line and int(max_chars_per_line) >= 10
            else None
        )

        proc_opts = ProcessingOptions(
            model_name=model_name or app_config.default_model,
            language=language or "th",
            preset=preset or "pop_ballad",
            use_vocal_separation=bool(use_vocal_separation),
            device=effective_device,
            breathing_gap_ms=max(40, min(250, int(breathing_gap_ms))),
            max_chars_per_line=max_chars_override,
            suppress_hallucinations=True,
            cleanup_temp_files=True,
        )

        job_state = JobState(
            job_id=job_id,
            status="queued",
            progress=0.02,
            message_th="รับไฟล์เรียบร้อย กำลังเข้าคิวประมวลผล...",
        )
        with jobs_lock:
            jobs[job_id] = job_state

        def _update_progress(frac: float, msg_th: str) -> None:
            with jobs_lock:
                st = jobs.get(job_id)
                if st is not None:
                    st.status = "running"
                    st.progress = round(max(0.0, min(1.0, float(frac))), 3)
                    st.message_th = msg_th
                    st.updated_at = time.time()

        def _execute_job() -> None:
            try:
                _update_progress(0.04, "เริ่มต้นตรวจสอบไฟล์เสียงและเตรียมโมเดล...")
                result = pipeline.run(
                    media_path=staged_media_path,
                    raw_lyrics=raw_lyrics,
                    edited_cleaned_lyrics=cleaned_lyrics,
                    options=proc_opts,
                    progress_callback=_update_progress,
                )
                payload = _serialize_pipeline_result(result)
                with jobs_lock:
                    st = jobs.get(job_id)
                    if st is not None:
                        st.status = "completed"
                        st.progress = 1.0
                        st.message_th = (
                            f"สร้างซับไตเติลสำเร็จ ({len(result.cues)} คิว • {result.elapsed_sec:.1f} วินาที)"
                        )
                        st.result_payload = payload
                        st.updated_at = time.time()
            except SubtitleStudioError as exc:
                logger.error("Job %s failed [%s]: %s", job_id, exc.stage, exc.detail)
                with jobs_lock:
                    st = jobs.get(job_id)
                    if st is not None:
                        st.status = "failed"
                        st.error_th = exc.user_message_th
                        st.error_stage = exc.stage
                        st.message_th = exc.user_message_th
                        st.updated_at = time.time()
            except Exception as exc:
                logger.exception("Unexpected failure in job %s", job_id)
                err_text = f"เกิดข้อผิดพลาดที่ไม่คาดคิด: {exc}"
                with jobs_lock:
                    st = jobs.get(job_id)
                    if st is not None:
                        st.status = "failed"
                        st.error_th = err_text
                        st.error_stage = "unexpected"
                        st.message_th = err_text
                        st.updated_at = time.time()
            finally:
                shutil.rmtree(upload_stage_dir, ignore_errors=True)

        executor.submit(_execute_job)
        return {
            "job_id": job_id,
            "status": "queued",
            "message_th": job_state.message_th,
        }

    @router.get("/api/jobs/{job_id}")
    def get_job_status(job_id: str) -> dict[str, Any]:
        with jobs_lock:
            st = jobs.get(job_id)
            if st is None:
                raise HTTPException(
                    status_code=404,
                    detail="ไม่พบรหัสงานนี้ (เซิร์ฟเวอร์ Colab อาจถูกรีสตาร์ทแล้ว กรุณากดเริ่มประมวลผลใหม่)",
                )
            return {
                "job_id": st.job_id,
                "status": st.status,
                "progress": st.progress,
                "message_th": st.message_th,
                "error_th": st.error_th,
                "error_stage": st.error_stage,
                "result": st.result_payload,
            }

    return router


def create_api_app(
    config: Optional[AppConfig] = None,
    forced_device: Optional[str] = None,
    project_root: Optional[Path] = None,
) -> FastAPI:
    """Create the FastAPI application used on Local PC and standalone Colab workers."""
    app_config = config or AppConfig.from_env()
    app_config.ensure_directories()
    root_dir = (project_root or Path(__file__).resolve().parent.parent).resolve()

    app = FastAPI(
        title="MixImage Studio — VDO & AI Subtitle API",
        version="1.2.0",
        description="Remote Colab GPU & Local FastAPI Worker for MixImage VDO & AI Subtitle Studio",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Content-Disposition"],
    )

    @app.middleware("http")
    async def add_private_network_access_headers(request: Request, call_next: Any) -> Response:
        """Allow HTTPS public domains (e.g. mixsub.miximage.shop) to call local 127.0.0.1 in Chrome."""
        if request.method == "OPTIONS" and request.headers.get(
            "Access-Control-Request-Private-Network"
        ):
            response = Response(status_code=204)
            response.headers["Access-Control-Allow-Origin"] = "*"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
            response.headers["Access-Control-Allow-Headers"] = "*"
            response.headers["Access-Control-Allow-Private-Network"] = "true"
            return response

        response = await call_next(request)
        response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    app.include_router(
        create_subtitle_api_router(config=app_config, forced_device=forced_device)
    )

    def _serve_unified_notebook(download_name: str) -> Response:
        candidates = [
            root_dir / "web" / "colab" / "MixImage_Studio_Colab_GPU.ipynb",
            root_dir / "web" / "public" / "MixImage_Studio_Colab_GPU.ipynb",
            root_dir / "colab_gpu_worker.ipynb",
            root_dir / "colab_launcher.ipynb",
        ]
        for nb_path in candidates:
            if nb_path.is_file():
                return FileResponse(
                    path=str(nb_path),
                    media_type="application/x-ipynb+json",
                    filename=download_name,
                )
        return JSONResponse(
            status_code=404,
            content={"detail": "ไม่พบไฟล์ Colab Notebook บนเซิร์ฟเวอร์"},
        )

    @app.get("/MixImage_Studio_Colab_GPU.ipynb")
    def download_unified_colab_notebook() -> Response:
        return _serve_unified_notebook("MixImage_Studio_Colab_GPU.ipynb")

    @app.get("/colab_gpu_worker.ipynb")
    def download_colab_worker_notebook() -> Response:
        return _serve_unified_notebook("MixImage_Studio_Colab_GPU.ipynb")

    # Mount compiled static React Web Studio if present
    web_dist = root_dir / "web" / "dist"
    if (web_dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(web_dist), html=True), name="web_studio")

    return app
