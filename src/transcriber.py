"""ASR transcription and lyrics-guided forced alignment powered by Faster-Whisper + Stable-TS."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import site
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from src.config import (
    SUPPORTED_MODELS,
    TranscriptionError,
    detect_compute_backend,
    release_gpu_memory,
)
from src.lyrics_parser import detect_dominant_language
from src.models import RawSegment, WordTiming

logger = logging.getLogger(__name__)

# Ensure PyTorch 2.6+ compatibility if any sub-library invokes torch.load
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

# Fallback Hugging Face CTranslate2 repo if an older faster-whisper lacks the built-in alias
_TURBO_FALLBACK_REPO = "deepdml/faster-whisper-large-v3-turbo-ct2"

# Keep preloaded CUDA 12 CDLL handles alive for the lifetime of the worker process
_PRELOADED_CUDA_DLLS: dict[str, ctypes.CDLL] = {}
_LDCONFIG_REGISTERED: bool = False

_CUDA12_PRIORITY_SONAMES: tuple[str, ...] = (
    "libcudart.so.12",
    "libnvrtc.so.12",
    "libcublasLt.so.12",
    "libcublas.so.12",
    "libcudnn.so.9",
    "libcudnn_graph.so.9",
    "libcudnn_ops.so.9",
    "libcudnn_heuristic.so.9",
    "libcudnn_cnn.so.9",
    "libcudnn_adv.so.9",
    "libcudnn_engines_precompiled.so.9",
    "libcudnn_engines_runtime_compiled.so.9",
)

_RECOVERABLE_CUDA_ERROR_TOKENS: tuple[str, ...] = (
    "libcublas",
    "libcudnn",
    "libcudart",
    "libnvrtc",
    "cannot be loaded",
    "is not found",
    "not found or cannot",
    "cuda error",
    "cuda failed",
    "cuda driver",
    "cublas",
    "cudnn",
    "out of memory",
    "no kernel image",
)

ProgressFn = Callable[[float], None]


def is_recoverable_cuda_error(exc: BaseException) -> bool:
    """Return True if an exception indicates a missing CUDA 12 library, OOM, or CUDA runtime fault."""
    parts = [str(exc)]
    detail = getattr(exc, "detail", None)
    if detail:
        parts.append(str(detail))
    if exc.__cause__ is not None:
        parts.append(str(exc.__cause__))
    combined = " | ".join(parts).lower()
    return any(tok in combined for tok in _RECOVERABLE_CUDA_ERROR_TOKENS)


def discover_nvidia_cu12_lib_dirs() -> list[Path]:
    """Locate NVIDIA CUDA 12 / cuDNN 9 shared-library directories on Linux (e.g. Google Colab)."""
    if not sys.platform.startswith("linux"):
        return []

    found: list[Path] = []
    seen: set[str] = set()

    def _add_dir(cand: Path) -> None:
        try:
            resolved = cand.resolve()
        except OSError:
            return
        key = str(resolved)
        if key not in seen and resolved.is_dir():
            seen.add(key)
            found.append(resolved)

    # 1. Inspect installed `nvidia.*` Python wheel namespaces (`nvidia-cublas-cu12`, `nvidia-cudnn-cu12`)
    for pkg_name in ("nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.nvrtc"):
        try:
            spec = importlib.util.find_spec(pkg_name)
            if spec and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    _add_dir(Path(loc) / "lib")
        except Exception:
            continue

    # 2. Scan site-packages / dist-packages `nvidia/*/lib`
    site_roots: list[str] = []
    try:
        site_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if isinstance(user_site, str):
            site_roots.append(user_site)
    except Exception:
        pass
    site_roots.extend(p for p in sys.path if p)

    for root_str in site_roots:
        nv_root = Path(root_str) / "nvidia"
        if nv_root.is_dir():
            for child_lib in sorted(nv_root.glob("*/lib")):
                _add_dir(child_lib)

    # 3. Check standard system CUDA 12 paths on Colab / Ubuntu
    for sys_glob in ("/usr/local/cuda-12*/targets/x86_64-linux/lib", "/usr/local/cuda-12*/lib64"):
        for matched in sorted(Path("/").glob(sys_glob.lstrip("/"))):
            _add_dir(matched)
    for sys_fixed in ("/usr/local/cuda/lib64", "/usr/lib/x86_64-linux-gnu"):
        _add_dir(Path(sys_fixed))

    return found


def preload_cuda12_libraries() -> list[str]:
    """Register and preload CUDA 12 (`libcublas.so.12`) & cuDNN 9 (`libcudnn.so.9`) for CTranslate2.

    Google Colab's base OS image ships CUDA 13 (`/usr/local/cuda/lib64/libcublas.so.13`), while
    `ctranslate2` (`faster-whisper`) dynamically `dlopen()`s `libcublas.so.12` and `libcudnn.so.9`
    lazily on the first matrix multiplication inside `.align()` / `.transcribe()`.

    This function:
    1. Updates `LD_LIBRARY_PATH` for child processes.
    2. Registers `site-packages/nvidia/*/lib` with `ldconfig` when running as root on Linux (Colab).
    3. Preloads `libcublasLt.so.12`, `libcublas.so.12`, and `libcudnn*.so.9` via `ctypes.CDLL`
       (using `RTLD_LOCAL` so symbols never clash with PyTorch's CUDA 13 runtime) so `dlopen()`
       resolves every `DT_SONAME` immediately even in non-root containers.
    """
    global _LDCONFIG_REGISTERED

    if not sys.platform.startswith("linux"):
        return []

    lib_dirs = discover_nvidia_cu12_lib_dirs()
    if lib_dirs:
        existing_ld = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
        merged_ld: list[str] = []
        for d in [*(str(p) for p in lib_dirs), *existing_ld]:
            if d not in merged_ld:
                merged_ld.append(d)
        os.environ["LD_LIBRARY_PATH"] = ":".join(merged_ld)

        # Register in /etc/ld.so.cache when running as root (Google Colab default)
        if not _LDCONFIG_REGISTERED and hasattr(os, "geteuid") and os.geteuid() == 0:
            try:
                conf_path = Path("/etc/ld.so.conf.d/miximage-nvidia-cu12.conf")
                conf_body = "\n".join(str(p) for p in lib_dirs) + "\n"
                if not conf_path.is_file() or conf_path.read_text(encoding="utf-8") != conf_body:
                    conf_path.write_text(conf_body, encoding="utf-8")
                subprocess.run(
                    ["ldconfig"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=15,
                    check=False,
                )
                _LDCONFIG_REGISTERED = True
            except Exception as exc:
                logger.debug("Non-fatal ldconfig registration skip: %s", exc)

    # Two-pass topological preload of CUDA 12 / cuDNN 9 shared objects
    for _pass in range(2):
        for soname in _CUDA12_PRIORITY_SONAMES:
            if soname in _PRELOADED_CUDA_DLLS:
                continue
            loaded = False
            for d in lib_dirs:
                cand = d / soname
                if cand.is_file():
                    try:
                        _PRELOADED_CUDA_DLLS[soname] = ctypes.CDLL(str(cand))
                        loaded = True
                        break
                    except OSError:
                        continue
            if not loaded:
                try:
                    _PRELOADED_CUDA_DLLS[soname] = ctypes.CDLL(soname)
                except OSError:
                    continue

    return list(_PRELOADED_CUDA_DLLS.keys())


def load_16k_mono_wav_array(wav_path: Path) -> np.ndarray:
    """Load a 16kHz mono PCM WAV directly into a contiguous 1D float32 numpy array.

    Passing a pre-decoded 16kHz `np.ndarray` directly into Faster-Whisper and Stable-TS
    bypasses `faster_whisper.audio.decode_audio` (`av.open(..., metadata_errors='ignore')`),
    which breaks on PyAV >= 19, and avoids spawning redundant FFmpeg decode subprocesses.
    """
    try:
        import soundfile as sf

        audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)
        if sr != 16000 and arr.size > 0:
            # Linear resample safety guard if caller passed non-16kHz WAV in tests
            duration = arr.shape[0] / float(sr)
            target_len = max(1, int(round(duration * 16000)))
            x_old = np.linspace(0.0, 1.0, num=arr.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)
        return np.ascontiguousarray(arr, dtype=np.float32)
    except Exception as sf_exc:
        logger.debug("soundfile read fallback to stdlib wave (%s): %s", wav_path.name, sf_exc)

    try:
        with wave.open(str(wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sr = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())

        if sampwidth != 2:
            raise ValueError(f"Unsupported PCM sample width: {sampwidth}")

        pcm = np.frombuffer(raw_frames, dtype="<i2").astype(np.float32) / 32768.0
        if n_channels > 1:
            pcm = pcm.reshape(-1, n_channels).mean(axis=1, dtype=np.float32)
        if sr != 16000 and pcm.size > 0:
            duration = pcm.shape[0] / float(sr)
            target_len = max(1, int(round(duration * 16000)))
            x_old = np.linspace(0.0, 1.0, num=pcm.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        return np.ascontiguousarray(pcm, dtype=np.float32)
    except Exception as exc:
        raise TranscriptionError(
            user_message_th=f"ไม่สามารถอ่านข้อมูลคลื่นเสียง 16kHz จากไฟล์ '{wav_path.name}' ได้",
            detail=f"Failed loading 16kHz mono WAV array from {wav_path}: {exc}",
        ) from exc


def resolve_whisper_model_name(model_name: str) -> str:
    """Validate and resolve a Whisper model identifier across faster-whisper versions."""
    cleaned = (model_name or "large-v3-turbo").strip()
    if cleaned not in SUPPORTED_MODELS:
        logger.warning(
            "Requested model %r not in %s; defaulting to 'large-v3-turbo'",
            cleaned,
            SUPPORTED_MODELS,
        )
        cleaned = "large-v3-turbo"

    if cleaned == "large-v3-turbo":
        try:
            import faster_whisper.utils as fw_utils

            known_models = getattr(fw_utils, "_MODELS", {})
            if "large-v3-turbo" in known_models:
                return "large-v3-turbo"
            if "turbo" in known_models:
                return "turbo"
            return _TURBO_FALLBACK_REPO
        except Exception:
            return "large-v3-turbo"

    return cleaned


def _extract_segments_from_result(result: Any) -> list[RawSegment]:
    """Convert a Stable-TS WhisperResult into typed RawSegment instances."""
    if result is None:
        return []

    raw_segments = getattr(result, "segments", None)
    if raw_segments is None and isinstance(result, dict):
        raw_segments = result.get("segments", [])
    if not raw_segments:
        return []

    extracted: list[RawSegment] = []
    for seg in raw_segments:
        text = str(getattr(seg, "text", "") if not isinstance(seg, dict) else seg.get("text", ""))
        if not text or not text.strip():
            continue

        start = float(
            getattr(seg, "start", 0.0) if not isinstance(seg, dict) else seg.get("start", 0.0)
        )
        end = float(
            getattr(seg, "end", start) if not isinstance(seg, dict) else seg.get("end", start)
        )
        if end < start:
            end = start

        raw_words = (
            getattr(seg, "words", None) if not isinstance(seg, dict) else seg.get("words", None)
        ) or []

        words: list[WordTiming] = []
        for w in raw_words:
            w_text = str(
                getattr(w, "word", "") if not isinstance(w, dict) else w.get("word", "")
            )
            if not w_text:
                continue
            w_start = float(
                getattr(w, "start", start) if not isinstance(w, dict) else w.get("start", start)
            )
            w_end = float(
                getattr(w, "end", w_start) if not isinstance(w, dict) else w.get("end", w_start)
            )
            if w_end < w_start:
                w_end = w_start
            prob_val = (
                getattr(w, "probability", 1.0)
                if not isinstance(w, dict)
                else w.get("probability", 1.0)
            )
            prob = float(prob_val) if prob_val is not None else 1.0
            words.append(WordTiming(word=w_text, start=w_start, end=w_end, probability=prob))

        avg_logprob = float(
            (
                getattr(seg, "avg_logprob", 0.0)
                if not isinstance(seg, dict)
                else seg.get("avg_logprob", 0.0)
            )
            or 0.0
        )
        no_speech_prob = float(
            (
                getattr(seg, "no_speech_prob", 0.0)
                if not isinstance(seg, dict)
                else seg.get("no_speech_prob", 0.0)
            )
            or 0.0
        )
        compression_ratio = float(
            (
                getattr(seg, "compression_ratio", 1.0)
                if not isinstance(seg, dict)
                else seg.get("compression_ratio", 1.0)
            )
            or 1.0
        )

        extracted.append(
            RawSegment(
                text=text.strip(),
                start=start,
                end=end,
                words=words,
                avg_logprob=avg_logprob,
                no_speech_prob=no_speech_prob,
                compression_ratio=compression_ratio,
            )
        )

    return extracted


def _load_stable_faster_whisper(
    model_name: str,
    device: str,
    compute_type: str,
) -> Any:
    """Load a Faster-Whisper model wrapped by Stable-TS (`stable_whisper.load_faster_whisper`)."""
    if device == "cuda":
        loaded_libs = preload_cuda12_libraries()
        if loaded_libs:
            logger.info("Preloaded CUDA 12 / cuDNN 9 libraries for CTranslate2: %s", loaded_libs)

    try:
        import stable_whisper
    except ImportError as exc:
        raise TranscriptionError(
            user_message_th="ไม่พบไลบรารี stable-ts / faster-whisper ในระบบ กรุณาติดตั้ง requirements.txt",
            detail=f"Failed importing stable_whisper: {exc}",
        ) from exc

    resolved_model = resolve_whisper_model_name(model_name)
    logger.info(
        "Loading Faster-Whisper model=%s via stable-ts (device=%s, compute_type=%s)",
        resolved_model,
        device,
        compute_type,
    )

    try:
        return stable_whisper.load_faster_whisper(
            resolved_model,
            device=device,
            compute_type=compute_type,
        )
    except Exception as exc:
        err_msg = str(exc)
        if device == "cuda" and (
            "out of memory" in err_msg.lower()
            or "cuda" in err_msg.lower()
            or is_recoverable_cuda_error(exc)
        ):
            raise TranscriptionError(
                user_message_th=(
                    f"ไม่สามารถโหลดโมเดล '{model_name}' บน GPU ได้ (VRAM อาจไม่เพียงพอหรือขาดไลบรารี CUDA 12) "
                    "แนะนำให้ลองเลือกโมเดล 'large-v3-turbo' หรือ 'medium'"
                ),
                detail=f"CUDA load error for {resolved_model}: {exc}",
            ) from exc
        raise TranscriptionError(
            user_message_th=f"ไม่สามารถโหลดโมเดลรู้จำเสียง '{model_name}' ได้ กรุณาตรวจสอบการเชื่อมต่ออินเทอร์เน็ต",
            detail=f"load_faster_whisper({resolved_model}) failed: {exc}",
        ) from exc


def align_lyrics_with_audio(
    audio_16k_wav: Path | str,
    lyric_lines: list[str],
    model_name: str = "large-v3-turbo",
    language: Optional[str] = "th",
    requested_device: str = "auto",
    progress_callback: Optional[ProgressFn] = None,
) -> tuple[list[RawSegment], str, str]:
    """Forced-align cleaned user lyrics onto 16kHz vocal audio with zero spelling drift.

    Automatically preloads CUDA 12 shared libraries on Linux GPU hosts and falls back
    gracefully to `("cpu", "int8")` if a host lacks `libcublas.so.12` / `libcudnn.so.9`
    or runs out of GPU VRAM mid-alignment.

    Returns (segments, device_used, compute_type_used).
    """
    wav_path = Path(audio_16k_wav).resolve()
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        raise TranscriptionError(
            user_message_th="ไม่พบไฟล์เสียง 16kHz WAV สำหรับการซิงค์เนื้อเพลง",
            detail=f"Missing/empty 16kHz WAV: {wav_path}",
        )

    clean_lines = [ln.strip() for ln in lyric_lines if ln and ln.strip()]
    if not clean_lines:
        raise TranscriptionError(
            user_message_th="ไม่มีบรรทัดเนื้อเพลงสำหรับซิงค์เวลา กรุณาตรวจสอบเนื้อเพลงหลังทำความสะอาด",
            detail="Empty lyric_lines passed to align_lyrics_with_audio",
        )

    audio_array = load_16k_mono_wav_array(wav_path)
    if audio_array.size == 0:
        raise TranscriptionError(
            user_message_th="ไฟล์เสียง 16kHz WAV ไม่มีข้อมูลคลื่นเสียง",
            detail=f"Zero audio samples in {wav_path}",
        )

    joined_lyrics = "\n".join(clean_lines)
    effective_lang = (language or "").strip().lower()
    if not effective_lang or effective_lang == "auto":
        effective_lang = detect_dominant_language(joined_lyrics)

    initial_device, initial_compute = detect_compute_backend(requested_device)
    attempts: list[tuple[str, str]] = [(initial_device, initial_compute)]
    if initial_device == "cuda":
        attempts.append(("cpu", "int8"))

    def _on_align_progress(seek_sec: float, total_sec: float) -> None:
        if progress_callback is not None and total_sec > 0:
            ratio = max(0.0, min(1.0, float(seek_sec) / float(total_sec)))
            progress_callback(ratio)

    last_exc: Optional[BaseException] = None
    for attempt_idx, (cur_device, cur_compute) in enumerate(attempts):
        model = None
        try:
            model = _load_stable_faster_whisper(
                model_name=model_name,
                device=cur_device,
                compute_type=cur_compute,
            )
            logger.info(
                "Running Stable-TS forced alignment (%d lyric lines, lang=%s, samples=%d, device=%s)",
                len(clean_lines),
                effective_lang,
                audio_array.shape[0],
                cur_device,
            )
            result = model.align(
                audio_array,
                joined_lyrics,
                language=effective_lang,
                token_step=200,
                original_split=True,
                remove_instant_words=False,
                suppress_silence=True,
                suppress_word_ts=True,
                max_word_dur=3.0,
                nonspeech_skip=4.0,
                vad=False,
                verbose=None,
                progress_callback=_on_align_progress,
            )
            segments = _extract_segments_from_result(result)

            # Guarantee zero spelling drift when line counts match 1-to-1 with user's cleaned lines
            if len(segments) == len(clean_lines):
                for seg, exact_line in zip(segments, clean_lines):
                    seg.text = exact_line

            if not segments:
                raise TranscriptionError(
                    user_message_th="ไม่สามารถจัดวางเวลาเนื้อเพลงเข้ากับไฟล์เสียงได้ กรุณาตรวจสอบว่าไฟล์เสียงตรงกับเนื้อเพลง",
                    detail="Forced alignment returned zero segments",
                )

            return segments, cur_device, cur_compute
        except Exception as exc:
            last_exc = exc
            can_retry_cpu = (
                cur_device == "cuda"
                and attempt_idx + 1 < len(attempts)
                and is_recoverable_cuda_error(exc)
            )
            if can_retry_cpu:
                logger.warning(
                    "CUDA forced alignment encountered recoverable error (%s); retrying on CPU (int8)...",
                    exc,
                )
                continue
            if isinstance(exc, TranscriptionError):
                raise
            logger.exception("Forced alignment failed")
            raise TranscriptionError(
                user_message_th=f"เกิดข้อผิดพลาดระหว่างการซิงค์เนื้อเพลง (Forced Alignment): {exc}",
                detail=f"model.align failed on {cur_device}: {exc}",
            ) from exc
        finally:
            if model is not None:
                del model
            release_gpu_memory()

    raise TranscriptionError(
        user_message_th=f"เกิดข้อผิดพลาดระหว่างการซิงค์เนื้อเพลง (Forced Alignment): {last_exc}",
        detail=f"All alignment attempts failed: {last_exc}",
    )


def transcribe_audio_auto(
    audio_16k_wav: Path | str,
    model_name: str = "large-v3-turbo",
    language: Optional[str] = "th",
    requested_device: str = "auto",
    progress_callback: Optional[ProgressFn] = None,
) -> tuple[list[RawSegment], str, str]:
    """Auto-transcribe 16kHz vocal audio with Faster-Whisper + Stable-TS silence suppression.

    Automatically preloads CUDA 12 shared libraries on Linux GPU hosts and falls back
    gracefully to `("cpu", "int8")` if a host lacks `libcublas.so.12` / `libcudnn.so.9`
    or runs out of GPU VRAM mid-transcription.

    Returns (segments, device_used, compute_type_used).
    """
    wav_path = Path(audio_16k_wav).resolve()
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        raise TranscriptionError(
            user_message_th="ไม่พบไฟล์เสียง 16kHz WAV สำหรับการถอดเสียงเนื้อเพลง",
            detail=f"Missing/empty 16kHz WAV: {wav_path}",
        )

    audio_array = load_16k_mono_wav_array(wav_path)
    if audio_array.size == 0:
        raise TranscriptionError(
            user_message_th="ไฟล์เสียง 16kHz WAV ไม่มีข้อมูลคลื่นเสียง",
            detail=f"Zero audio samples in {wav_path}",
        )

    effective_lang: Optional[str] = (language or "").strip().lower() or None
    if effective_lang == "auto":
        effective_lang = None

    initial_device, initial_compute = detect_compute_backend(requested_device)
    attempts: list[tuple[str, str]] = [(initial_device, initial_compute)]
    if initial_device == "cuda":
        attempts.append(("cpu", "int8"))

    def _on_transcribe_progress(seek_sec: float, total_sec: float) -> None:
        if progress_callback is not None and total_sec > 0:
            ratio = max(0.0, min(1.0, float(seek_sec) / float(total_sec)))
            progress_callback(ratio)

    last_exc: Optional[BaseException] = None
    for attempt_idx, (cur_device, cur_compute) in enumerate(attempts):
        model = None
        try:
            model = _load_stable_faster_whisper(
                model_name=model_name,
                device=cur_device,
                compute_type=cur_compute,
            )
            logger.info(
                "Running Stable-TS auto transcription (lang=%s, samples=%d, device=%s)",
                effective_lang or "auto",
                audio_array.shape[0],
                cur_device,
            )
            result = model.transcribe(
                audio_array,
                language=effective_lang,
                task="transcribe",
                word_timestamps=True,
                regroup=True,
                suppress_silence=True,
                suppress_word_ts=True,
                vad=False,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                compression_ratio_threshold=2.4,
                beam_size=5,
                verbose=None,
                progress_callback=_on_transcribe_progress,
            )
            segments = _extract_segments_from_result(result)
            return segments, cur_device, cur_compute
        except Exception as exc:
            last_exc = exc
            can_retry_cpu = (
                cur_device == "cuda"
                and attempt_idx + 1 < len(attempts)
                and is_recoverable_cuda_error(exc)
            )
            if can_retry_cpu:
                logger.warning(
                    "CUDA auto transcription encountered recoverable error (%s); retrying on CPU (int8)...",
                    exc,
                )
                continue
            if isinstance(exc, TranscriptionError):
                raise
            logger.exception("Auto transcription failed")
            raise TranscriptionError(
                user_message_th=f"เกิดข้อผิดพลาดระหว่างการแกะเนื้อเพลงอัตโนมัติ: {exc}",
                detail=f"model.transcribe failed on {cur_device}: {exc}",
            ) from exc
        finally:
            if model is not None:
                del model
            release_gpu_memory()

    raise TranscriptionError(
        user_message_th=f"เกิดข้อผิดพลาดระหว่างการแกะเนื้อเพลงอัตโนมัติ: {last_exc}",
        detail=f"All transcription attempts failed: {last_exc}",
    )
