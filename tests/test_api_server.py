"""Integration tests for FastAPI Colab/Local GPU Worker and 1-Cell Colab Notebook bundle."""

from __future__ import annotations

import ast
import base64
import json
import math
import re
import shutil
import struct
import time
import wave
import zlib
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from src.api_server import create_api_app
from src.config import AppConfig
from src.models import RawSegment, WordTiming
from src.transcriber import (
    align_lyrics_with_audio,
    is_recoverable_cuda_error,
    load_16k_mono_wav_array,
    transcribe_audio_auto,
)


def test_load_16k_mono_wav_array_bypasses_pyav_and_resamples_cleanly(tmp_path: Path) -> None:
    wav_44k_stereo = tmp_path / "stereo_44k.wav"
    sr = 44100
    with wave.open(str(wav_44k_stereo), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(sr):  # 1.0 second
            v = int(8000 * math.sin(2.0 * math.pi * 440.0 * (i / sr)))
            frames.extend(struct.pack("<hh", v, v))
        wf.writeframes(bytes(frames))

    arr = load_16k_mono_wav_array(wav_44k_stereo)
    assert arr.ndim == 1
    assert str(arr.dtype) == "float32"
    assert abs(arr.shape[0] - 16000) <= 2
    assert float(arr.max()) > 0.1


def test_unified_colab_notebook_cell1_is_valid_python_and_exposes_both_vdo_and_subtitle_apis() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    unified_nb_path = root_dir / "web" / "colab" / "MixImage_Studio_Colab_GPU.ipynb"
    assert unified_nb_path.is_file()

    nb = json.loads(unified_nb_path.read_text(encoding="utf-8"))
    cell1_code = "".join(nb["cells"][1]["source"])
    # Cell 1 must compile as 100% pure Python (so Ctrl+V paste works anywhere)
    ast.parse(cell1_code)
    assert "/api/health" in cell1_code
    assert "/health" in cell1_code


def _make_wav_bytes(duration_sec: float = 3.0, sample_rate: int = 16000) -> bytes:
    import io

    buf = io.BytesIO()
    n_frames = int(duration_sec * sample_rate)
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(n_frames):
            sample = int(6000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def test_api_health_cors_and_private_network_access_headers(tmp_path: Path) -> None:
    cfg = AppConfig(app_temp_dir=tmp_path / "tmp", output_dir=tmp_path / "out")
    app = create_api_app(config=cfg, forced_device="cpu")
    client = TestClient(app)

    # Chrome Private Network Access preflight from https://*.miximage.shop -> http://127.0.0.1:8000
    pna_resp = client.options(
        "/api/health",
        headers={
            "Origin": "https://mixsub.miximage.shop",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert pna_resp.status_code == 204
    assert pna_resp.headers.get("Access-Control-Allow-Private-Network") == "true"
    assert pna_resp.headers.get("Access-Control-Allow-Origin") == "*"

    resp = client.get("/api/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "mv-subtitle-studio"
    assert payload["device"] == "cpu"
    assert payload["compute_type"] == "int8"
    assert "large-v3-turbo" in payload["supported_models"]


def test_api_lyrics_clean_endpoint(tmp_path: Path) -> None:
    cfg = AppConfig(app_temp_dir=tmp_path / "tmp", output_dir=tmp_path / "out")
    client = TestClient(create_api_app(config=cfg, forced_device="cpu"))

    resp = client.post(
        "/api/lyrics/clean",
        json={
            "raw_text": "*ชื่อเพลง: ดาว\n*สไตร์: Pop\n*เนื้อเพลง:\n[Verse]\nมองดูดาว~~~ (เบาๆ)\n",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["cleaned_text"] == "มองดูดาว"
    assert body["detected_title"] == "ดาว"
    assert body["recommended_mode"] == "lyrics_sync"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required for job test")
def test_api_async_job_submission_and_polling_lifecycle(tmp_path: Path) -> None:
    cfg = AppConfig(app_temp_dir=tmp_path / "tmp", output_dir=tmp_path / "out")
    app = create_api_app(config=cfg, forced_device="cpu")
    client = TestClient(app)

    def _fake_align(
        audio_16k_wav: Path | str,
        lyric_lines: list[str],
        model_name: str = "small",
        language: Optional[str] = "th",
        requested_device: str = "cpu",
        progress_callback: Any = None,
    ) -> tuple[list[RawSegment], str, str]:
        if progress_callback:
            progress_callback(0.5)
        return (
            [
                RawSegment(
                    text=lyric_lines[0],
                    start=0.5,
                    end=2.6,
                    words=[WordTiming(word=lyric_lines[0], start=0.5, end=2.6)],
                )
            ],
            "cpu",
            "int8",
        )

    with patch("src.pipeline.align_lyrics_with_audio", side_effect=_fake_align):
        submit = client.post(
            "/api/jobs",
            files={"media_file": ("เพลงรัก_MV.wav", _make_wav_bytes(3.5), "audio/wav")},
            data={
                "raw_lyrics": "*เนื้อเพลง:\n[Chorus]\nยังรักเธอเสมอ~~~ (ร้องนุ่ม)",
                "cleaned_lyrics": "ยังรักเธอเสมอ",
                "preset": "pop_ballad",
                "model_name": "small",
                "language": "th",
                "use_vocal_separation": "false",
                "breathing_gap_ms": "75",
            },
        )
        assert submit.status_code == 202
        job_id = submit.json()["job_id"]

        final_data = None
        for _ in range(40):
            poll = client.get(f"/api/jobs/{job_id}")
            assert poll.status_code == 200
            data = poll.json()
            if data["status"] in {"completed", "failed"}:
                final_data = data
                break
            time.sleep(0.05)

    assert final_data is not None
    assert final_data["status"] == "completed"
    res = final_data["result"]
    assert res["mode"] == "lyrics_sync"
    assert res["media_stem"] == "เพลงรัก_MV"
    assert len(res["cues"]) == 1
    assert res["cues"][0]["text"] == "ยังรักเธอเสมอ"
    assert "00:00:00,500" in res["srt_content"]
    assert res["vtt_content"].startswith("WEBVTT")


def test_one_cell_colab_gpu_worker_notebook_integrity_and_download(tmp_path: Path) -> None:
    root_dir = Path(__file__).resolve().parent.parent
    nb_path = root_dir / "colab_gpu_worker.ipynb"
    assert nb_path.is_file(), "colab_gpu_worker.ipynb must exist at project root"

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 1, "Colab GPU worker must be a single 1-click code cell"

    cell_source = "".join(code_cells[0]["source"])
    ast.parse(cell_source)

    # Extract embedded bundle and verify every unpacked Python module compiles cleanly
    m = re.search(r'BUNDLE_B64\s*=\s*"([A-Za-z0-9+/=]+)"', cell_source)
    assert m is not None
    file_map = json.loads(zlib.decompress(base64.b64decode(m.group(1))).decode("utf-8"))
    assert "server.py" in file_map
    assert "src/api_server.py" in file_map
    assert "src/pipeline.py" in file_map
    for rel_name, py_code in file_map.items():
        ast.parse(py_code, filename=rel_name)

    # Verify /colab_gpu_worker.ipynb endpoint serves downloadable notebook
    cfg = AppConfig(app_temp_dir=tmp_path / "tmp", output_dir=tmp_path / "out")
    client = TestClient(create_api_app(config=cfg, forced_device="cpu", project_root=root_dir))
    dl_resp = client.get("/colab_gpu_worker.ipynb")
    assert dl_resp.status_code == 200
    assert json.loads(dl_resp.text)["nbformat"] == 4


def test_cuda12_libcublas_missing_automatically_falls_back_to_cpu_in_align_and_transcribe(
    tmp_path: Path,
) -> None:
    """Verify exact Colab CUDA 13 `libcublas.so.12` / `libcudnn.so.9` errors fall back cleanly to CPU."""
    wav_16k = tmp_path / "vocal_16k.wav"
    wav_16k.write_bytes(_make_wav_bytes(2.5, 16000))

    assert is_recoverable_cuda_error(
        RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
    )
    assert is_recoverable_cuda_error(
        RuntimeError("Library libcudnn.so.9 is not found or cannot be loaded")
    )

    loaded_devices: list[tuple[str, str]] = []

    class _FakeCudaFailingThenCpuModel:
        def __init__(self, device: str) -> None:
            self.device = device

        def align(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if self.device == "cuda":
                raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
            return {
                "segments": [
                    {
                        "text": "ตีสามแล้วยังไม่นอน",
                        "start": 0.25,
                        "end": 2.1,
                        "words": [
                            {"word": "ตีสามแล้วยังไม่นอน", "start": 0.25, "end": 2.1, "probability": 0.96}
                        ],
                    }
                ]
            }

        def transcribe(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if self.device == "cuda":
                raise RuntimeError("Library libcudnn.so.9 is not found or cannot be loaded")
            return {
                "segments": [
                    {
                        "text": "จุดเขียวของเธอยังออน",
                        "start": 0.4,
                        "end": 2.2,
                        "words": [
                            {"word": "จุดเขียวของเธอยังออน", "start": 0.4, "end": 2.2, "probability": 0.94}
                        ],
                    }
                ]
            }

    def _fake_loader(model_name: str, device: str, compute_type: str) -> Any:
        loaded_devices.append((device, compute_type))
        return _FakeCudaFailingThenCpuModel(device)

    with (
        patch("src.transcriber.detect_compute_backend", return_value=("cuda", "float16")),
        patch("src.transcriber._load_stable_faster_whisper", side_effect=_fake_loader),
    ):
        segs_align, dev_align, ctype_align = align_lyrics_with_audio(
            audio_16k_wav=wav_16k,
            lyric_lines=["ตีสามแล้วยังไม่นอน"],
            model_name="large-v3",
            language="th",
            requested_device="auto",
        )
        assert dev_align == "cpu"
        assert ctype_align == "int8"
        assert len(segs_align) == 1
        assert segs_align[0].text == "ตีสามแล้วยังไม่นอน"

        loaded_devices.clear()
        segs_tx, dev_tx, ctype_tx = transcribe_audio_auto(
            audio_16k_wav=wav_16k,
            model_name="large-v3-turbo",
            language="th",
            requested_device="auto",
        )
        assert dev_tx == "cpu"
        assert ctype_tx == "int8"
        assert len(segs_tx) == 1
        assert segs_tx[0].text == "จุดเขียวของเธอยังออน"
        assert loaded_devices == [("cuda", "float16"), ("cpu", "int8")]


def test_both_colab_notebooks_install_cuda12_cublas_and_cudnn_and_ldconfig() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    for rel in ("colab_gpu_worker.ipynb", "web/colab/MixImage_Studio_Colab_GPU.ipynb"):
        nb = json.loads((root_dir / rel).read_text(encoding="utf-8"))
        full_src = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        assert "nvidia-cublas-cu12" in full_src, f"{rel} missing nvidia-cublas-cu12"
        assert "nvidia-cudnn-cu12" in full_src, f"{rel} missing nvidia-cudnn-cu12"
        assert "ldconfig" in full_src, f"{rel} missing ldconfig registration"
