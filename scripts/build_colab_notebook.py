"""Build a self-contained 1-Cell Google Colab GPU Worker notebook (`colab_gpu_worker.ipynb`).

Embeds the verified `src/` + `server.py` backend directly into a single-cell Colab notebook so
creators can download `.ipynb` from the Web Studio (or open via 1-Click Colab link), press Play
on ONE cell without uploading any folder, and immediately get a `https://*.trycloudflare.com`
GPU acceleration endpoint.
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

EMBEDDED_FILES: tuple[str, ...] = (
    "src/__init__.py",
    "src/config.py",
    "src/models.py",
    "src/audio_utils.py",
    "src/vocal_separator.py",
    "src/lyrics_parser.py",
    "src/transcriber.py",
    "src/thai_formatter.py",
    "src/subtitle_io.py",
    "src/pipeline.py",
    "src/api_server.py",
    "server.py",
)


def build_bundle_payload(root: Path) -> str:
    file_map: dict[str, str] = {}
    for rel_path in EMBEDDED_FILES:
        full_path = root / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"Missing required backend module: {full_path}")
        file_map[rel_path] = full_path.read_text(encoding="utf-8")

    raw_json = json.dumps(file_map, ensure_ascii=False).encode("utf-8")
    compressed = zlib.compress(raw_json, level=9)
    return base64.b64encode(compressed).decode("ascii")


def generate_notebook_dict(bundle_b64: str) -> dict:
    markdown_intro = [
        "# ⚡ Thai MV & Song Subtitle Studio — Colab GPU Worker (1-Cell Launcher)\n",
        "\n",
        "เซิร์ฟเวอร์เร่งความเร็วซิงค์ซับไตเติลเพลง/MV ด้วย **Google Colab GPU (T4 / L4 / A100)** เชื่อมต่อตรงเข้าหน้าเว็บสตูดิโอผ่าน **Cloudflare Quick Tunnel (`trycloudflare.com`)**\n",
        "\n",
        "### วิธีใช้งาน (ง่ายที่สุดใน 3 ขั้นตอน)\n",
        "1. ตรวจสอบเมนูด้านบน **`Runtime` -> `Change runtime type`** ว่าเลือก **`T4 GPU`** หรือ **`L4 GPU`** แล้ว\n",
        "2. กดปุ่ม **▶ Play** ที่เซลล์ด้านล่างเพียง **เซลล์เดียว** (รอติดตั้งครั้งแรก ~1–2 นาที)\n",
        "3. คัดลอกลิงก์ **`https://xxxx-xxxx.trycloudflare.com`** ที่แสดงในกรอบสีเขียว ไปวางในช่อง **Colab Server** บนหน้าเว็บ แล้วกด **`🔄 ทดสอบ`** ได้เลย!"
    ]

    cell_code = f'''# @title 🚀 รันเซิร์ฟเวอร์ Colab GPU สำหรับ Thai MV & Song Subtitle Studio (คลิกปุ่ม Play เซลล์เดียวจบ)
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zlib
from pathlib import Path

PRELOAD_DEFAULT_MODEL = True  # @param {{type:"boolean"}}
DEFAULT_WHISPER_MODEL = "large-v3-turbo"  # @param ["large-v3-turbo", "large-v3", "medium", "small"]

print("====================================================================")
print("🎵 Thai MV & Song Subtitle Studio — กำลังเตรียมระบบ Colab GPU Worker")
print("====================================================================")

# 1. Check GPU availability
try:
    import torch
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"✅ พบการ์ดจอ GPU: {{gpu_name}} ({{vram_gb:.1f}} GB VRAM)")
    else:
        print("⚠️ คำเตือน: ไม่พบการ์ดจอ GPU (กำลังรันบน CPU)! แนะนำให้เปลี่ยน Runtime -> Change runtime type -> T4 GPU หรือ L4 GPU")
except Exception as exc:
    print(f"ℹ️ กำลังตรวจสอบสภาพแวดล้อม PyTorch: {{exc}}")

# 2. Install FFmpeg & cloudflared tunnel binary
if shutil.which("ffmpeg") is None:
    print("🔧 กำลังติดตั้ง FFmpeg...")
    subprocess.run(["apt-get", "update", "-qq"], check=False)
    subprocess.run(["apt-get", "install", "-y", "-qq", "ffmpeg"], check=True)

CLOUDFLARED_BIN = Path("/usr/local/bin/cloudflared")
if not CLOUDFLARED_BIN.exists():
    print("🌐 กำลังติดตั้ง Cloudflare Quick Tunnel (cloudflared)...")
    urllib.request.urlretrieve(
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        str(CLOUDFLARED_BIN),
    )
    CLOUDFLARED_BIN.chmod(0o755)

# 3. Install Python dependencies (including CUDA 12 cuBLAS + cuDNN 9 required by CTranslate2 on Colab CUDA 13)
PIP_PACKAGES = [
    "faster-whisper>=1.1.0",
    "stable-ts>=2.17.4",
    "nvidia-cublas-cu12",
    "nvidia-cudnn-cu12>=9.0.0",
    "demucs>=4.0.1",
    "soundfile>=0.12.1",
    "pythainlp>=5.0.4",
    "fastapi>=0.115.0",
    "uvicorn>=0.30.0",
    "python-multipart>=0.0.9",
    "python-dotenv>=1.0.1",
    "pandas>=2.0.0",
]
print("📦 กำลังติดตั้งไลบรารี AI (Demucs + Faster-Whisper + CUDA 12 cuBLAS/cuDNN + PyThaiNLP)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP_PACKAGES], check=True)

# Register installed nvidia/*/lib (libcublas.so.12, libcudnn.so.9) into system ldconfig cache
import site as _site
_nv_dirs = []
for _sp in [*_site.getsitepackages(), _site.getusersitepackages()]:
    _nv_base = Path(_sp) / "nvidia"
    if _nv_base.is_dir():
        for _lb in sorted(_nv_base.glob("*/lib")):
            if _lb.is_dir() and str(_lb) not in _nv_dirs:
                _nv_dirs.append(str(_lb))
if _nv_dirs:
    Path("/etc/ld.so.conf.d/miximage-nvidia-cu12.conf").write_text("\\n".join(_nv_dirs) + "\\n", encoding="utf-8")
    subprocess.run(["ldconfig"], check=False)
    os.environ["LD_LIBRARY_PATH"] = ":".join([*_nv_dirs, os.environ.get("LD_LIBRARY_PATH", "")]).strip(":")

# 4. Unpack embedded verified backend source code
WORKER_DIR = Path("/content/mv_subtitle_worker")
WORKER_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_B64 = "{bundle_b64}"
file_map = json.loads(zlib.decompress(base64.b64decode(BUNDLE_B64)).decode("utf-8"))
for rel_path, content in file_map.items():
    dest = WORKER_DIR / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")

os.environ["DEFAULT_MODEL"] = DEFAULT_WHISPER_MODEL

if PRELOAD_DEFAULT_MODEL:
    print(f"⚡ กำลังเตรียมแคชโมเดล {{DEFAULT_WHISPER_MODEL}} ล่วงหน้า...")
    preload_code = (
        "import stable_whisper, gc, torch; "
        "dev = 'cuda' if torch.cuda.is_available() else 'cpu'; "
        "ctype = 'float16' if dev == 'cuda' else 'int8'; "
        f"m = stable_whisper.load_faster_whisper({{DEFAULT_WHISPER_MODEL!r}}, device=dev, compute_type=ctype); "
        "del m; gc.collect(); "
        "torch.cuda.empty_cache() if torch.cuda.is_available() else None"
    )
    subprocess.run([sys.executable, "-c", preload_code], cwd=str(WORKER_DIR), check=False)

# 5. Launch FastAPI server on 127.0.0.1:8000
print("🚀 กำลังเปิด FastAPI GPU Server บนพอร์ต 8000...")
api_proc = subprocess.Popen(
    [sys.executable, "server.py", "--host", "127.0.0.1", "--port", "8000", "--device", "auto"],
    cwd=str(WORKER_DIR),
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

health_ok = False
for _ in range(45):
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2) as resp:
            if resp.status == 200:
                health_data = json.loads(resp.read().decode("utf-8"))
                health_ok = True
                break
    except Exception:
        time.sleep(1.0)

if not health_ok:
    raise RuntimeError("ไม่สามารถเปิด FastAPI Server บนพอร์ต 8000 ได้ กรุณาลองรันเซลล์ใหม่อีกครั้ง")

# 6. Start Cloudflare Quick Tunnel and extract public HTTPS URL
tunnel_proc = subprocess.Popen(
    [str(CLOUDFLARED_BIN), "tunnel", "--url", "http://127.0.0.1:8000", "--no-autoupdate"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)

tunnel_url = None
url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com")
deadline = time.time() + 45

while time.time() < deadline and tunnel_url is None:
    line = tunnel_proc.stdout.readline() if tunnel_proc.stdout else ""
    if not line:
        time.sleep(0.2)
        continue
    match = url_pattern.search(line)
    if match:
        tunnel_url = match.group(0)
        break

if not tunnel_url:
    api_proc.terminate()
    tunnel_proc.terminate()
    raise RuntimeError("ไม่สามารถสร้างลิงก์ trycloudflare.com ได้ กรุณากดรันเซลล์ใหม่อีกครั้ง")

def _drain_stream(stream, prefix=""):
    for ln in iter(stream.readline, ""):
        clean_ln = ln.rstrip()
        if clean_ln:
            print(f"{{prefix}}{{clean_ln}}")

threading.Thread(target=_drain_stream, args=(tunnel_proc.stdout, "[tunnel] "), daemon=True).start()

print("\\n" + "=" * 70)
print("🟢 COLAB GPU SERVER ออนไลน์พร้อมใช้งานแล้ว!")
print("📋 คัดลอกลิงก์ด้านล่างไปวางในช่อง Colab Server บนหน้าเว็บสตูดิโอ:\\n")
print(f"   {{tunnel_url}}\\n")
print(f"💻 ฮาร์ดแวร์: {{health_data.get('hardware_summary_th', '')}}")
print("⚠️ เปิดแท็บ Colab นี้ค้างไว้ระหว่างใช้งาน (กดปุ่ม Stop เมื่อเลิกใช้งาน)")
print("=" * 70 + "\\n")

try:
    _drain_stream(api_proc.stdout, "[worker] ")
except KeyboardInterrupt:
    print("\\n🛑 กำลังปิดเซิร์ฟเวอร์ Colab GPU Worker...")
finally:
    api_proc.terminate()
    tunnel_proc.terminate()
'''

    source_lines = [line + "\n" for line in cell_code.splitlines()]
    if source_lines:
        source_lines[-1] = source_lines[-1].rstrip("\n")

    return {
        "cells": [
            {
                "cell_type": "markdown",
                "metadata": {},
                "source": markdown_intro,
            },
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {"cellView": "form"},
                "outputs": [],
                "source": source_lines,
            },
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.10.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    bundle_b64 = build_bundle_payload(ROOT_DIR)
    nb_dict = generate_notebook_dict(bundle_b64)
    nb_json = json.dumps(nb_dict, ensure_ascii=False, indent=1) + "\n"

    root_nb = ROOT_DIR / "colab_gpu_worker.ipynb"
    public_nb = ROOT_DIR / "web" / "public" / "colab_gpu_worker.ipynb"
    ts_bundle = ROOT_DIR / "web" / "src" / "subtitleStudio" / "embeddedBackendBundle.ts"

    public_nb.parent.mkdir(parents=True, exist_ok=True)
    ts_bundle.parent.mkdir(parents=True, exist_ok=True)

    root_nb.write_text(nb_json, encoding="utf-8")
    public_nb.write_text(nb_json, encoding="utf-8")
    ts_bundle.write_text(
        "// Auto-generated by scripts/build_colab_notebook.py — DO NOT EDIT MANUALLY\n"
        f"export const SUBTITLE_BACKEND_BUNDLE_B64 = {json.dumps(bundle_b64)};\n",
        encoding="utf-8",
    )
    print(f"Generated 1-cell Colab GPU Worker notebook -> {root_nb} ({len(nb_json):,} bytes)")
    print(f"Generated TypeScript embedded bundle -> {ts_bundle}")
    print(f"Copied static web asset -> {public_nb}")


if __name__ == "__main__":
    main()
