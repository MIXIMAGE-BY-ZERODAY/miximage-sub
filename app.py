"""CLI & Gradio Web UI entrypoint for Thai MV & Song Subtitle Studio."""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

from src.audio_utils import check_ffmpeg_available
from src.config import (
    SUPPORTED_DEVICES,
    AppConfig,
    configure_logging,
    detect_compute_backend,
    get_hardware_summary,
)
from src.thai_formatter import tokenize_mv_words
from ui.gradio_app import create_gradio_app

logger = logging.getLogger(__name__)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mv-subtitle-studio",
        description="Thai MV & Song Subtitle Studio (.SRT & .VTT) — Gradio Web Server",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=None,
        help="Create a public Gradio share URL (recommended on Google Colab).",
    )
    parser.add_argument(
        "--no-share",
        action="store_true",
        help="Force local-only mode even if GRADIO_SHARE=true in .env.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Port for Gradio HTTP server (default: 7860 or GRADIO_PORT).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Server bind address (defaults to 0.0.0.0 when --share else 127.0.0.1).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=list(SUPPORTED_DEVICES),
        default=None,
        help="Compute device selection: auto (default), cuda, or cpu.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run non-blocking environment, FFmpeg, PyThaiNLP, and UI build check then exit.",
    )
    return parser


def run_preflight_check(config: AppConfig, requested_device: str) -> int:
    """Verify runtime dependencies, FFmpeg, PyThaiNLP tokenizer, and Gradio UI build."""
    logger.info("Running preflight verification...")
    config.ensure_directories()

    ffmpeg_path, ffprobe_path = check_ffmpeg_available(
        ffmpeg_bin=config.ffmpeg_bin,
        ffprobe_bin=config.ffprobe_bin,
    )
    logger.info("FFmpeg OK: %s | FFprobe OK: %s", ffmpeg_path, ffprobe_path)

    device, compute_type = detect_compute_backend(requested_device)
    logger.info("Compute backend resolved: device=%s, compute_type=%s", device, compute_type)
    logger.info("Hardware summary: %s", get_hardware_summary(requested_device))

    sample_tokens = tokenize_mv_words("ยังรักเธอเหมือนเดิม Still loving you don't cry")
    logger.info("PyThaiNLP newmm tokenization OK (%d tokens)", len(sample_tokens))

    app = create_gradio_app(config=config, forced_device=requested_device)
    logger.info("Gradio Blocks UI constructed cleanly (%s)", type(app).__name__)
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging(logging.INFO)
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = AppConfig.from_env()
    requested_device = args.device or config.default_device

    if args.check:
        return run_preflight_check(config=config, requested_device=requested_device)

    share_enabled = config.gradio_share
    if args.share:
        share_enabled = True
    if args.no_share:
        share_enabled = False

    port = args.port if args.port is not None else config.gradio_port
    host = args.host or ("0.0.0.0" if share_enabled else "127.0.0.1")

    config.ensure_directories()
    logger.info(
        "Launching Thai MV & Song Subtitle Studio on %s:%d (share=%s, device=%s)",
        host,
        port,
        share_enabled,
        requested_device,
    )

    demo = create_gradio_app(config=config, forced_device=requested_device)
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name=host,
        server_port=port,
        share=share_enabled,
        show_error=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
