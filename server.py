"""CLI entrypoint for the FastAPI GPU/Local Worker & Static Web Studio server."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import uvicorn

from src.api_server import create_api_app
from src.config import SUPPORTED_DEVICES, AppConfig, configure_logging

logger = logging.getLogger(__name__)


def build_server_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mv-subtitle-server",
        description="FastAPI Worker & Local Web Studio Server for Thai MV & Song Subtitle Studio",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Bind host (default: 127.0.0.1 locally; use 0.0.0.0 inside containers).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (default: 8000).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=list(SUPPORTED_DEVICES),
        default=None,
        help="Compute backend: auto (default), cuda, or cpu.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify FastAPI application initialization and health endpoint then exit.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    configure_logging(logging.INFO)
    parser = build_server_arg_parser()
    args = parser.parse_args(argv)

    config = AppConfig.from_env()
    requested_device = args.device or config.default_device
    project_root = Path(__file__).resolve().parent

    fastapi_app = create_api_app(
        config=config,
        forced_device=requested_device,
        project_root=project_root,
    )

    if args.check:
        from fastapi.testclient import TestClient

        client = TestClient(fastapi_app)
        resp = client.get("/api/health")
        if resp.status_code != 200:
            logger.error("Health check failed: %s", resp.text)
            return 1
        logger.info("FastAPI Server preflight OK: %s", resp.json())
        return 0

    web_dist = project_root / "web" / "dist" / "index.html"
    if web_dist.is_file():
        logger.info("Serving MixImage-style Web Studio + API at http://%s:%d", args.host, args.port)
    else:
        logger.info("Serving FastAPI Worker API at http://%s:%d/api/health", args.host, args.port)

    uvicorn.run(
        fastapi_app,
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
