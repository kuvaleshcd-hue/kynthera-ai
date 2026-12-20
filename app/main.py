"""Avatar Copilot CLI entry point (desktop UI, FastAPI server, or both)."""

from __future__ import annotations

import argparse
import logging
import threading

import uvicorn

from app.config import Settings
from app.pipeline import CopilotPipeline
from app.server import create_app


def _configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="AVATAR COPILOT — Local AI Digital Human")
    parser.add_argument(
        "--mode",
        choices=["ui", "server", "both"],
        default="ui",
        help="Launch desktop UI, FastAPI WebSocket server, or both.",
    )
    parser.add_argument("--host", default=None, help="API server bind host (default from .env).")
    parser.add_argument("--port", type=int, default=None, help="API server port (default from .env).")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    args = parser.parse_args()

    _configure_logging(args.verbose)
    settings = Settings.from_env()
    if args.host:
        settings.api_host = args.host
    if args.port:
        settings.api_port = args.port

    pipeline = CopilotPipeline(settings)

    if args.mode == "server":
        api_app = create_app(settings=settings, pipeline=pipeline)
        uvicorn.run(api_app, host=settings.api_host, port=settings.api_port)
        return 0

    if args.mode == "both":
        api_app = create_app(settings=settings, pipeline=pipeline)
        server_thread = threading.Thread(
            target=uvicorn.run,
            args=(api_app,),
            kwargs={"host": settings.api_host, "port": settings.api_port, "log_level": "warning"},
            daemon=True,
        )
        server_thread.start()

    from app.desktop_ui import launch_desktop_ui

    return launch_desktop_ui(settings=settings, pipeline=pipeline)


if __name__ == "__main__":
    raise SystemExit(main())
