#!/usr/bin/env python3
"""Start the local sports feedback web app.

    python serve.py                 # http://127.0.0.1:8000
    python serve.py --port 8080
    python serve.py --host 0.0.0.0  # let other devices on your Wi-Fi open it (no login!)
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sports CV feedback web app")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: this Mac only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent / "data"),
                        help="Where sessions (videos, telemetry, reports) are stored")
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv

        env = Path(__file__).resolve().parent / ".env"
        if env.exists():
            load_dotenv(env)
    except ImportError:
        pass

    import uvicorn
    from src.app.server import create_app

    app = create_app(data_dir=args.data_dir)
    print(f"Sports CV feedback app: http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
