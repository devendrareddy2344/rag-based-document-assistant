"""
run.py — Single-command launcher for the RAG Q&A Bot.

Starts BOTH servers simultaneously:
  • FastAPI   → http://localhost:8000  (REST API + Swagger at /docs)
  • Streamlit → http://localhost:8501  (Web UI with document upload)

Usage:
    python run.py
    python run.py --api-port 8000 --ui-port 8501
    python run.py --no-browser    # skip auto-opening browser

Press Ctrl+C to stop both servers.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT   = Path(__file__).resolve().parent
PYTHON = sys.executable

# ── Suppress Streamlit's Segment analytics to stop browser
#    "Tracking Prevention" warnings — set before launching the process
_ST_ENV = {
    **os.environ,
    "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
    "STREAMLIT_TELEMETRY_ENABLED":          "false",
    # Suppress the urllib3/requests version mismatch warning
    "PYTHONWARNINGS": "ignore::UserWarning",
}


# ─── Command builders ─────────────────────────────────────────

def _build_api_cmd(host: str, port: int) -> list[str]:
    return [
        PYTHON, "-m", "uvicorn",
        "api:app",
        "--host",      host,
        "--port",      str(port),
        "--reload",                  # hot-reload on code changes
        "--log-level", "info",
    ]


def _build_ui_cmd(host: str, port: int) -> list[str]:
    return [
        PYTHON, "-m", "streamlit", "run", "app.py",
        "--server.port",              str(port),
        "--server.address",           host,
        "--server.headless",          "true",
        "--browser.gatherUsageStats", "false",   # disable Segment telemetry
        "--theme.base",               "light",
        "--theme.primaryColor",       "#667eea",
    ]


# ─── Health-check helper ──────────────────────────────────────

def wait_for_api(port: int, timeout_secs: int = 180, poll: float = 2.0) -> bool:
    """
    Poll /health until FastAPI responds or timeout_secs elapses.
    timeout_secs=180 gives 3 minutes — enough for model download on first run.
    """
    import urllib.request
    url      = f"http://localhost:{port}/health"
    deadline = time.time() + timeout_secs
    attempt  = 0

    while time.time() < deadline:
        attempt += 1
        try:
            urllib.request.urlopen(url, timeout=3)
            return True
        except Exception:
            remaining = int(deadline - time.time())
            print(
                f"[Launcher] Waiting for FastAPI… "
                f"(attempt {attempt}, {remaining}s left)",
                end="\r",
                flush=True,
            )
            time.sleep(poll)

    print()  # newline after the \r
    return False


# ─── Main launcher ────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch FastAPI + Streamlit for the RAG Q&A Bot.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py                          # default ports
  python run.py --api-port 8080          # custom API port
  python run.py --no-browser             # don't open browser automatically
        """,
    )
    parser.add_argument("--host",       default="127.0.0.1",
                        help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--api-port",   type=int, default=8000,
                        help="FastAPI port (default: 8000)")
    parser.add_argument("--ui-port",    type=int, default=8501,
                        help="Streamlit port (default: 8501)")
    parser.add_argument("--no-browser", action="store_true",
                        help="Do not open the browser automatically")
    parser.add_argument("--no-reload",  action="store_true",
                        help="Disable uvicorn auto-reload (faster cold start)")
    args = parser.parse_args()

    # ── Banner ────────────────────────────────────────────────
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║         RAG Document Q&A Bot — Starting Up           ║")
    print("╠══════════════════════════════════════════════════════╣")
    print(f"║  FastAPI   →  http://localhost:{args.api_port:<24}║")
    print(f"║  Swagger   →  http://localhost:{args.api_port}/docs{' ' * 19}║")
    print(f"║  Web UI    →  http://localhost:{args.ui_port:<24}║")
    print("╠══════════════════════════════════════════════════════╣")
    print("║  First start may take 60-90s (model download)        ║")
    print("║  Press Ctrl+C to stop both servers.                  ║")
    print("╚══════════════════════════════════════════════════════╝")
    print()

    # ── Process registry ──────────────────────────────────────
    procs: list[subprocess.Popen] = []

    def shutdown(sig=None, frame=None) -> None:
        print("\n\n[Launcher] Shutting down…")
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        time.sleep(1.5)
        for p in procs:
            try:
                p.kill()
            except Exception:
                pass
        print("[Launcher] All servers stopped. Goodbye!")
        sys.exit(0)

    signal.signal(signal.SIGINT,  shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ── Start FastAPI ──────────────────────────────────────────
    api_cmd = _build_api_cmd(args.host, args.api_port)
    if args.no_reload:
        api_cmd = [c for c in api_cmd if c != "--reload"]

    print(f"[Launcher] Starting FastAPI on port {args.api_port}…")
    api_proc = subprocess.Popen(api_cmd, cwd=str(ROOT), env=_ST_ENV)
    procs.append(api_proc)

    # ── Wait for FastAPI (model loads on startup) ─────────────
    print(f"[Launcher] Waiting up to 3 min for FastAPI to be ready…")
    api_ready = wait_for_api(args.api_port, timeout_secs=180)

    if api_ready:
        print(f"\n[Launcher] ✔ FastAPI is ready → http://localhost:{args.api_port}")
    else:
        print(f"\n[Launcher] ⚠  FastAPI health check timed out — "
              "check the uvicorn output above for errors.")

    # ── Start Streamlit ────────────────────────────────────────
    ui_cmd = _build_ui_cmd(args.host, args.ui_port)
    print(f"[Launcher] Starting Streamlit on port {args.ui_port}…")
    ui_proc = subprocess.Popen(ui_cmd, cwd=str(ROOT), env=_ST_ENV)
    procs.append(ui_proc)

    # ── Open browser (after short wait for Streamlit to bind) ─
    if not args.no_browser:
        time.sleep(4)
        ui_url = f"http://localhost:{args.ui_port}"
        webbrowser.open(ui_url)
        print(f"[Launcher] ✔ Browser opened → {ui_url}")

    print()
    print(f"[Launcher] ✔ Both servers running. Press Ctrl+C to stop.")
    print()

    # ── Keep-alive loop ───────────────────────────────────────
    try:
        while True:
            time.sleep(3)
            # Warn if a child process dies unexpectedly
            for name, proc in [("FastAPI", api_proc), ("Streamlit", ui_proc)]:
                ret = proc.poll()
                if ret is not None and ret != 0:
                    print(f"\n[Launcher] ⚠  {name} process exited (code {ret}).")
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
