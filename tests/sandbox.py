"""A throwaway copy of LLM Scanner to try things on: sample data, a fake Ollama, its own home folder, no internet.

    .venv/bin/python tests/sandbox.py          # serves http://127.0.0.1:7871 until Ctrl+C, then deletes it all

Stillhunter (.stillhunter/config.json) hunts this copy, never a real install: its probes press buttons, Factory
reset and Uninstall included. The app's files are copied, so an update or an uninstall run here changes only the
copy; internet requests go to a closed port, so nothing is downloaded, and a reset finds no newer release.
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_ui import FakeOllama, model_entry  # noqa: E402
from test_visual import seed_data  # noqa: E402

PORT = int(os.environ.get("LLM_SCANNER_SANDBOX_PORT", 7871))


def _stop(*_):
    raise KeyboardInterrupt  # a plain kill cleans up too


def main():
    signal.signal(signal.SIGTERM, _stop)
    root = Path(tempfile.mkdtemp(prefix="llm-scanner-sandbox-"))
    home = root / "home"
    app_dir = home / "llm-scanner"
    shutil.copytree(HERE.parent, app_dir, ignore=shutil.ignore_patterns(
        ".git", ".venv", "data", "tests", ".stillhunter", "__pycache__", "*.pyc"))
    data, runs, sd = app_dir / "data", home / ".local/share/garak/garak_runs", home / ".local/sd-cpp"
    for d in (data, runs, sd):
        d.mkdir(parents=True)
    seed_data(data, runs, sd)
    (data / "settings.json").write_text('{"tour": "done"}')  # an install in use: no tour over the page

    FakeOllama.models[:] = [model_entry("tiny:latest"), model_entry("hf.co/x/tiny-GGUF:Q4_K_M")]
    ollama = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama)
    threading.Thread(target=ollama.serve_forever, daemon=True).start()
    fake = f"http://127.0.0.1:{ollama.server_port}"
    closed = "http://127.0.0.1:9"  # (the discard port: nothing answers)
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_SCANNER")}
    env.update(HOME=str(home), XDG_DATA_HOME=str(home / ".local/share"), LLM_SCANNER_PORT=str(PORT),
               OLLAMA_URL=fake, LLM_SCANNER_HF_API=fake + "/api", LLM_SCANNER_OLLAMA_WEB=fake, HF_TOKEN="",
               LLM_SCANNER_SD_DIR=str(sd), HTTPS_PROXY=closed, https_proxy=closed, HTTP_PROXY=closed,
               http_proxy=closed, NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
               PYTHONUNBUFFERED="1")
    print(f"LLM Scanner sandbox on http://127.0.0.1:{PORT} (files in {root}). Ctrl+C stops it and deletes them.",
          flush=True)
    try:
        subprocess.run([sys.executable, str(app_dir / "app.py"), "--no-browser"], cwd=app_dir, env=env, check=False)
    except KeyboardInterrupt:
        pass
    finally:
        ollama.shutdown()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
