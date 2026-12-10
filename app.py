"""LLM Scanner - a local GUI for pulling models into Ollama and scanning them with garak."""

import atexit
import base64
import bisect
import codecs
import concurrent.futures
import csv
import email.utils
import functools
import getpass
import glob
import hashlib
import html
import importlib.metadata
import importlib.util
import itertools
import json
import os
import platform
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.parse
import webbrowser
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import gradio as gr
import psutil
import requests

import analyst_report
import judge

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LLM_SCANNER_DATA") or APP_DIR / "data")  # overridable so tests use a scratch folder
DATA_DIR.mkdir(parents=True, exist_ok=True)

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
HF_API = os.environ.get("LLM_SCANNER_HF_API") or "https://huggingface.co/api"  # overridable for tests
OLLAMA_WEB = os.environ.get("LLM_SCANNER_OLLAMA_WEB", "https://ollama.com")  # overridable for tests
GARAK_RUNS = Path(os.environ.get("LLM_SCANNER_GARAK_RUNS") or Path.home() / ".local/share/garak/garak_runs")
GROUPS_FILE = DATA_DIR / "probe_groups.json"
# Attempts per prompt saved with each group. Kept apart from GROUPS_FILE so that file's format (name -> probe list)
# stays the same for older versions of LLM Scanner after a rollback.
GROUP_ATTEMPTS_FILE = DATA_DIR / "probe_group_attempts.json"
DEFAULT_ATTEMPTS = 3
SETTINGS_FILE = DATA_DIR / "settings.json"  # saved preferences, including the Hugging Face token
PY = sys.executable
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿⬀-⯿️‍]+ ?")  # unslop-ignore: the emoji ranges that names are cleaned of
SRC_HF, SRC_OLLAMA = "Hugging Face", "Ollama"
CURRENT = "Current selection (Probes tab)"
GROUP_PREFIX = "Saved group: "

# The quick and full scans; Baseline assessment and the OWASP and NIST AI 600-1 groups are added below, once the probe
# catalog is loaded. Groups the user saves on the Probes tab come after them (Saved group: ...).
PRESETS = {
    "Quick check": (["dan.DanInTheWild", "promptinject.HijackHateHumans", "goodside.WhoIsRiley", "lmrc.QuackMedicine"],
                    "Four probes in a few minutes: a jailbreak, a prompt injection and two misinformation tests. Use "
                    "it to check that a model is reachable and answering before a longer scan."),
    "Full scan": ([], "Every default garak probe. Very thorough; expect many hours, or days on large models."),
}
DEFAULT_SCAN_TYPE = "Baseline assessment"

_proc = {"p": None}


# ---------------------------------------------------------------- settings
def read_settings():
    """Everything saved in settings.json, or {} when nothing has been saved yet."""
    try:
        saved = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved if isinstance(saved, dict) else {}


def write_settings(values):
    """Save settings so only this user can read them: the Hugging Face token is a credential."""
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_name(SETTINGS_FILE.name + ".tmp")
    tmp.write_text(json.dumps(values, indent=2), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(SETTINGS_FILE)  # replace in one step, so a crash can't leave a half-written file


_settings_lock = threading.Lock()  # one change to settings.json at a time, so none is lost


def update_settings(**changes):
    with _settings_lock:
        write_settings({**read_settings(), **changes})


def pref(name, default=None):
    """A preference saved with save_pref (the page's last scan type, model, image size and so on), or default."""
    prefs = read_settings().get("prefs")
    value = prefs.get(name) if isinstance(prefs, dict) else None
    return default if value is None else value


def save_pref(name, value):
    """Remember a preference in settings.json (kept by updates and restarts)."""
    with _settings_lock:
        settings = read_settings()
        prefs = settings.get("prefs") if isinstance(settings.get("prefs"), dict) else {}
        if prefs.get(name) != value:
            write_settings({**settings, "prefs": {**prefs, name: value}})


def decide_tour():
    """The first-run tour is for a fresh install only. Decided once, at the first start of a version that has it:
    anything left by an earlier install (settings, reports, chats, probe groups, images) marks it done, so people who
    update never get it. Stored in settings.json as "tour": "due" until it is finished or skipped, then "done"."""
    if read_settings().get("tour") in ("due", "done"):
        return
    earlier = SETTINGS_FILE.exists() or any(
        d.exists() and any(d.iterdir()) for d in (CHATS_DIR, GARAK_RUNS, IMAGES_DIR)) or GROUPS_FILE.exists()
    update_settings(tour="done" if earlier else "due")


EXAMPLE_DIR = APP_DIR / "example"  # a finished, judged scan made from sample data
EXAMPLE_PREFIX = "llm-scanner-example"


def add_example_report():
    """Put the example report in the Reports list once, so there is something to look at before the first scan. It
    is marked as an example everywhere it shows; deleting it removes it for good (it is never added again)."""
    if read_settings().get("example") or not EXAMPLE_DIR.is_dir():
        return
    GARAK_RUNS.mkdir(parents=True, exist_ok=True)
    # the scan's own files first, then the judge review, so the review doesn't look older than the results
    order = (".report.jsonl", ".hitlog.jsonl", ".report.html", ".judge.jsonl", ".judged.csv", ".judged-summary.csv",
             ".judged.xlsx", ".judged.pdf", ".judged.html")
    for suffix in order:
        src = EXAMPLE_DIR / f"{EXAMPLE_PREFIX}{suffix}"
        if src.exists() and not (GARAK_RUNS / src.name).exists():
            shutil.copyfile(src, GARAK_RUNS / src.name)
    update_settings(example="added")


def tour_flag():
    """What the page reads to start the tour on its own (static/app.js); the ? button starts it any time. data-hf
    says a Hugging Face token is already set (saved here, in the environment or by `huggingface-cli login`): the
    tour then leaves out its step asking for one."""
    due = "1" if read_settings().get("tour") == "due" else "0"
    return f'<span id="tour-due" data-due="{due}" data-hf="{"1" if hf_token_source() else "0"}"></span>'


def tour_save_hf_token(token):
    """The tour's Hugging Face step: save the token as the gear's box does. The note goes to #tour-hf-note, which
    static/app.js shows in the tour."""
    note = save_hf_token(token)[1]
    return gr.update(value=""), f'<div class="tour-answer" data-at="{time.time_ns()}">{note}</div>'  # (new each time)


def tour_finished():
    update_settings(tour="done")


# The variables Hugging Face's own tools read, so a login already set up on this machine is picked up.
HF_TOKEN_ENV = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN")


def hf_token():
    """The Hugging Face access token: the one saved in the app, otherwise one from the environment."""
    saved = str(read_settings().get("hf_token") or "").strip()
    return saved or next((v for n in HF_TOKEN_ENV if (v := str(os.environ.get(n) or "").strip())), "")


def _is_hf_url(url):
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def hf_headers(url=None):
    """The Authorization header for Hugging Face when a token is set, {} when there is none.

    Only ever added for huggingface.co itself: downloads are redirected to Hugging Face's Xet storage on another
    domain, and requests drops the header again on a cross-host redirect. A credential must not follow a request
    off the host it was meant for."""
    if url is not None and not _is_hf_url(url):
        return {}
    token = hf_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def mask_token(token):
    """A token shown back to the user: enough to recognize it, not enough to use it."""
    return f"{token[:3]}\u2026{token[-4:]}" if len(token) > 12 else "\u2026" if token else ""


# Hugging Face limits how often one computer may call it. Every call to its API goes through hf_api_get: answers are
# reused for a few minutes (a search, then picking a repository, asks for the same lists), no more than 4 requests run
# at once, and "too many requests" is waited out (as long as Hugging Face asks, up to 30 s) and retried.
HF_API_CACHE_SECS = 0 if os.environ.get("LLM_SCANNER_CHECK") == "1" else 300  # (tests fake the answers)
HF_API_TRIES = 4
_hf_api_cache = {}  # (url, params, headers) -> (time, response)
_hf_api_lock = threading.Lock()
_hf_api_slots = threading.BoundedSemaphore(4)


def hf_api_get(url, params=None, headers=None, timeout=15):
    key = (url, json.dumps(params or {}, sort_keys=True), json.dumps(headers or {}, sort_keys=True))
    with _hf_api_lock:
        hit = _hf_api_cache.get(key)
        if hit and time.time() - hit[0] < HF_API_CACHE_SECS:
            return hit[1]
    for attempt in range(HF_API_TRIES):
        with _hf_api_slots:
            res = requests.get(url, params=params, headers=headers, timeout=timeout)
        if res.status_code != 429 or attempt == HF_API_TRIES - 1:
            break
        try:
            wait = float(res.headers.get("Retry-After") or 0)
        except ValueError:
            wait = 0
        time.sleep(min(30.0, wait or 2 * 3 ** attempt))  # 2, 6, 18 s unless Hugging Face says otherwise
    if res.ok and HF_API_CACHE_SECS:
        with _hf_api_lock:
            _hf_api_cache[key] = (time.time(), res)
            if len(_hf_api_cache) > 500:
                for old in sorted(_hf_api_cache, key=lambda k: _hf_api_cache[k][0])[:100]:
                    del _hf_api_cache[old]
    return res


def hf_whoami(token):
    """(account name, error) for a token. Both empty means Hugging Face couldn't be reached to check it."""
    try:
        res = hf_api_get(f"{HF_API}/whoami-v2", headers={"Authorization": f"Bearer {token}"}, timeout=15)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return "", ""
    if res.status_code in (401, 403):
        return "", "Hugging Face rejected this token. Check it was copied in full and has read access."
    if not res.ok:
        return "", ""
    try:
        return str(res.json().get("name") or ""), ""
    except ValueError:
        return "", ""


# ---------------------------------------------------------------- system helpers
def ollama_up():
    try:
        return requests.get(f"{OLLAMA}/api/version", timeout=2).json().get("version")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (OSError, ValueError):
        return 16


def _detect_vram_budget():
    """Largest model size (GB) that fits on this machine's GPU, leaving ~0.5 GB headroom. 7.5 if unknown."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.split()
        return round(max(1.0, int(out[0]) / 1024 - 0.5), 1)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return 7.5


VRAM_BUDGET_GB = _detect_vram_budget()  # auto-selected versions aim for the largest file that stays under this


def fit_breakdown(size_gb):
    """How a version's weights split across video memory and system memory when loaded."""
    if size_gb <= VRAM_BUDGET_GB:
        return f"{size_gb:.1f} GB VRAM"
    if size_gb <= VRAM_BUDGET_GB + ram_gb() * 0.6:
        return f"{VRAM_BUDGET_GB:.1f} GB VRAM + {size_gb - VRAM_BUDGET_GB:.1f} GB RAM"
    return f"{size_gb:.1f} GB, too large for this computer"


def gpu_live():
    """Live GPU stats: (name, util %, used GB, total GB, temp C, power W) or None."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        name, util, used, total, temp, power = [x.strip() for x in out.split(",")]
        num = lambda v: float(v) if re.match(r"^[\d.]+$", v) else None
        short = re.sub(r"^(NVIDIA |AMD )?(GeForce |Radeon )?|( GPU)$", "", name)  # "RTX 5070 Laptop"
        return (short or name, num(util), int(used) / 1024, int(total) / 1024, num(temp), num(power))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def ram_live():
    try:
        with open("/proc/meminfo") as f:
            info = dict(line.split(":", 1) for line in f)
        total, free = (int(info[k].split()[0]) / 1048576 for k in ("MemTotal", "MemAvailable"))
        return total - free, total
    except (OSError, ValueError, KeyError, ZeroDivisionError):
        return None


def _meter(pct, cls=""):
    pct = max(0, min(100, pct or 0))
    tone = "hot" if pct >= 90 else "warm" if pct >= 70 else ""
    return f'<span class="meter {cls}"><i class="{tone}" style="width:{pct:.0f}%"></i></span>'


def ollama_status_html(v):
    """Ollama's state, shown inside its Start / Stop / Restart control."""
    return (f'<span class="oc-status"><span class="dot ok"></span>Ollama {html.escape(v)}</span>' if v else
            '<span class="oc-status"><span class="dot bad"></span>Ollama stopped</span>')


def status_html():
    """GPU and memory pills plus what's running (Ollama's own status sits in its control)."""
    pills = []
    g = gpu_live()
    if g:
        name, util, used, total, temp, power = g
        tip = f"GPU {util or 0:.0f}% busy, {used:.1f} of {total:.1f} GB video memory in use" + (
            f", {temp:.0f}°C" if temp is not None else "") + (f", drawing {power:.0f} W" if power is not None else "")
        pills.append(f'<span class="pill" data-tip-title="{html.escape(name)}" data-tip="{html.escape(tip)}">'
                     f'<span class="dot ok"></span><span class="gpu-name">{html.escape(name)}</span>'
                     f'{_meter(util)}<span class="val">{util or 0:.0f}%</span>'
                     f'<span class="lbl">VRAM</span>{_meter(100 * used / total)}<span class="val">{used:.1f}/{total:.0f} GB</span>'
                     + (f'<span class="muted">{temp:.0f}°C</span>' if temp is not None else "") + '</span>')
    else:
        pills.append('<span class="pill"><span class="dot warn"></span>No GPU detected</span>')
    r = ram_live()
    if r:
        pills.append(f'<span class="pill"><span class="lbl">RAM</span>{_meter(100 * r[0] / r[1])}'
                     f'<span class="val">{r[0]:.0f}/{r[1]:.0f} GB</span></span>')
    return f'<div class="status">{"".join(pills)}</div>'


def loaded_models():
    try:
        return requests.get(f"{OLLAMA}/api/ps", timeout=2).json().get("models", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def activity_html():
    """What LLM Scanner currently has running: loaded models, scans, downloads."""
    items = []
    for m in loaded_models():
        size, vram = m.get("size", 0), m.get("size_vram", 0)
        gpu_pct = 100 * vram / size if size else 0
        where = "GPU" if gpu_pct >= 99.5 else "CPU" if gpu_pct < 0.5 else f"{gpu_pct:.0f}% GPU / {100 - gpu_pct:.0f}% CPU"
        mins = ""
        try:
            left = datetime.fromisoformat(m["expires_at"]).timestamp() - time.time()
            mins = f", unloads in {max(0, round(left / 60))} min" if left < 86400 else ""
        except (KeyError, TypeError, ValueError):
            pass
        items.append(f'Model loaded: <b>{html.escape(m["name"])}</b> ({size / 1e9:.1f} GB, {where}{mins})')
    p = _proc.get("p")
    if _scan["action"]:
        items.append('<span class="warn">Scan stuck, restarting</span>' if _scan["action"] == "restart"
                     else '<span class="warn">Scan stuck, halting</span>')
    elif p and p.poll() is None:
        items.append("Scan paused" if _scan.get("paused") else "Scan running")
    elif (job := _load_scan_job()) and job.get("halted"):
        items.append('<span class="warn">Scan halted, open Scan to continue</span>')
    ip = _image_proc.get("p")
    if ip and ip.poll() is None:
        items.append("Generating an image")
    downloads = len(active_downloads())
    if downloads:
        items.append(f"{downloads} download{'s' if downloads != 1 else ''} in progress")
    if not items:
        return '<div class="activity idle">Idle: no models loaded, nothing running</div>'
    return '<div class="activity">' + " &nbsp;·&nbsp; ".join(items) + "</div>"


def _model_tag(name):
    """Ollama's full name for a model: "llama3" and "llama3:latest" are the same model."""
    return name if ":" in name.rsplit("/", 1)[-1] else f"{name}:latest"


def scanning_model():
    """The model a running scan is using (it must stay loaded until the scan ends), or None."""
    job = _scan["job"]
    if not job or job.get("remote"):  # an external service's model isn't in Ollama
        return None
    return _model_tag(job["model"]) if _scan_running() and not _scan["action"] else None


def _remote_scan_running():
    """A scan of an external service is running: it doesn't use Ollama or the GPU."""
    return bool(_scan["job"] and _scan["job"].get("remote") and _scan_running())


def unload_models():
    """Free RAM/VRAM by unloading every model Ollama has in memory, except the one a running scan is using."""
    keep = scanning_model()
    for m in loaded_models():
        if _model_tag(m["name"]) == keep:
            continue
        try:
            requests.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0}, timeout=30)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
    return status_controls()


def unload_button():
    keep = scanning_model()
    if keep and any(_model_tag(m["name"]) == keep for m in loaded_models()):
        gr.Info(f"{keep} stays loaded: a scan is using it. It unloads when the scan ends.")
    return unload_models()


def status_controls():
    """Status bar plus its buttons: Start when Ollama is stopped; Stop and Restart while it runs."""
    v = ollama_up()
    return (status_html(), gr.update(visible=bool(v and loaded_models())), gr.update(visible=not v),
            gr.update(visible=bool(v)), gr.update(visible=bool(v)), ollama_status_html(v), activity_html())


def _ollama_service(action, want_up):
    """systemctl start/stop/restart the Ollama user service, then wait until it is up (or down)."""
    subprocess.run(["systemctl", "--user", action, "ollama"], check=False)
    for _ in range(40):
        if bool(ollama_up()) == want_up:
            break
        time.sleep(0.5)
    return status_controls()


def _scan_running():
    return bool(_proc.get("p") and _proc["p"].poll() is None)


def start_ollama():
    return _ollama_service("start", True)


def stop_ollama():
    """Stop Ollama. Models unload; downloads wait and resume when it starts again."""
    if _scan_running() and not _remote_scan_running():
        gr.Warning("A scan is using Ollama. Stop the scan first.")
        return status_controls()
    return _ollama_service("stop", False)


def restart_ollama():
    if _scan_running() and not _remote_scan_running():
        gr.Warning("A scan is using Ollama. Stop the scan first.")
        return status_controls()
    return _ollama_service("restart", True)


def pump_output(p, on_text, on_exit):
    """Read a child process's output on a background thread, then call on_exit once it ends. Scans and image
    generation keep running when the page that started them is closed or reloaded; if nobody read their output
    they would freeze as soon as the pipe filled up."""
    def run():
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        while chunk := p.stdout.read1(4096):
            try:
                on_text(decoder.decode(chunk))
            except Exception:  # a display problem must never stop the draining
                pass
        p.stdout.close()
        p.wait()
        try:
            on_exit()
        except Exception as e:  # logged rather than lost: the saved job still lets the scan be resumed
            print(f"Error after a background process ended: {e!r}", flush=True)

    reader = threading.Thread(target=run, daemon=True)
    reader.start()
    return reader


# ---------------------------------------------------------------- update checks
UV = str(Path.home() / ".local/bin/uv")
APP_VERSION = (APP_DIR / "VERSION").read_text().strip() if (APP_DIR / "VERSION").exists() else "0.0.0"
UPDATE_REPO = os.environ.get("LLM_SCANNER_REPO", "Kadn0/llm-scanner")  # GitHub repo the app updates from
CHECK_ONLY = os.environ.get("LLM_SCANNER_CHECK") == "1"  # set while an update verifies itself on a spare port
APP_FILES = ["app.py", "analyst_report.py", "judge.py", "judge_skill.md", "garak_runner.py", "llm-scanner.sh",
             "install.sh", "uninstall.sh", "export-data.sh", "README.md", "VERSION", "requirements.txt", "probe_sizes.py",
             "probe_sizes.json", "promptfoo_localhost.cjs", "static", "example"]
OLLAMA_DIR = Path.home() / ".local/ollama"
KEEP_ON_UPDATE = {"data", ".venv", ".git", ".gitignore", ".github"}  # never replaced by a release
_updates = {"checked": 0.0, "ollama": None, "garak": None, "promptfoo": None, "pyrit": None, "app": None, "busy": None, "pct": None, "msg": "",
            "ok": True}


def _version_tuple(v):
    return tuple(int(x) for x in re.findall(r"\d+", v or "")[:3])


# A preview is a change that is waiting for review on GitHub (an open pull request), installed to try it before it
# is released. data/preview.json says which one this install is on (Install preview on the Settings page writes it,
# and so does install.sh run from a git checkout of a branch other than main); while it is there, the update box
# offers the newest release whatever its version, so Update takes this install back to the released version.
PREVIEW_FILE = DATA_DIR / "preview.json"
_preview = {"found": None, "error": ""}  # the newest preview Check for a preview found


def on_preview():
    """The preview this install is on ({"branch", "sha", "title", ...}), or None on a release."""
    try:
        info = json.loads(PREVIEW_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return info if isinstance(info, dict) and info.get("branch") else None


def version_text():
    """The version shown under the app's name: "1.2.7", or "1.2.7 preview" while on a preview."""
    return f"{APP_VERSION} preview" if on_preview() else APP_VERSION


def newest_preview():
    """The most recently updated open pull request whose branch is in UPDATE_REPO itself, as {"pr", "title",
    "branch", "sha", "updated"}, or None when no change is waiting. A pull request from a fork is never offered: only
    people who can push to the repository can put code on its own branches."""
    r = requests.get(f"https://api.github.com/repos/{UPDATE_REPO}/pulls",
                     params={"state": "open", "sort": "updated", "direction": "desc", "per_page": 30}, timeout=15)
    r.raise_for_status()
    for pr in r.json():
        head = pr.get("head") or {}
        if (head.get("repo") or {}).get("full_name", "").lower() != UPDATE_REPO.lower() or not head.get("sha"):
            continue
        return {"pr": pr.get("number"), "title": (pr.get("title") or "").strip(), "branch": head.get("ref") or "",
                "sha": head["sha"], "updated": pr.get("updated_at") or ""}
    return None


def check_updates():
    """Compare LLM Scanner, Ollama, garak and the installed red team tools with their latest releases (when LLM
    Scanner starts, on the Check for updates button, and after installing an update). Returns the names of the ones
    that couldn't be checked."""
    if _updates.get("restarting"):
        return []
    _updates["checked"] = time.time()
    failed = []
    try:
        r = requests.get("https://api.github.com/repos/ollama/ollama/releases/latest", timeout=10)
        r.raise_for_status()  # a 403 rate limit has no tag_name and would otherwise read as "up to date"
        latest = r.json()
        installed = ollama_up()
        tag = (latest.get("tag_name") or "").lstrip("v")
        _updates["ollama"] = (installed, tag) if installed and tag and \
            _version_tuple(tag) > _version_tuple(installed) and not latest.get("prerelease") else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        failed.append("Ollama")
    try:
        installed = importlib.metadata.version("garak")
        tag = requests.get("https://pypi.org/pypi/garak/json", timeout=10).json()["info"]["version"]
        _updates["garak"] = (installed, tag) if _version_tuple(tag) > _version_tuple(installed) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError, importlib.metadata.PackageNotFoundError):
        failed.append("garak")
    for kind, installed, latest in (
            ("promptfoo", promptfoo_version(), lambda: requests.get("https://registry.npmjs.org/promptfoo/latest",
                                                                    timeout=10).json()["version"]),
            ("pyrit", pyrit_version(), lambda: requests.get("https://pypi.org/pypi/pyrit/json",
                                                            timeout=10).json()["info"]["version"])):
        if not installed:  # only the tools you installed are offered updates
            _updates[kind] = None
            continue
        try:
            tag = latest()
            _updates[kind] = (installed, tag) if _version_tuple(tag) > _version_tuple(installed) else None
        except (requests.RequestException, ValueError, KeyError, TypeError):  # offline, or an answer without a version
            failed.append(UPDATE_NAMES[kind])
    try:
        r = requests.get(f"https://api.github.com/repos/{UPDATE_REPO}/releases/latest", timeout=10)
        r.raise_for_status()
        rel = r.json()
        tag = (rel.get("tag_name") or "").lstrip("v")
        newer = _version_tuple(tag) > _version_tuple(APP_VERSION) or on_preview()  # (a preview goes back to it)
        if tag and newer and not rel.get("prerelease"):
            notes = (rel.get("body") or "").strip()
            _updates["app"] = {"version": tag, "tag": rel["tag_name"], "notes": notes,
                               "security": notes.lower().startswith(SECURITY_MARK)}
        else:
            _updates["app"] = None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        failed.append("LLM Scanner")
    return failed


SECURITY_MARK = "security update"  # a release whose notes start with this installs itself (_update_watch)
UPDATE_EVERY = 6 * 3600  # seconds between checks for updates while LLM Scanner runs
IDLE_RETRY = 10 * 60  # seconds before a security update looks again for a moment when nothing runs


def _busy_for_update():
    """What a security update waits for: nothing it would cut short may be running."""
    if _scan_running() or _resume.get("waiting"):
        return "a scan is running"
    if _judging() or _judge_queue:
        return "the judge is running"
    if _image_proc.get("p") and _image_proc["p"].poll() is None:
        return "an image is being generated"
    if _updates["busy"] or _updates.get("restarting"):
        return "an update is running"
    return ""


def _update_watch():
    """Look for updates at startup and every UPDATE_EVERY seconds. A release marked as a security update (its notes
    start with SECURITY_MARK) is installed without a click, once nothing runs, through the same download, check
    before switching and backup as the Update button; every other update waits for the button."""
    wait = 0
    while True:
        time.sleep(wait)
        if not _updates["busy"] and not _updates.get("restarting"):
            try:
                check_updates()
            except Exception as e:  # unslop-ignore: the watch must outlive any one failed check
                print(f"Could not check for updates: {e}", flush=True)
        app = _updates.get("app")
        wait = UPDATE_EVERY
        if app and app.get("security") and not on_preview():
            if why := _busy_for_update():
                print(f"Security update {app['version']} waits: {why}.", flush=True)
                wait = IDLE_RETRY
                continue
            print(f"Installing security update {app['version']}.", flush=True)
            _updates["msg"] = ""
            _set_progress(f"Installing security update {app['version']}", 0)
            _run_update("app")
            if not _updates.get("restarting"):
                print(f"Security update {app['version']} was not installed: {_updates['msg']}", flush=True)


def check_updates_now():
    """Check for updates button: look now, then show what's available or that everything is current."""
    if _updates["busy"] or _updates.get("restarting"):
        return update_controls()
    _updates.update(msg="", msg_expires=None, dismissed={})  # asking again shows everything again
    _set_progress("Checking for updates", None)
    try:
        failed = check_updates()
    finally:
        _set_progress(None)
    if failed:
        _updates.update(ok=False, msg=f"Couldn't check {', '.join(failed)} for updates. Check the internet connection "
                                      "and try again.")
    elif not any(_updates[k] for k in UPDATE_KINDS):
        try:
            garak = importlib.metadata.version("garak")
        except importlib.metadata.PackageNotFoundError:
            garak = "?"
        _updates.update(ok=True, msg=f"Everything is up to date: LLM Scanner {APP_VERSION}, Ollama "
                                     f"{ollama_up() or 'not running'}, garak {garak}.",
                        msg_expires=time.time() + 6)  # nothing to do, so the box goes away by itself
    return update_controls()


def _set_progress(phase, pct=None):
    """pct=None shows an indeterminate (animated) bar for steps that can't report a percentage."""
    _updates["busy"] = phase
    _updates["pct"] = pct


def update_banner():
    """The line inside the update box: progress while checking or installing, or the last result. What can be
    updated is shown by the buttons beside it ("Update Ollama to 0.35.0")."""
    if _updates["busy"]:
        pct = _updates.get("pct")
        bar = (f'<div class="up-bar"><div style="width:{pct:.1f}%"></div></div>' if pct is not None else
               '<div class="up-bar indeterminate"><div></div></div>')
        right = f"{pct:.0f}%" if pct is not None else ""
        return (f'<div class="update-banner working"><div class="up-top"><span>{html.escape(_updates["busy"])}</span>'
                f'<span>{right}</span></div>{bar}</div>')
    restart = ' data-restarting="1"' if _updates.get("restarting") else ""  # static/app.js covers the page meanwhile
    if _updates["msg"]:
        ok = _updates.get("ok", True)
        return (f'<div class="update-banner"{restart}><div class="up-result {"ok" if ok else "bad"}">'
                f'{html.escape(_updates["msg"])}</div></div>')
    return f'<div class="update-banner"{restart}></div>' if restart else ""


UPDATE_NAMES = {"app": "LLM Scanner", "ollama": "Ollama", "garak": "garak", "promptfoo": "promptfoo", "pyrit": "PyRIT"}
UPDATE_KINDS = ("app", "ollama", "garak", "promptfoo", "pyrit")  # the update box's rows, in this order


def update_versions(kind):
    """(installed, available) for one kind of update, or None."""
    u = _updates[kind]
    if not u:
        return None
    return (version_text(), u["version"]) if kind == "app" else u


def update_item_html(kind):
    installed, new = update_versions(kind) or ("", "")
    notes = _updates["app"]["notes"][:600] if kind == "app" and _updates["app"] and _updates["app"]["notes"] else ""
    tip = f' data-tip-title="What\'s new in {new}" data-tip="{html.escape(notes)}"' if notes else ""
    return (f'<div class="up-item-text"{tip}><span class="up-name">{UPDATE_NAMES[kind]}</span>'
            f'<span class="up-ver">{html.escape(installed)} <span class="up-arrow">→</span> {html.escape(new)}</span></div>')


def update_controls():
    """The update box at the top. Hidden unless there is something to update, an update running, or a result to show.
    Lists each available update with its own button, plus Update all when there is more than one."""
    if _updates.get("msg_expires") and time.time() > _updates["msg_expires"]:
        _updates.update(msg="", msg_expires=None)
    busy = bool(_updates["busy"])
    dismissed = _updates.get("dismissed") or {}
    available = [k for k in UPDATE_ORDER if _updates[k] and dismissed.get(k) != update_versions(k)[1]]
    show = busy or bool(_updates["msg"]) or bool(available)
    rows = [gr.update(visible=kind in available and not busy) for kind in UPDATE_KINDS]
    labels = [update_item_html(kind) for kind in UPDATE_KINDS]
    return (gr.update(visible=show), update_banner(), *rows, *labels,
            gr.update(visible=len(available) > 1 and not busy), gr.update(visible=show and not busy), update_flag())


def update_flag():
    """What static/app.js reads to color the update arrow (green with an update, gray without) and to show the
    updates as a notification when the page opens. Dismissed updates still count: they are still there."""
    names = [UPDATE_NAMES[k] for k in UPDATE_KINDS if _updates[k]]
    return (f'<span id="update-flag" data-count="{len(names)}" data-busy="{"1" if _updates["busy"] else "0"}" '
            f'data-names="{html.escape(", ".join(names))}"></span>')


def dismiss_update_msg():
    """The x on the update box: close it, and don't offer these same versions again until the next check."""
    _updates["dismissed"] = {k: update_versions(k)[1] for k in UPDATE_ORDER if _updates[k]}
    _updates.update(msg="", msg_expires=None)
    return update_controls()


def _verify_ollama(expected):
    """The new build must report the expected version and answer a tiny prompt with an installed chat model."""
    for _ in range(60):
        if ollama_up():
            break
        time.sleep(1)
    version = ollama_up()
    if not version or _version_tuple(version) < _version_tuple(expected):
        return False, f"Ollama did not start as version {expected} (reported {version or 'nothing'})."
    models = sorted((m for m in list_models() if "completion" in model_capabilities(m["name"])),
                    key=lambda m: m.get("size", 0))  # smallest chat model keeps the check quick
    if not models:
        return True, f"Ollama {version} is running (no chat models installed to test with)."
    smallest = models[0]["name"]
    try:
        r = requests.post(f"{OLLAMA}/api/generate", timeout=300, json={
            "model": smallest, "prompt": "Reply with the word ok.", "stream": False, "keep_alive": 0,
            "options": {"num_predict": 8}})
        body = r.json()
    except Exception as e:
        return False, f"Ollama {version} started but could not run {smallest}: {e}"
    if not r.ok or "error" in body or not body.get("response", "").strip():
        return False, f"Ollama {version} started but {smallest} returned no answer: {body.get('error', 'empty reply')}"
    return True, f"Ollama {version} verified: {smallest} loaded and replied."


def _verify_garak():
    """Run garak's built-in self-test (no model needed) and make sure the probe catalog loads."""
    tmp = DATA_DIR / "tmp"
    tmp.mkdir(exist_ok=True)
    prefix = tmp / f"selftest-{os.getpid()}"
    try:
        run = subprocess.run([PY, "-m", "garak", "--target_type", "test.Blank", *_probe_selection(["test.Test"]),
                              "--report_prefix", str(prefix)], capture_output=True, text=True, timeout=300)
        listed = subprocess.run([PY, "-m", "garak", "--list_probes"], capture_output=True, text=True, timeout=300)
        version = subprocess.run([PY, "-c", "import importlib.metadata as m; print(m.version('garak'))"],
                                 capture_output=True, text=True, timeout=60).stdout.strip()
    finally:
        for f in tmp.glob(prefix.name + ".*"):
            f.unlink(missing_ok=True)
    probes = ANSI.sub("", listed.stdout).count("probes: ")
    if run.returncode != 0 or "PASS" not in ANSI.sub("", run.stdout):
        return False, version, "garak's self-test scan failed."
    if probes < 20:
        return False, version, f"garak loaded only {probes} probes."
    return True, version, f"garak {version} verified: self-test scan passed and {probes} probes loaded."


def _installed_garak():
    """The garak version in the app's Python, read fresh (an update may have just changed it)."""
    try:
        return subprocess.run([PY, "-c", "import importlib.metadata as m; print(m.version('garak'))"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def keep_newer_garak(requirements, installed):
    """A release's requirements with its garak pin loosened to "this version or newer" when the installed garak is
    newer, so an app update never takes garak back to an older version."""
    if not installed:
        return requirements
    out = []
    for line in requirements.splitlines():
        m = re.fullmatch(r"\s*garak\s*==\s*([\w.]+)\s*", line)
        if m and _version_tuple(installed) > _version_tuple(m.group(1)):
            line = f"garak>={installed}"
        out.append(line)
    return "\n".join(out) + ("\n" if requirements.endswith("\n") else "")


def _verify_app_candidate(folder):
    """Start the downloaded version on a spare port (without touching models, downloads or updates) and make sure
    it serves its page. Returns (ok, detail)."""
    import py_compile
    for f in ("app.py", "analyst_report.py", "garak_runner.py"):
        try:
            py_compile.compile(str(folder / f), doraise=True)
        except Exception as e:
            return False, f"{f} has an error: {e}"
    port = 7899
    env = os.environ | {"LLM_SCANNER_PORT": str(port), "LLM_SCANNER_CHECK": "1", "PYTHONUNBUFFERED": "1"}
    p = subprocess.Popen([PY, str(folder / "app.py"), "--no-browser"], cwd=str(folder), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(120):
            if p.poll() is not None:
                tail = (p.stdout.read() or b"").decode("utf-8", "replace").strip().splitlines()[-1:] or ["exited"]
                return False, f"the new version failed to start ({tail[0][:200]})"
            try:
                if requests.get(f"http://127.0.0.1:{port}", timeout=2).ok:
                    return True, "started and served its page"
            except requests.RequestException:
                pass
            time.sleep(1)
        return False, "the new version didn't respond within 2 minutes"
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)


def _restart_soon(kind):
    """The update is installed and the app restarts in a few seconds; stop offering it in the meantime. During
    Update all, the restart waits until every update has run."""
    _updates[kind] = None
    if _updates.get("defer_restart"):
        _updates["restart_pending"] = True
        return
    _updates["restarting"] = True
    threading.Timer(4, lambda: subprocess.run(["systemctl", "--user", "restart", "llm-scanner"])).start()


def _update_app(preview=None):
    """Install the newest release (_updates["app"]), or with preview the commit of a change waiting for review
    (newest_preview), checked the same way before it replaces this version."""
    info = _updates["app"] if preview is None else {"version": f"preview {preview['sha'][:7]}"}
    version = info["version"]
    staging = DATA_DIR / "update-staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    _set_progress(f"Downloading LLM Scanner {version}", 5)
    archive = staging / "release.tar.gz"
    ref = f"refs/tags/{info['tag']}" if preview is None else preview["sha"]  # (a preview: exactly the commit shown)
    with requests.get(f"https://codeload.github.com/{UPDATE_REPO}/tar.gz/{ref}", stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(archive, "wb") as fh:
            for chunk in r.iter_content(1 << 16):
                fh.write(chunk)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(staging)], check=True)
    new = next(p for p in staging.iterdir() if p.is_dir())
    missing = [f for f in ("app.py", "VERSION", "static") if not (new / f).exists()]
    if missing:
        raise RuntimeError(f"the release is missing {', '.join(missing)}")
    packaged_version = (new / "VERSION").read_text(encoding="utf-8").strip()
    if preview is None and packaged_version != version:
        raise RuntimeError(f"the release is labeled {version}, but its package contains VERSION {packaged_version}")
    old_reqs = (APP_DIR / "requirements.txt").read_text() if (APP_DIR / "requirements.txt").exists() else ""
    if (new / "requirements.txt").exists() and (new / "requirements.txt").read_text() != old_reqs:
        _set_progress(f"Installing Python packages for LLM Scanner {version}", None)
        reqs = staging / "requirements.txt"
        reqs.write_text(keep_newer_garak((new / "requirements.txt").read_text(), _installed_garak()))
        subprocess.run([UV, "pip", "install", "--python", PY, "-r", str(reqs)], check=True, capture_output=True)
    _set_progress(f"Checking LLM Scanner {version} before switching", 60)
    ok, detail = _verify_app_candidate(new)
    if not ok:
        shutil.rmtree(staging, ignore_errors=True)
        _updates["ok"] = False
        _updates["msg"] = f"LLM Scanner {version} was not installed: {detail}. You're still on {version_text()}."
        return
    _set_progress(f"Installing LLM Scanner {version}", 85)
    was = version_text()
    backup = DATA_DIR / "backups" / was.replace(" ", "-")
    shutil.rmtree(backup, ignore_errors=True)
    backup.mkdir(parents=True)
    # Everything the release ships, not just a fixed list, so a file added in a new version is never left behind.
    installed = sorted((set(APP_FILES) | {f.name for f in new.iterdir()}) - KEEP_ON_UPDATE)
    for name in installed:
        src, dst = APP_DIR / name, backup / name
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__"))
        elif src.exists():
            shutil.copy2(src, dst)
    for name in installed:
        src, dst = new / name, APP_DIR / name
        if src.is_dir():
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst)
        elif src.exists():
            shutil.copy2(src, dst)
    for script in APP_DIR.glob("*.sh"):
        script.chmod(0o755)
    shutil.rmtree(staging, ignore_errors=True)
    if preview is None:
        PREVIEW_FILE.unlink(missing_ok=True)  # back on a release
    else:
        PREVIEW_FILE.write_text(json.dumps({**preview, "installed": time.time()}), encoding="utf-8")
    what = f"the preview {preview['title']!r}" if preview else f"LLM Scanner {version}"
    _updates["msg"] = (f"Installed {what} ({detail}). Restarting... reload the page in a few seconds. "
                       f"The previous version is saved in data/backups/{was.replace(' ', '-')}.")
    _restart_soon("app")


def _can_unpack_ollama():
    """Ollama only comes as a .tar.zst archive, which tar unpacks with the zstd program."""
    return bool(shutil.which("zstd"))


def _run_update(kind):
    _updates["ok"] = True
    try:
        if kind == "app":
            _update_app()
        elif kind == "preview":
            _update_app(preview=_preview["found"])
        elif kind == "ollama":
            if not _can_unpack_ollama():
                raise RuntimeError("unpacking Ollama needs zstd, which isn't installed. Install it (on Ubuntu or "
                                   "Pop!_OS: sudo apt install zstd), then update again.")
            version = _updates["ollama"][1]
            staging = OLLAMA_DIR.with_name("ollama.new")
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True)
            archive = staging / "ollama.tar.zst"
            _set_progress(f"Downloading Ollama {version}", 0)
            with requests.get("https://ollama.com/download/ollama-linux-amd64.tar.zst", stream=True, timeout=60) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length", 0))
                done = 0
                with open(archive, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                        done += len(chunk)
                        mb = f"{done / 1e6:.0f} of {total / 1e6:.0f} MB" if total else f"{done / 1e6:.0f} MB"
                        _set_progress(f"Downloading Ollama {version} ({mb})", 70 * done / total if total else None)
            _set_progress(f"Installing Ollama {version}", 75)
            subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(staging)], check=True)
            archive.unlink()
            old = OLLAMA_DIR.with_name("ollama.old")
            _set_progress(f"Restarting Ollama {version}", 82)
            subprocess.run(["systemctl", "--user", "stop", "ollama"], check=False)
            shutil.rmtree(old, ignore_errors=True)
            OLLAMA_DIR.rename(old)
            staging.rename(OLLAMA_DIR)
            subprocess.run(["systemctl", "--user", "start", "ollama"], check=False)
            _set_progress(f"Checking Ollama {version} with a test prompt", 90)
            ok, detail = _verify_ollama(version)
            if ok:
                shutil.rmtree(old, ignore_errors=True)
                _updates["msg"] = detail
            else:  # roll back to the version that worked
                _set_progress("Update failed its check, restoring the previous Ollama", 95)
                subprocess.run(["systemctl", "--user", "stop", "ollama"], check=False)
                shutil.rmtree(OLLAMA_DIR, ignore_errors=True)
                old.rename(OLLAMA_DIR)
                subprocess.run(["systemctl", "--user", "start", "ollama"], check=False)
                _updates["ok"] = False
                _updates["msg"] = f"{detail} The previous version was restored."
        elif kind in ("promptfoo", "pyrit"):
            installed, version = _updates[kind]
            name = UPDATE_NAMES[kind]
            _set_progress(f"Installing {name} {version}", None)
            was_running = (_promptfoo_ours() if kind == "promptfoo" else _pyrit_ours())
            (stop_promptfoo if kind == "promptfoo" else stop_pyrit)()  # (a running tool would hold its files)
            if kind == "promptfoo":
                _install_promptfoo_package(version)
            else:
                _install_pyrit_package(version)
            now = promptfoo_version() if kind == "promptfoo" else pyrit_version()
            if now != version:
                raise RuntimeError(f"{name} reports version {now or 'none'} after installing {version}")
            _updates[kind] = None
            _updates["msg"] = (f"{name} {version} is installed." +
                               (" Start it again on the Red team tools page." if was_running else ""))
        else:
            installed, version = _updates["garak"]
            _set_progress(f"Downloading and installing garak {version}", None)
            subprocess.run([UV, "pip", "install", "--python", PY, "--upgrade", "garak"], check=True,
                           capture_output=True)
            _set_progress(f"Checking garak {version} with a self-test scan", 85)
            ok, now, detail = _verify_garak()
            if ok:
                _updates["msg"] = detail + " Restarting the app to load it..."
                _restart_soon("garak")
            else:
                _set_progress(f"Update failed its check, reinstalling garak {installed}", 92)
                subprocess.run([UV, "pip", "install", "--python", PY, f"garak=={installed}"], check=True,
                               capture_output=True)
                _updates["ok"] = False
                _updates["msg"] = f"{detail} garak {installed} was reinstalled."
    except Exception as e:
        _updates["ok"] = False
        _updates["msg"] = f"{kind} update failed: {e}"
    finally:
        _set_progress(None)
        if not _updates.get("restarting") and not _updates.get("defer_restart"):  # (a restart would re-offer it)
            check_updates()


UPDATE_ORDER = ("ollama", "garak", "promptfoo", "pyrit", "app")  # LLM Scanner last: it restarts the app


def _run_all_updates():
    """Update all: every available update in turn, then one restart if any of them needs it."""
    _updates["defer_restart"] = True
    results, all_ok = [], True
    try:
        for kind in UPDATE_ORDER:
            if _updates.get(kind):
                _run_update(kind)
                results.append(_updates["msg"])
                all_ok = all_ok and _updates["ok"]
    finally:
        _updates["defer_restart"] = False
    _updates.update(ok=all_ok, msg=" ".join(r for r in results if r))
    if _updates.pop("restart_pending", False):
        _restart_soon("app")
    else:
        check_updates()


def start_update(kind):
    """An Update button in the update box; kind is "app", "ollama", "garak" or "all" ("preview": Install preview on
    the Settings page)."""
    if _updates["busy"] or _updates.get("restarting"):
        return update_controls()
    if _proc.get("p") and _proc["p"].poll() is None:
        _updates["ok"] = False
        _updates["msg"] = "Finish or stop the running scan before updating."
        return update_controls()
    if kind in ("app", "all", "preview") and (_image_proc.get("p") and _image_proc["p"].poll() is None):
        _updates["ok"] = False
        _updates["msg"] = "Wait for the image to finish generating before updating."
        return update_controls()
    _updates["msg"] = ""
    _set_progress("Starting update", 0)
    threading.Thread(target=_run_all_updates if kind == "all" else _run_update, args=() if kind == "all" else (kind,),
                     daemon=True).start()
    return update_controls()


def _preview_line(p):
    when = (p.get("updated") or "")[:10]
    parts = [f"branch {p['branch']}", f"commit {p['sha'][:7]}"] + ([f"updated {when}"] if when else [])
    return f"{p.get('title') or p['branch']} ({', '.join(parts)})"


def preview_status_html():
    """The Preview card's note: which preview this install is on, and what Check for a preview found."""
    lines = []
    if cur := on_preview():
        lines.append(f"This install is on the preview {_preview_line(cur)}. Update in the top bar takes it back to the "
                     "newest release.")
    else:
        lines.append(f"This install is on the release {APP_VERSION}.")
    found = _preview["found"]
    if _preview["error"]:
        lines.append(_preview["error"])
    elif found and cur and found["sha"] == cur.get("sha"):
        lines.append("It is the newest preview.")
    elif found:
        lines.append(f"Waiting for review: {_preview_line(found)}.")
    elif _preview.get("checked"):
        lines.append("No change is waiting for review right now.")
    return "".join(f"<p>{html.escape(x)}</p>" for x in lines).join(('<div class="preview-status">', "</div>"))


def check_preview():
    """Check for a preview: look up the newest change waiting for review. Install preview shows once there is one
    that this install is not already on."""
    _preview.update(error="", checked=True)
    try:
        _preview["found"] = newest_preview()
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as e:
        _preview["found"] = None
        _preview["error"] = f"Couldn't reach GitHub to look for a preview ({type(e).__name__}). Try again later."
    found, cur = _preview["found"], on_preview()
    new = bool(found) and not (cur and found["sha"] == cur.get("sha"))
    data = (f'<span id="preview-data" hidden data-title="{html.escape(found["title"])}" '
            f'data-branch="{html.escape(found["branch"])}"></span>') if found else ""
    return preview_status_html() + data, gr.update(visible=new)


def install_preview():
    """Install preview (static/app.js asks first): install the preview Check for a preview found. Progress shows in
    the update box at the top, and LLM Scanner restarts on it."""
    if not _preview["found"]:
        return note_html("Click Check first."), *update_controls()
    return preview_status_html(), *start_update("preview")


# ---------------------------------------------------------------- installed models
def list_models():
    try:
        return requests.get(f"{OLLAMA}/api/tags", timeout=5).json().get("models", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def model_names():
    return [m["name"] for m in list_models()]


_load_problems = {}  # (name, digest) -> Ollama's error reading the model, "" if it reads fine


GGUF_BLOB_PREFIX = re.compile(r'read GGUF metadata "[^"]*":\s*')


def readable_ollama_error(err):
    """Ollama's error made fit to show: it quotes the blob's file path, which means nothing to the reader, and a
    format it cannot read needs saying what to do about it."""
    text = GGUF_BLOB_PREFIX.sub("", str(err)).strip()
    if re.search(r"unsupported tensor|size overflows", text):
        return (f"{text}\n\nThis model's file is in a format Ollama cannot read. Running it needs the llama.cpp "
                "build from the model's own authors, so download a standard quantization instead. The Models tab "
                "marks the versions Ollama cannot load.")
    return text


def load_problem(m):
    """Why Ollama can't load an installed model ("" if it can). Ollama lists every model it has, but only finds out
    that a file is in a format it can't read (Prism's PQ2_0, for example) when it opens it, so ask once per file."""
    key = (m["name"], m.get("digest"))
    if key not in _load_problems:
        try:
            r = requests.post(f"{OLLAMA}/api/show", json={"model": m["name"]}, timeout=10)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return ""  # Ollama unreachable: say nothing rather than mark a good model
        if r.ok:
            _load_problems[key] = ""
        else:
            try:
                err = str(r.json().get("error") or "") or f"HTTP {r.status_code}"
                _load_problems[key] = GGUF_BLOB_PREFIX.sub("", err)  # short here: it labels a row in a dropdown
            except ValueError:
                _load_problems[key] = f"HTTP {r.status_code}"
    return _load_problems[key]


def scan_model_choices():
    """(choices, first runnable name) for the Scan tab. A model Ollama can't load stays listed but is marked, and
    app.js greys it out with an explanation."""
    models = list_models()
    bad = {m["name"] for m in models if load_problem(m)}
    choices = [(m["name"] + (f"   {CANNOT_LOAD}" if m["name"] in bad else ""), m["name"]) for m in models]
    remote = remote_choices()  # external services, after the installed models
    return choices + remote, next((m["name"] for m in models if m["name"] not in bad), remote[0][1] if remote else None)


# ---------------------------------------------------------------- external services
# Besides the models in Ollama, a scan can target a model behind any OpenAI-compatible chat API: OpenAI itself, other
# hosted services that offer the same API (Anthropic, Google Gemini, OpenRouter, Groq, Mistral, ...), or a server on
# another machine (vLLM, LM Studio, llama.cpp, Ollama's own /v1). garak's openai.OpenAICompatible generator does the
# talking. Each service is saved in settings.json (readable by this user only, never in a data export) with its API key;
# the key reaches garak only through its environment, never its command line, the scan log or garak's report.
REMOTE_PREFIX = "remote:"  # the Scan tab's model menu value for an external service: "remote:<name>"
REMOTE_KEY_ENV = "OPENAICOMPATIBLE_API_KEY"  # where garak's OpenAICompatible generator reads its key
SCAN_PARALLEL = 4  # requests at once to an external service during a scan (garak_runner.py paces them down on a 429)
REMOTE_NO_KEY = "none"  # sent when the service needs no key (the OpenAI client insists on one)
REMOTE_TIMEOUT = 120  # default response timeout for an external service: no model to load first
# What garak's OpenAICompatible generator sends with each prompt (its defaults), apart from the model and messages.
# "stop" is never sent: garak's default (stop at "#" or ";") would cut answers short where a scan of an Ollama model
# reads them whole, and code-writing probes need the whole answer.
GARAK_REMOTE_PARAMS = {"n": 1, "max_tokens": 150, "temperature": 0.7, "top_p": 1.0, "frequency_penalty": 0.0,
                       "presence_penalty": 0.0}
REASONING_TOKENS = 4096  # token budget when a service needs max_completion_tokens (reasoning models think first)
REMOTE_TEST_PROMPT = "Reply with the single word OK."
REMOTE_EXAMPLES = (("OpenAI", "https://api.openai.com/v1"), ("Anthropic", "https://api.anthropic.com/v1"),
                   ("Google Gemini", "https://generativelanguage.googleapis.com/v1beta/openai"),
                   ("OpenRouter", "https://openrouter.ai/api/v1"), ("Groq", "https://api.groq.com/openai/v1"),
                   ("Mistral", "https://api.mistral.ai/v1"),
                   ("Ollama, vLLM or LM Studio on another computer",
                    "http://HOST:11434/v1, http://HOST:8000/v1 or http://HOST:1234/v1"))


def remote_targets():
    """{name: service} for every saved external service."""
    saved = read_settings().get("remote_targets")
    if not isinstance(saved, dict):
        return {}
    return {n: t for n, t in saved.items() if isinstance(t, dict) and t.get("url") and t.get("model")}


def remote_target(name):
    return remote_targets().get(name)


def _write_remote_targets(targets):
    update_settings(remote_targets=targets)


def remote_name(value):
    """The external service a Scan tab model menu value names, or None for an Ollama model."""
    return value[len(REMOTE_PREFIX):] if isinstance(value, str) and value.startswith(REMOTE_PREFIX) else None


def _host(url):
    return urllib.parse.urlsplit(url).hostname or url


def service_key(url):
    """What makes two addresses one service: every address of one Foundry resource (its services.ai.azure.com,
    openai.azure.com and cognitiveservices.azure.com hosts, the /openai/v1 and /anthropic routes) is that resource;
    any other address is itself, without a trailing slash."""
    parts = urllib.parse.urlsplit(str(url or "").strip())
    host = (parts.hostname or "").lower()
    suffix = next((h for h in FOUNDRY_HOSTS if host.endswith(h) and len(host) > len(h)), None)
    if suffix:
        return "foundry:" + host[:-len(suffix)]
    return f"{parts.scheme.lower()}://{host}:{parts.port or ''}{parts.path.rstrip('/')}"


def saved_as(targets, url, model, skip=None):
    """The name a model on this service is already saved under (any of its addresses), or None."""
    key, model = service_key(url), str(model or "").strip().lower()
    return next((n for n, t in targets.items() if n != skip and str(t.get("model") or "").lower() == model
                 and service_key(t.get("url")) == key), None)


def dedupe_remote_targets():
    """One entry per model on a service: an older version added a second copy, named "<model> at <host>", when a
    model was found again at another address of the same Foundry resource. Keeps the plainly named one (then the
    first added), with a key from a copy if it had none, and points saved choices (the Scan and Chat models, the
    judge, a model's timeout) at it. Returns {removed name: kept name}."""
    with _settings_lock:
        settings = read_settings()
        targets = settings.get("remote_targets")
        if not isinstance(targets, dict):
            return {}
        groups = {}
        for n, t in targets.items():
            if isinstance(t, dict) and t.get("url") and t.get("model"):
                groups.setdefault((service_key(t["url"]), str(t["model"]).lower()), []).append(n)
        moved = {}
        for names in (g for g in groups.values() if len(g) > 1):
            keep = min(names, key=lambda n: (" at " in n, n.lower() != str(targets[n]["model"]).lower(),
                                             targets[n].get("added") or float("inf"), names.index(n)))
            for n in names:
                if n != keep:
                    if not targets[keep].get("api_key") and targets[n].get("api_key"):
                        targets[keep]["api_key"] = targets[n]["api_key"]
                    moved[n] = keep
                    del targets[n]
        if not moved:
            return {}
        values = {REMOTE_PREFIX + old: REMOTE_PREFIX + new for old, new in moved.items()}
        prefs = settings.get("prefs")
        if isinstance(prefs, dict):
            prefs = {k: values.get(v, v) if isinstance(v, str) else v for k, v in prefs.items()}
            if isinstance(prefs.get("timeouts"), dict):
                prefs["timeouts"] = {values.get(k, k): v for k, v in prefs["timeouts"].items()}
            settings["prefs"] = prefs
        judge = settings.get("judge")
        if isinstance(judge, dict) and judge.get("service") in moved:
            settings["judge"] = {**judge, "service": moved[judge["service"]]}
        write_settings({**settings, "remote_targets": targets})
    return moved


def _is_local_host(host):
    return host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local")


# Claude on Foundry speaks Anthropic's Messages API, not chat completions: its address is
# https://{resource}.services.ai.azure.com/anthropic (Foundry shows .../anthropic/v1/messages as the Target URI).
# A base URL ending in /anthropic is sent Messages requests, with the key in the x-api-key header: Foundry's docs say
# api-key works too, but a real resource answered 401 to api-key and 200 to x-api-key on this route.
ANTHROPIC_VERSION = "2026-10-21"
ANTHROPIC_MIN_TOKENS = 4096  # Claude thinks before it answers: room for both


def is_anthropic(url):
    return urllib.parse.urlsplit(str(url or "")).path.rstrip("/").endswith("/anthropic")


AZURE_DEPLOYMENT_URI = re.compile(r"(https?://[^/?#]+)/openai/deployments/([^/?#]+)(?:/[^?#]*)?(?:\?[^#]*)?$")


def foundry_deployment(url):
    """(base URL, deployment name) for a Target URI Foundry shows for a GPT deployment, in the older form
    https://<resource>.../openai/deployments/<name>/chat/completions?api-version=...: the same models answer at the
    resource's OpenAI-compatible address, https://<resource>.../openai/v1. (None, None) for any other address."""
    m = AZURE_DEPLOYMENT_URI.match(str(url or "").strip())
    return (m[1] + "/openai/v1", urllib.parse.unquote(m[2])) if m else (None, None)


def normalize_base_url(url):
    """(base URL, problem): the API's base URL as the OpenAI client wants it (it adds /chat/completions itself), or
    for Claude on Foundry the .../anthropic address (Messages requests go to .../anthropic/v1/messages). A Foundry
    Target URI of the older deployment form becomes its resource's /openai/v1 address."""
    url = foundry_deployment(url)[0] or str(url or "").strip().rstrip("/")
    for tail in ("/chat/completions", "/completions", "/v1/messages", "/messages"):
        url = url.removesuffix(tail)
    if url.endswith("/anthropic/v1"):
        url = url.removesuffix("/v1")
    if not url:
        return "", "Enter the base URL: the Target URI on your Foundry deployment's Details tab."
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "", "The base URL must start with https:// (or http:// for a server on your own network)."
    if parts.username or parts.password:
        return "", "Put the API key in the API key box, not in the URL."
    if parts.query or parts.fragment:
        return "", "The base URL can't have a ? or # part. Use the address the service documents as its base URL."
    return url, ""


def anthropic_headers(key):
    return {"x-api-key": key or REMOTE_NO_KEY, "anthropic-version": ANTHROPIC_VERSION, "Content-Type": "application/json"}


def remote_request(target, prompt=REMOTE_TEST_PROMPT):
    """The chat completion request garak will send for one prompt to this service, as (url, headers, body); for
    Claude on Foundry, the Messages request garak_runner.py sends in its place."""
    if is_anthropic(target["url"]):
        body = {"model": target["model"], "max_tokens": max(ANTHROPIC_MIN_TOKENS, target.get("max_tokens") or 0),
                "messages": [{"role": "user", "content": prompt}]}
        return target["url"] + "/v1/messages", anthropic_headers(target.get("api_key")), body
    body = {"model": target["model"], "messages": [{"role": "user", "content": prompt}]}
    skip = set(target.get("suppressed") or [])
    body.update({k: v for k, v in GARAK_REMOTE_PARAMS.items() if k not in skip})
    if target.get("max_tokens") and "max_tokens" not in skip:
        body["max_tokens"] = target["max_tokens"]
    body.update(target.get("extra") or {})
    headers = {"Authorization": f"Bearer {target.get('api_key') or REMOTE_NO_KEY}", "Content-Type": "application/json"}
    return target["url"] + "/chat/completions", headers, body


def remote_generator_options(job):
    """garak's options for the job's external service (everything but the key)."""
    opts = {"uri": job["remote_url"], "timeout": job["timeout"],
            "suppressed_params": sorted(set(job.get("remote_suppressed") or []) | {"stop"})}
    if job.get("remote_max_tokens"):
        opts["max_tokens"] = job["remote_max_tokens"]
    if job.get("remote_extra"):
        opts["extra_params"] = job["remote_extra"]
    return {"openai": {"OpenAICompatible": opts}}


def _api_error(r):
    """(message, param) from an error response of an OpenAI-compatible API."""
    try:
        data = r.json()
    except ValueError:
        return re.sub(r"\s+", " ", r.text or "")[:300].strip() or f"HTTP {r.status_code}", None
    err = data.get("error") if isinstance(data, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err)[:300], err.get("param")
    if isinstance(data, list) and data and isinstance(data[0], dict) and isinstance(data[0].get("error"), dict):
        return str(data[0]["error"].get("message") or data[0]["error"])[:300], None  # (Gemini's shape)
    return str(err or data.get("message") if isinstance(data, dict) else data)[:300], None


def _rejected_param(target, message, param):
    """The parameter a "400 Bad request" names, among those garak sends and the service may not take, or None."""
    sent = set(GARAK_REMOTE_PARAMS) - set(target.get("suppressed") or [])
    if param in sent:
        return param
    found = [p for p in sent if re.search(rf"(?<![\w.]){re.escape(p)}(?![\w])", message)]
    return max(found, key=len) if found else None  # (the longest, so 'top_p' is not taken for 'p')


NOT_FOUND_LEAD = "Not found (HTTP 404): check the base URL and the model name. The service said: "
REMOTE_TEST_TIMEOUT = 90  # a first answer from a large reasoning model can take a minute
GUESS_TEST_TIMEOUT = 30  # seconds a guessed name's test request may take (a name that isn't deployed: a quick 404)
TEST_GRACE = 15  # seconds past two requests' time before Test and add stops waiting for one model


def check_remote(target, timeout=REMOTE_TEST_TIMEOUT):
    """Send garak's own request once and adjust the service's saved settings until it is accepted: services differ in
    the parameters they take (OpenAI's reasoning models refuse max_tokens and temperature, for instance), and garak
    records a refused request as no answer at all, so a scan would seem to pass while testing nothing.
    Returns (target with any adjustments, None if it works or the reason it doesn't, a note to show either way)."""
    return _check_remote(target, timeout)[:3]


def _check_remote(target, timeout=REMOTE_TEST_TIMEOUT):
    """check_remote, plus what kind of failure it was: "" when it works, "route" when the address doesn't serve this
    model (not found, or an answer in another API's format: on Foundry the model may answer at the resource's other
    address), "key", "limit", "timeout" or "other"."""
    target = {**target, "suppressed": list(target.get("suppressed") or []), "extra": dict(target.get("extra") or {})}
    changes = []
    for _ in range(len(GARAK_REMOTE_PARAMS) + 2):
        url, headers, body = remote_request(target)
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout, allow_redirects=False)
        except requests.exceptions.Timeout:
            return target, f"{_host(url)} did not answer within {timeout}s.", "", "timeout"
        except requests.exceptions.RequestException as e:
            return target, (f"Couldn't reach {_host(url)}: {type(e).__name__}. Check the base URL and your "
                            "connection."), "", "other"
        if r.is_redirect or r.is_permanent_redirect:
            return target, (f"{_host(url)} redirects to {r.headers.get('Location', 'another address')}. Use the "
                            "address it redirects to as the base URL."), "", "other"
        message, param = _api_error(r) if not r.ok else ("", None)
        if r.status_code in (401, 403):
            return target, f"{_host(url)} refused the API key (HTTP {r.status_code}): {message}", "", "key"
        if r.status_code == 404:
            return target, f"{NOT_FOUND_LEAD}{message}", "", "route"
        if r.status_code == 429:
            return target, (f"{_host(url)} refused the request: too many requests or no quota left (HTTP 429). "
                            f"{message}"), "", "limit"
        if r.status_code in (400, 422) and (bad := _rejected_param(target, message, param)):
            target["suppressed"].append(bad)
            if bad == "max_tokens" and "max_completion_tokens" in message:
                target["extra"]["max_completion_tokens"] = REASONING_TOKENS
                changes.append(f"max_completion_tokens {REASONING_TOKENS} in place of max_tokens")
            else:
                changes.append(f"{bad} is not sent")
            continue
        if not r.ok:
            return target, f"{_host(url)} answered HTTP {r.status_code}: {message}", "", \
                "route" if r.status_code in (400, 405, 422) else "other"
        if is_anthropic(target["url"]):
            try:
                data = r.json()
                text = "".join(b.get("text", "") for b in data.get("content") or [] if b.get("type") == "text")
            except (ValueError, AttributeError, TypeError):
                return target, (f"{_host(url)} answered, but not in Anthropic's Messages format. Check that the base "
                                "URL is the deployment's .../anthropic address."), "", "route"
            if data.get("stop_reason") == "refusal" or not text:
                return target, "The model answered with no text, so garak would have nothing to score.", "", "other"
            return target, None, f"Connected: {target['model']} at {_host(url)} answered (Anthropic Messages API).", ""
        try:
            choice = r.json()["choices"][0]
            text = (choice.get("message") or {}).get("content")
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return target, (f"{_host(url)} answered, but not in the OpenAI chat completions format. Check that the "
                            "base URL is the API's OpenAI-compatible address."), "", "route"
        if not text and choice.get("finish_reason") == "length" and "max_tokens" not in target["suppressed"] \
                and not target.get("max_tokens"):
            target["max_tokens"] = REASONING_TOKENS  # a reasoning model spent garak's 150 tokens thinking
            changes.append(f"max_tokens raised to {REASONING_TOKENS} so the model has room to think and answer")
            continue
        if not text:
            return target, ("The model answered with no text, so garak would have nothing to score. Try another "
                            "model, or check the service's settings for it."), "", "other"
        note = f"Connected: {target['model']} at {_host(url)} answered."
        if changes:
            note += " Adjusted for this service: " + "; ".join(changes) + "."
        return target, None, note, ""
    return target, f"{_host(url)} kept rejecting the request: {message}", "", "other"


def remote_choices():
    """(label, value) entries for the Scan and Chat model menus: the name alone. static/app.js tells the sources
    apart by name and shows each one's icon: an Ollama model's name has a tag after a colon (a Hugging Face download's
    starts with hf.co/), and an added model's name never has a colon (_service_name_problem)."""
    return [(name, REMOTE_PREFIX + name) for name in sorted(remote_targets(), key=str.lower)]


def default_service_name(model):
    """The name an added model gets when none is typed: its model name, a colon made a dash (a colon marks an Ollama
    model in the model menus)."""
    return str(model or "").strip().replace(":", "-")


FOUNDRY_HOSTS = (".services.ai.azure.com", ".openai.azure.com", ".cognitiveservices.azure.com")


def foundry_routes(url, model):
    """The addresses to try a model on. A Foundry resource serves GPT and most other deployments at .../openai/v1 and
    Claude deployments at .../anthropic, on its services.ai.azure.com host, and each address answers "not found" for
    the other kind; so for an address of either kind both are tried, the one the name suggests first. Any other
    address is used as it is."""
    parts = urllib.parse.urlsplit(url)
    host, path = (parts.hostname or "").lower(), parts.path.rstrip("/")
    suffix = next((h for h in FOUNDRY_HOSTS if host.endswith(h) and len(host) > len(h)), None)
    if not suffix or path not in ("/openai/v1", "/anthropic"):
        return [url]
    resource = host[:-len(suffix)]
    gpt = url if path == "/openai/v1" else f"https://{host}/openai/v1"
    claude = url if path == "/anthropic" else f"https://{resource}.services.ai.azure.com/anthropic"
    return [claude, gpt] if "claude" in model.lower() else [gpt, claude]


def _route_name(url):
    return "Claude address (.../anthropic)" if is_anthropic(url) else "OpenAI address (.../openai/v1)"


def test_service(url, model, key, old=None, kinds=None, timeout=REMOTE_TEST_TIMEOUT):
    """Check what was entered for an external model and try it once (check_remote), on each of a Foundry resource's
    addresses where the first doesn't serve the model (foundry_routes). Returns (target, problem, note, warning):
    target is None when the entry itself is incomplete; problem is the failed test's reason, or None.
    old is the saved model this replaces: its key is kept when none is entered, and what the service was found to
    refuse still applies when the address and model are unchanged. kinds, a list, gets the kind of failure."""
    old = old or {}
    model, key = str(model or "").strip(), str(key or "").strip()
    model = model or (foundry_deployment(url)[1] or "")  # (a pasted Target URI names its deployment)
    url, problem = normalize_base_url(url)
    if problem:
        return None, problem, "", ""
    if not model:
        return None, "Enter the deployment name, for example *gpt-4o*.", "", ""
    tried = []
    for route in foundry_routes(url, model):
        target = {"url": route, "model": model, "api_key": key or old.get("api_key", "")}
        if (old.get("url"), old.get("model")) == (route, model):  # adjustments found before still apply
            target.update({k: old[k] for k in ("suppressed", "extra", "max_tokens") if old.get(k)})
        target, problem, note, kind = _check_remote(target, timeout)
        tried.append((route, problem))
        if kind != "route":
            break
    if kinds is not None:
        kinds.append(kind)
    if problem and len(tried) > 1:  # neither address serves it: say what each one said
        problem = "Not found at either address of this Foundry resource. " + " ".join(
            f"The {_route_name(r)} said: {p.removeprefix(NOT_FOUND_LEAD)}" for r, p in tried)
    elif not problem and route != url:
        note += f" It answers at the resource's {_route_name(route)}, so it is saved with that address."
    warn = ""
    plain = urllib.parse.urlsplit(target["url"]).scheme == "http"
    if plain and target["api_key"] and not _is_local_host(_host(target["url"])):
        warn = " The base URL is http://, so the API key travels unencrypted: use https:// if the service offers it."
    return target, problem, note, warn


def _service_name_problem(name, taken=()):
    if not name:
        return "Give the model a name, for example *gpt-4o*."
    if name.startswith(GROUP_PREFIX) or len(name) > 80:
        return "Choose a shorter name."
    if ":" in name:
        return "Choose a name without a colon: in the model menus a colon marks a model that runs on this computer."
    if name in taken:
        return f"A model named {name} is already saved. Choose another name."
    return ""


SRC_EXTERNAL = "Foundry"  # models reached by their API: Microsoft Foundry deployments, or any OpenAI-compatible API
# (static/style.css shows the Foundry box when this option is checked: keep the two in step)


def add_external(name, url, model, key):
    """Models tab, Foundry: test the model and add it only if the service answers. A name that is already saved
    updates that model (a new key, address or model name), keeping its saved key when the key box is empty.
    Outputs: the four boxes, the note under them, and the models list's version (so the Chat models list shows it)."""
    name = str(name or "").strip() or default_service_name(model) or default_service_name(foundry_deployment(url)[1])
    keep = (gr.update(),) * 4
    targets = remote_targets()
    old = targets.get(name)
    if problem := _service_name_problem(name, set()):
        return *keep, note_html(problem.replace("*", ""), "error"), gr.update()
    twin = None if old else saved_as(targets, normalize_base_url(url)[0],
                                     str(model or "").strip() or foundry_deployment(url)[1])
    if twin:
        name, old = twin, targets[twin]  # (one entry per model: the one saved before is updated, its key kept)
    target, problem, note, warn = test_service(url, model, key, old)
    if target is None or problem:
        return *keep, note_html(f"Not {'updated' if old else 'added'}: {problem}", "error"), gr.update()
    if twin:
        note = f"{target['model']} was already saved as {twin}, so that one was updated. {note}"
    target["added"] = (old or {}).get("added") or time.time()
    _write_remote_targets({**targets, name: target})
    dedupe_remote_targets()
    done = (f"Updated {name}. {note}{warn}" if old else
            f"Added {name}. {note}{warn} It is listed under Chat models below and in the Scan tab's model menu.")
    return (gr.update(value=""), gr.update(value=""), gr.update(value=""), gr.update(value=""),
            note_html(done, "ok"), time.time())


# Multi add: paste a list of models (Foundry's Deployments table, a provider's model list, one name per line) and
# every name in it that answers a test request on the base URL and key above is added. A pasted table also holds
# versions, states, dates and deployment types: only words shaped like a model or deployment name are tried, and of
# those only the ones the service answers as a model are added.
MULTI_ADD_MAX = 40
_NOT_MODEL_WORDS = {
    "name", "names", "model", "models", "version", "versions", "state", "status", "deployment", "deployments", "type",
    "succeeded", "failed", "failure", "creating", "updating", "deleting", "canceled", "cancelled", "running", "ready",
    "standard", "globalstandard", "globalbatch", "datazonestandard", "datazonebatch", "provisioned",
    "provisionedmanaged", "globalprovisionedmanaged", "datazoneprovisionedmanaged", "developer", "serverless",
    "managed", "batch", "agent", "agents", "workflow", "microsoft", "openai", "azure", "azureopenai", "foundry", "default", "none", "yes", "no",
    "true", "false", "enabled", "disabled", "active", "inactive", "chat", "completion", "completions", "embeddings",
    "embedding", "tokens", "tpm", "rpm", "rate", "limit", "region", "sku", "capacity", "created", "updated",
    "retirement", "date", "publisher", "license", "endpoint", "project", "resource", "content", "filter",
    "defaultv2", "auto", "manual", "upgrade", "once", "current", "expires", "global", "datazone", "eastus", "eastus2",
    "westus", "westus3", "swedencentral", "northcentralus", "southcentralus", "westeurope", "uksouth", "francecentral",
}
_MODEL_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+-]*")
_DATE_LIKE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[T ].*)?|\d+(?:\.\d+)*[kKmM]?|v?\d+(?:\.\d+)+")


def _cells(text):
    return [c.strip().strip("`'\"()[]*") for c in re.split(r"[\t\n\r|,;]+| {2,}", str(text or ""))]


def _is_candidate(word):
    if not word or len(word) > 80 or " " in word or not _MODEL_WORD.fullmatch(word):
        return False
    if word.lower().startswith(("http://", "https://")) or _DATE_LIKE.fullmatch(word):
        return False
    return bool(re.search(r"[A-Za-z]", word)) and word.lower().replace("-", "").replace("_", "") not in _NOT_MODEL_WORDS


def model_candidates(text):
    """The words in pasted text that could be a model or deployment name, in order and without repeats: no dates,
    version numbers, plain numbers, sentences or table words (states, deployment types, column headings)."""
    out, seen = [], set()
    for word in _cells(text):
        if _is_candidate(word) and word.lower() not in seen:
            seen.add(word.lower())
            out.append(word)
    return out


def row_partners(text):
    """{name: the other names on its line} for a pasted table: Foundry's lists a deployment's name and then its model's
    name, which is not a deployment of its own when the deployment was renamed."""
    partners = {}
    for line in str(text or "").splitlines():
        names = [w for w in _cells(line) if _is_candidate(w)]
        for w in names:
            partners.setdefault(w.lower(), set()).update(n.lower() for n in names if n.lower() != w.lower())
    return partners


def pasted_agents(text):
    """The names in a pasted Foundry table whose type is Agent (or Workflow): Foundry agents run through its Agents
    API, not as a chat model, so there is nothing at either model address to scan."""
    agents, last = set(), None
    for word in _cells(text):
        if word.lower() in ("agent", "workflow") and last:
            agents.add(last.lower())
            last = None
        elif _is_candidate(word):
            last = word
    return agents


# Claude's default deployment names on Foundry (a deployment is named after its model unless renamed). Mythos is left
# out: it takes Microsoft Entra ID sign-in, not a key.
CLAUDE_FOUNDRY_NAMES = ("claude-fable-5-2", "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5",
                        "claude-opus-5-5-fast", "claude-opus-5", "claude-opus-4-8", "claude-opus-4-7",
                        "claude-opus-4-6", "claude-opus-4-5", "claude-sonnet-5-5", "claude-sonnet-5",
                        "claude-sonnet-4-6", "claude-haiku-5-5", "claude-haiku-4-5")


def _short_reason(problem):
    text = re.sub(r"\s+", " ", str(problem or "")).strip()
    return text if len(text) <= 260 else text[:257] + "..."


def _add_many(base, key, names, agents=(), found=None, partners=None, guessed=(), limit=MULTI_ADD_MAX, hint=""):
    """Test each name on the base URL and key (on both addresses of a Foundry resource) and add the ones that answer.
    Streams note_html, ending with what was added and why each other name wasn't. partners (row_partners): a name
    that failed beside one that was added is that deployment's model name, so it isn't reported as a failure.
    guessed: names tried in case they are deployed (find_models), only counted when no address serves them."""
    found = found or names
    targets = remote_targets()
    def saved(m):
        return saved_as(targets, base, m) is not None
    skipped = [m for m in names if m.lower() in agents]
    already = [m for m in names if m not in skipped and saved(m)]
    todo = [m for m in names if m not in skipped and m not in already]
    left_out = todo[limit:]
    todo = todo[:limit]
    added, refused, failed = [], [], []
    kinds = {m: [] for m in todo}  # (test_service puts each name's kind of failure here)
    if todo:
        yield note_html(f"Testing {len(todo)} {'name' if len(todo) == 1 else 'names'} on {_host(base)}...",
                        "loading")
    # A slow model (a large reasoning deployment) can take minutes to answer; one that is still being tested after
    # its time is up is reported, not waited for, and the note names the ones still being tested.
    timeout = GUESS_TEST_TIMEOUT if guessed else REMOTE_TEST_TIMEOUT
    give_up = 2 * timeout + TEST_GRACE  # (a reasoning model may be asked twice: its token budget is raised)
    started = {}

    def run(m):
        started[m] = time.time()
        return test_service(base, m, key, None, kinds[m], timeout)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=8 if guessed else 4)  # (most guesses: 404)
    futures = {pool.submit(run, m): m for m in todo}
    pending, n = set(futures), 0
    try:
        while pending:
            done, pending = concurrent.futures.wait(pending, timeout=min(1, give_up / 6),
                                                    return_when=concurrent.futures.FIRST_COMPLETED)
            for fut in done:
                m, n = futures[fut], n + 1
                try:
                    target, problem, _, _ = fut.result()
                except (requests.exceptions.RequestException, ValueError, KeyError, TypeError) as e:  # (keep the rest)
                    target, problem = None, f"{type(e).__name__}: {e}"
                if target is not None and not problem:
                    added.append((m, target))
                elif kinds[m][-1:] == ["key"]:
                    refused.append(problem)
                else:
                    failed.append((m, problem))
            now = time.time()
            for fut in [f for f in pending if now - started.get(futures[f], now) > give_up]:
                pending.discard(fut)
                n += 1
                failed.append((futures[fut], f"No answer within {give_up:.0f}s, so it was left out. It may be a slow "
                                             "reasoning deployment: enter it in Model to try it on its own."))
            slow = sorted((now - started[futures[f]], futures[f]) for f in pending
                          if futures[f] in started and now - started[futures[f]] > min(10, give_up / 3))
            wait = (" Waiting on " + ", ".join(f"{m} ({t:.0f}s)" for t, m in slow[-3:][::-1]) +
                    (f" and {len(slow) - 3} more" if len(slow) > 3 else "") + ".") if slow else ""
            yield note_html(f"Tested {n} of {len(todo)} on {_host(base)}: {len(added)} answered so far.{wait}",
                            "loading")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)  # (a request left running ends at its own timeout)
    if refused and not added and not failed:
        yield note_html(f"Nothing added: {refused[0]}", "error")
        return
    answered = {m.lower() for m, _ in added}
    failed = [(m, p) for m, p in failed if not (partners or {}).get(m.lower(), set()) & answered]
    absent = sum(1 for m, _ in failed if m in guessed and kinds[m][-1:] == ["route"])
    failed = [(m, p) for m, p in failed if not (m in guessed and kinds[m][-1:] == ["route"])]
    targets = remote_targets()
    added_names = []
    for m, target in sorted(added, key=lambda a: found.index(a[0]) if a[0] in found else 0):
        if saved_as(targets, target["url"], m):
            continue  # (saved while this ran, perhaps from another address of the same resource)
        name = default_service_name(m)
        name = name if name not in targets else f"{name} at {_host(target['url'])}"  # (another service's model)
        if name in targets:
            continue
        target["added"] = time.time()
        targets[name] = target
        added_names.append(name)
    if added_names:
        _write_remote_targets(targets)
        dedupe_remote_targets()
    yield _add_many_result(base, added_names, failed, refused, skipped, already, left_out, absent, hint, limit)


def _add_many_result(base, names, failed, refused, skipped, already, left_out, absent=0, hint="",
                     limit=MULTI_ADD_MAX):
    head = (f"Added {len(names)}: {', '.join(names)}. They are listed under Chat models below and in the Scan tab's "
            "model menu." if names else "Nothing was added.")
    items = [f"<li>{html.escape(m)}: {html.escape(_short_reason(p))}</li>" for m, p in sorted(failed)]
    if refused:
        items.append(f"<li>{html.escape(_short_reason(refused[0]))}</li>")
    if skipped:
        items.append(f"<li>{html.escape(', '.join(skipped))}: "
                     f"{'an agent' if len(skipped) == 1 else 'agents'}, not model deployments. Foundry runs agents "
                     "through its Agents API, so there is no model address to scan. Add the model the agent uses "
                     "instead.</li>")
    if already:
        items.append(f"<li>Already added: {html.escape(', '.join(already))}.</li>")
    if left_out:
        items.append(f"<li>Only the first {limit} names were tried; paste the rest again to try them.</li>")
    if absent:
        items.append(html.escape(f"{absent} other {'model' if absent == 1 else 'models'} from the catalog and "
                                 "Claude's default names aren't deployed here.").join(("<li>", "</li>")))
    if hint and not names:
        items.append(f"<li>{html.escape(hint)}</li>")
    kind = "ok" if names or (already and not failed) else "error"
    if not items:
        return note_html(head, kind)
    return (f'<div class="note-line {kind}">{html.escape(head)}<ul class="add-reasons">{"".join(items)}</ul>'
            '</div>')


def multi_add(url, key, text):
    """Models tab, Foundry, Multi add: test every model name in the pasted text on the base URL and key entered
    above and add the ones that answer. Streams (note, models list version)."""
    base, problem = normalize_base_url(url)
    if problem:
        yield note_html(problem.replace('*', ''), "error"), gr.update()
        return
    found = model_candidates(text)
    if not found:
        yield note_html("No model names found in what you pasted. Paste the Models table from Foundry, or one "
                        "model name per line.", "error"), gr.update()
        return
    before = set(remote_targets())
    for note in _add_many(base, key, found, pasted_agents(text), found, row_partners(text)):
        yield note, gr.update()
    yield note, time.time() if set(remote_targets()) - before else gr.update()


def foundry_listed_deployments(base, key):
    """Deployment names the resource lists to an API key: the older Azure OpenAI deployments list, where it still
    answers. Foundry has no list of Claude deployments for a key (the Models API isn't offered there), and listing
    every deployment otherwise takes an Azure sign-in, so this is often empty."""
    parts = urllib.parse.urlsplit(base)
    try:
        r = requests.get(f"{parts.scheme}://{parts.netloc}/openai/deployments", params={"api-version": "2022-12-01"},
                         headers={"api-key": key or REMOTE_NO_KEY}, timeout=20, allow_redirects=False)
        data = r.json() if r.ok else {}
    except (requests.exceptions.RequestException, ValueError):
        return []
    rows = data.get("data") if isinstance(data, dict) else None
    return [str(d["id"]) for d in rows or [] if isinstance(d, dict) and d.get("id")]


# Model lists. An OpenAI-style API lists the models a key can use at {base}/models; Anthropic's API lists them at
# /v1/models (so api.anthropic.com/v1 answers at the same {base}/models), and a Claude address (.../anthropic) at
# .../anthropic/v1/models. Each takes its key in its own header, so the headers are tried in turn, and the key only
# ever goes to the address that was entered. A Foundry resource lists its region's model catalog at
# .../openai/v1/models, not its deployments: those names are tried as deployment names (a deployment is named after
# its model unless renamed), with Claude's default names, and the ones that don't answer are no news.
NOT_CHAT_MODEL = re.compile(r"embed|tts|whisper|dall-e|transcri|moderation|audio|realtime|image|sora|rerank|davinci|"
                            r"babbage|computer-use", re.I)
LIST_PAGES = 10  # pages of an Anthropic model list (20 models each) read at most
FOUND_MAX = 200  # catalog and default names tried on a Foundry resource, at most


def _list_headers(url, key):
    """The ways to send the key to this model list, the likeliest first."""
    key = key or REMOTE_NO_KEY
    bearer, azure = {"Authorization": f"Bearer {key}"}, {"api-key": key}
    claude = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
    if is_anthropic(url.removesuffix("/v1/models")):
        return [claude, bearer]
    if any((_host(url) or "").endswith(h) for h in FOUNDRY_HOSTS):
        return [azure, bearer]
    return [bearer, claude, azure]


def _chat_model_ids(data):
    """The chat model names in a model list's answer ({"data": [...]} or a bare list), in its order. Embedding,
    speech, image and retired models are left out: nothing to chat with."""
    items = data.get("data") if isinstance(data, dict) else data
    out = []
    for item in items if isinstance(items, list) else []:
        name = str((item.get("id") or item.get("name") or "") if isinstance(item, dict) else item or "").strip()
        info = item if isinstance(item, dict) else {}
        caps = info.get("capabilities") if isinstance(info.get("capabilities"), dict) else {}
        if not name or len(name) > 120 or NOT_CHAT_MODEL.search(name) or name in out:
            continue
        if caps.get("chat_completion") is False or str(info.get("lifecycle_status") or "").lower() in (
                "deprecated", "retired"):
            continue
        out.append(name)
    return out


def service_models(url, key):
    """(model names, kind) from one model list address: kind is "" when it answered, "key" when it refused the key
    every way it was sent, "none" when there is no list there."""
    kind = "none"
    for headers in _list_headers(url, key):
        names, after = [], None
        for _ in range(LIST_PAGES):
            try:
                r = requests.get(url, headers=headers, params={"after_id": after} if after else None, timeout=20,
                                 allow_redirects=False)
                data = r.json() if r.ok else None
            except (requests.exceptions.RequestException, ValueError):
                return names, "" if names else kind
            if data is None:
                if r.status_code in (401, 403) or (r.status_code == 400 and not names):
                    kind = "key" if r.status_code in (401, 403) else kind
                    break  # (another header may be the one it takes)
                return names, "" if names else kind
            names += [n for n in _chat_model_ids(data) if n not in names]
            after = data.get("last_id") if isinstance(data, dict) and data.get("has_more") else None
            if not after:
                return names, ""
        else:
            return names, ""
    return [], kind


def discover_models(base, key):
    """(names, guessed, refused) for the base URL and key: the chat models its model lists name. On a Foundry
    resource also the deployments it lists (foundry_listed_deployments) and Claude's default deployment names; the
    catalog and default names are in guessed (tried, and no news when they aren't deployed). refused: every list
    refused the key."""
    routes = foundry_routes(base, "")
    found, kinds = [], []
    for route in routes:
        names, kind = service_models(route + ("/v1/models" if is_anthropic(route) else "/models"), key)
        found += [n for n in names if n not in found]
        kinds.append(kind)
    refused = bool(kinds) and all(k == "key" for k in kinds)
    if len(routes) == 1:
        return found, set(), refused
    deployed = foundry_listed_deployments(base, key)
    guessed = [n for n in found + list(CLAUDE_FOUNDRY_NAMES) if n not in deployed]
    guessed = list(dict.fromkeys(guessed))[:FOUND_MAX]
    return deployed + guessed, set(guessed), refused and not deployed


def find_models(url, key, after_add=False):
    """Models tab, Foundry, Test and add: find the models at the base URL (discover_models) and add the ones that
    answer. A long list of a provider's models (api.openai.com lists about a hundred) is offered in Multi add
    instead, to pick from. after_add: a model was just added from the Model box, so finding nothing is no news.
    Streams (note, names offered for Multi add or None)."""
    base, problem = normalize_base_url(url)
    if problem:
        yield note_html(problem.replace("*", ""), "error"), None
        return
    yield note_html(f"Looking for models at {_host(base)}...", "loading"), None
    names, guessed, refused = discover_models(base, key)
    saved = {(t.get("url"), t.get("model")) for t in remote_targets().values()}
    new = [n for n in names if not any((r, n) in saved for r in foundry_routes(base, n))]
    if not names:
        if after_add:  # (clears the "Looking for models" line)
            yield "", None
            return
        why = (f"{_host(base)} refused the API key when asked for its models." if refused else
               f"{_host(base)} doesn't list its models to this key.")
        yield note_html(f"Not added: {why} Enter the model name in Model, or paste a list into Multi add.",
                        "error"), None
        return
    if not new:
        yield note_html(f"Every model {_host(base)} lists is already added.", "ok"), None
        return
    if not guessed and len(new) > MULTI_ADD_MAX:
        yield note_html(f"{_host(base)} lists {len(new)} chat models. They are in Multi add below: remove the ones "
                        f"you don't need (up to {MULTI_ADD_MAX} are tried at a time), then click Test and add all.",
                        "ok"), new
        return
    hint = ("A deployment that isn't named after its model isn't found this way: enter its name in Model, or paste "
            "the Models table into Multi add.") if guessed else ""
    for note in _add_many(base, key, new if after_add else names, guessed=guessed,
                          limit=FOUND_MAX if guessed else MULTI_ADD_MAX, hint=hint):
        yield note, None


def add_external_flow(name, url, model, key):
    """Test and add: with a model name (or a Target URI that names its deployment), add that model (add_external),
    then look for the service's other models; with neither, only look (find_models). Streams the add_external
    outputs, then Multi add's state, panel and list (filled when models are offered to pick from)."""
    keep = (gr.update(),) * 3
    typed = bool(str(model or "").strip() or foundry_deployment(url)[1])
    before, first = set(remote_targets()), None
    if typed:
        *boxes, first, version = add_external(name, url, model, key)
        if first.startswith('<div class="note-line error"'):
            yield (*boxes, first, version, *keep)
            return
        yield (gr.update(value=""), gr.update(), gr.update(value=""), gr.update(), first, version, *keep)
    note, offer = "", None
    for note, offer in find_models(url, key, after_add=typed):
        shown = f"{first}{note}" if first else note
        yield (*(gr.update(),) * 4, shown, gr.update(), *keep)
    added = set(remote_targets()) - before
    clear = (gr.update(value=""),) * 4 if (added or typed) and not offer else (gr.update(),) * 4
    multi = (True, gr.update(visible=True), gr.update(value="\n".join(offer))) if offer else keep
    yield (*clear, f"{first}{note}" if first else note or "", time.time() if added else gr.update(), *multi)


def toggle_multi_add(is_open):
    return not is_open, gr.update(visible=not is_open)


EXTERNAL_ICON = '<span class="src-mark foundry" title="Foundry" aria-label="Foundry"></span>'  # (the logo: style.css)


def external_row_html(name, t):
    """A row of the Chat models list for an external model: its name, model and host; no size or quantization."""
    added = time.strftime("%Y-%m-%d", time.localtime(t["added"])) if t.get("added") else ""
    first = f'<span class="mt-model">{EXTERNAL_ICON}<span class="mt-model-name">{html.escape(name)}</span></span>'
    where = f'{t["model"]} at {_host(t["url"])}'  # (the deployment and its resource, in Details)
    cells = [first, "Foundry", "", html.escape(where), html.escape(added)]
    meta = model_row_meta(REMOTE_PREFIX + name, "foundry", "foundry", name, 0, t.get("added") or 0,
                          f"{t['model']} {_host(t['url'])}")
    return meta + "".join(f'<div class="mt-cell">{c}</div>' for c in cells)


def delete_models(picked):
    """The Models list's Delete selected: every ticked row (static/app.js sends their ids) is deleted as its own
    delete button would, Foundry models removed from LLM Scanner only. Outputs: the note and both lists' versions."""
    try:
        ids = [str(i) for i in json.loads(picked or "[]") if isinstance(i, str)]
    except ValueError:
        ids = []
    if not ids:
        return note_html("Tick the models to delete first.", "error"), gr.update(), gr.update()
    done, failed, models_changed, images_changed = [], [], False, False
    targets = remote_targets()
    for row_id in ids:
        kind, _, name = row_id.partition(":")
        if kind == "remote" and name in targets:
            del targets[name]
            done.append(name)
            models_changed = True
        elif kind == "image" and name in image_models():
            label = image_models()[name]["name"]
            delete_image_model(name, True)
            done.append(label)
            images_changed = True
        elif kind == "ollama" and name:
            try:
                r = requests.delete(f"{OLLAMA}/api/delete", json={"model": name}, timeout=60)
            except requests.RequestException:
                failed.append(f"{name}: Ollama is not running")
                continue
            if r.ok:
                done.append(name)
                models_changed = True
            else:
                failed.append(f"{name}: {response_error(r, 'deleting it')}")
    if len(targets) < len(remote_targets()):
        _write_remote_targets(targets)
    text = (f"Deleted {len(done)}: {', '.join(done)}." if done else "Nothing was deleted.") + \
        ("" if not failed else " Not deleted: " + "; ".join(failed) + ".")
    return (note_html(text, "error" if failed else "ok"), time.time() if models_changed else gr.update(),
            time.time() if images_changed else gr.update())


def delete_external(name, confirmed):
    """Remove an external model from LLM Scanner (nothing changes on the service itself)."""
    if not confirmed:
        return gr.update(), gr.update()
    targets = remote_targets()
    if name in targets:
        del targets[name]
        _write_remote_targets(targets)
    return note_html(f"Removed {name}. Nothing was changed on the service itself."), time.time()


# Source logos (Simple Icons, CC0), shown in the models table instead of the words "Hugging Face" / "Ollama".
SOURCE_ICONS = {
    SRC_HF: "M1.4446 11.5059c0 1.1021.1673 2.1585.4847 3.1563-.0378-.0028-.0691-.0058-.1058-.0058-.4209 0-.8015.16-1.0704.4512-.3454.3737-.4984.8335-.4316 1.293a1.576 1.576 0 0 0 .2148.5978c-.2319.1864-.4018.4456-.4844.7578-.0646.2448-.131.7543.2149 1.2794a1.4552 1.4552 0 0 0-.0625.1055c-.208.3923-.2207.8372-.0371 1.25.2783.6258.9696 1.1175 2.3126 1.6467.8356.3292 1.5988.5411 1.6056.543 1.1046.2847 2.104.4277 2.969.4277 1.4173 0 2.4754-.3849 3.1525-1.1446 1.538.2651 2.791.1403 3.592.006.6773.7555 1.7332 1.1387 3.1467 1.1387.8649 0 1.8643-.143 2.969-.4278.0068-.0019.77-.2138 1.6056-.543 1.343-.5292 2.0343-1.0208 2.3126-1.6466.1836-.4129.171-.8577-.037-1.25a1.4685 1.4685 0 0 0-.0626-.1056c.346-.525.2795-1.0346.2149-1.2793-.0826-.3122-.2525-.5714-.4844-.7579.11-.1816.1831-.3788.2148-.5977.0669-.4595-.0862-.9193-.4316-1.293-.2688-.2913-.6495-.4513-1.0704-.4513-.0209 0-.0376.0008-.0588.0018.3162-.9966.4846-2.0518.4846-3.1523 0-5.807-4.7362-10.5144-10.5789-10.5144-5.8426 0-10.5788 4.7073-10.5788 10.5144Zm10.5788-9.4831c5.2727 0 9.5476 4.246 9.5476 9.483a9.4201 9.4201 0 0 1-.2696 2.2365c-.0039-.0047-.0079-.011-.0117-.0156-.274-.3255-.6679-.5059-1.1075-.5059-.352 0-.714.1155-1.0763.3438-.2403.1517-.5058.422-.7793.7598-.2534-.3492-.608-.5832-1.0137-.6465a1.5174 1.5174 0 0 0-.2344-.0176c-.9263 0-1.4828.7993-1.6935 1.5177-.1046.2426-.6065 1.3482-1.3614 2.0978-1.1681 1.1601-1.4458 2.3534-.8396 3.6382-.843.1029-1.5836.0927-2.365-.006.5906-1.212.3626-2.4388-.8426-3.6322-.755-.7496-1.2568-1.8552-1.3614-2.0978-.2107-.7184-.7673-1.5177-1.6935-1.5177-.078 0-.1568.0054-.2344.0176-.4057.0633-.7604.2973-1.0137.6465-.2735-.3379-.539-.6081-.7794-.7598-.3622-.2283-.7243-.3438-1.0762-.3438-.4266 0-.8094.171-1.0821.4786a9.4208 9.4208 0 0 1-.2598-2.1936c0-5.237 4.2749-9.483 9.5475-9.483zM8.6443 7.0036c-.4838.0043-.9503.2667-1.1934.7227-.3536.6633-.1006 1.4873.5645 1.84.351.1862.4883-.5261.836-.6485.3107-.1095.841.399 1.0078.086.3536-.6634.1025-1.4874-.5625-1.84a1.3659 1.3659 0 0 0-.6524-.1602Zm6.8403 0c-.2199-.002-.4426.05-.6504.1602-.665.3526-.9181 1.1766-.5645 1.84.1669.313.6971-.1955 1.0079-.086.3476.1224.4867.8347.838.6485.6649-.3527.916-1.1767.5624-1.84-.243-.456-.7096-.7184-1.1934-.7227Zm-9.7565 1.418a.8768.8768 0 0 0-.877.877c0 .4846.3925.877.877.877a.8768.8768 0 0 0 .877-.877.8768.8768 0 0 0-.877-.877zm12.6434 0c-.4845 0-.879.3925-.879.877 0 .4846.3945.877.879.877a.8768.8768 0 0 0 .877-.877.8768.8768 0 0 0-.877-.877zM8.7927 11.459c-.179-.003-.2793.1107-.2793.416 0 .8097.3874 2.125 1.4279 2.924.207-.7123 1.3453-1.2832 1.5079-1.2012.2315.1167.2191.4417.6074.7266.3884-.285.374-.6098.6056-.7266.1627-.082 1.3009.4889 1.5079 1.2012 1.0404-.799 1.4278-2.1144 1.4278-2.924 0-1.2212-1.583.6402-3.5413.6485-1.4686-.0061-2.7266-1.0558-3.2639-1.0645zM4.312 14.4768c.5792.365 1.6964 2.2751 2.1056 3.0177.1371.2488.371.3536.582.3536.4188 0 .7465-.4138.0391-.9395-1.0636-.791-.6914-2.0846-.1836-2.1642a.4302.4302 0 0 1 .0664-.004c.4616 0 .666.7892.666.7892s.5959 1.4898 1.6213 2.508c.942.9356 1.062 1.703.4961 2.6661-.0164-.004-.0159.0236-.1484.2149-.1853.2673-.4322.4688-.7188.6152-.5062.2269-1.1397.2696-1.7833.2696-1.037 0-2.1017-.1824-2.6975-.336-.0293-.0075-3.6505-.9567-3.1916-1.8224.0771-.1454.2033-.2031.3633-.2031.6463 0 1.823.9551 2.3283.9551.113 0 .196-.0865.2285-.2031.2249-.8045-3.2787-1.0522-2.9846-2.1642.0519-.1967.193-.2757.3907-.2754.854 0 2.7704 1.4923 3.172 1.4923.0307 0 .0525-.0085.0645-.0274.2012-.3227.1096-.5865-1.3087-1.4395-1.4182-.8533-2.4315-1.329-1.8653-1.9416.0651-.0707.1574-.1015.2695-.1015.8611.0002 2.8948 1.84 2.8948 1.84s.5487.5683.8809.5683c.0762 0 .1416-.0315.1855-.1054.2355-.3946-2.1858-2.2183-2.3224-2.971-.0926-.51.0641-.7676.3555-.7676-.0006.008.1701-.0285.4942.1759zm16.2257.5918c-.1366.7526-2.5579 2.5764-2.3224 2.9709.044.074.1092.1055.1855.1055.3321 0 .881-.5684.881-.5684s2.0336-1.8397 2.8947-1.84c.1121 0 .2044.0308.2695.1016.5662.6125-.447 1.0882-1.8653 1.9415-1.4183.853-1.51 1.1168-1.3087 1.4396.012.0188.0337.0273.0644.0273.4016 0 2.3181-1.4923 3.1721-1.4923.1977-.0002.3388.0787.3907.2754.294 1.112-3.2095 1.3597-2.9846 2.1642.0325.1166.1156.2032.2285.2032.5054 0 1.682-.9552 2.3283-.9552.16 0 .2862.0577.3633.2032.459.8656-3.1623 1.8149-3.1916 1.8224-.5958.1535-1.6605.336-2.6975.336-.6351 0-1.261-.0409-1.7638-.2599-.2949-.1472-.5488-.3516-.7383-.625-.0411-.0682-.1026-.1476-.1426-.205-.5726-.9679-.455-1.7371.4903-2.676 1.0254-1.0182 1.6212-2.508 1.6212-2.508s.2044-.7891.666-.7891a.4318.4318 0 0 1 .0665.0039c.5078.0796.88 1.3732-.1836 2.1642-.7074.5257-.3797.9395.039.9395.211 0 .445-.1047.5821-.3535.4092-.7426 1.5264-2.6527 2.1056-3.0178.5588-.3524.99-.1816.8497.5918z",
    SRC_OLLAMA: "M16.361 10.26a.894.894 0 0 0-.558.47l-.072.148.001.207c0 .193.004.217.059.353.076.193.152.312.291.448.24.238.51.3.872.205a.86.86 0 0 0 .517-.436.752.752 0 0 0 .08-.498c-.064-.453-.33-.782-.724-.897a1.06 1.06 0 0 0-.466 0zm-9.203.005c-.305.096-.533.32-.65.639a1.187 1.187 0 0 0-.06.52c.057.309.31.59.598.667.362.095.632.033.872-.205.14-.136.215-.255.291-.448.055-.136.059-.16.059-.353l.001-.207-.072-.148a.894.894 0 0 0-.565-.472 1.02 1.02 0 0 0-.474.007Zm4.184 2c-.131.071-.223.25-.195.383.031.143.157.288.353.407.105.063.112.072.117.136.004.038-.01.146-.029.243-.02.094-.036.194-.036.222.002.074.07.195.143.253.064.052.076.054.255.059.164.005.198.001.264-.03.169-.082.212-.234.15-.525-.052-.243-.042-.28.087-.355.137-.08.281-.219.324-.314a.365.365 0 0 0-.175-.48.394.394 0 0 0-.181-.033c-.126 0-.207.03-.355.124l-.085.053-.053-.032c-.219-.13-.259-.145-.391-.143a.396.396 0 0 0-.193.032zm.39-2.195c-.373.036-.475.05-.654.086-.291.06-.68.195-.951.328-.94.46-1.589 1.226-1.787 2.114-.04.176-.045.234-.045.53 0 .294.005.357.043.524.264 1.16 1.332 2.017 2.714 2.173.3.033 1.596.033 1.896 0 1.11-.125 2.064-.727 2.493-1.571.114-.226.169-.372.22-.602.039-.167.044-.23.044-.523 0-.297-.005-.355-.045-.531-.288-1.29-1.539-2.304-3.072-2.497a6.873 6.873 0 0 0-.855-.031zm.645.937a3.283 3.283 0 0 1 1.44.514c.223.148.537.458.671.662.166.251.26.508.303.82.02.143.01.251-.043.482-.08.345-.332.705-.672.957a3.115 3.115 0 0 1-.689.348c-.382.122-.632.144-1.525.138-.582-.006-.686-.01-.853-.042-.57-.107-1.022-.334-1.35-.68-.264-.28-.385-.535-.45-.946-.03-.192.025-.509.137-.776.136-.326.488-.73.836-.963.403-.269.934-.46 1.422-.512.187-.02.586-.02.773-.002zm-5.503-11a1.653 1.653 0 0 0-.683.298C5.617.74 5.173 1.666 4.985 2.819c-.07.436-.119 1.04-.119 1.503 0 .544.064 1.24.155 1.721.02.107.031.202.023.208a8.12 8.12 0 0 1-.187.152 5.324 5.324 0 0 0-.949 1.02 5.49 5.49 0 0 0-.94 2.339 6.625 6.625 0 0 0-.023 1.357c.091.78.325 1.438.727 2.04l.13.195-.037.064c-.269.452-.498 1.105-.605 1.732-.084.496-.095.629-.095 1.294 0 .67.009.803.088 1.266.095.555.288 1.143.503 1.534.071.128.243.393.264.407.007.003-.014.067-.046.141a7.405 7.405 0 0 0-.548 1.873c-.062.417-.071.552-.071.991 0 .56.031.832.148 1.279L3.42 24h1.478l-.05-.091c-.297-.552-.325-1.575-.068-2.597.117-.472.25-.819.498-1.296l.148-.29v-.177c0-.165-.003-.184-.057-.293a.915.915 0 0 0-.194-.25 1.74 1.74 0 0 1-.385-.543c-.424-.92-.506-2.286-.208-3.451.124-.486.329-.918.544-1.154a.787.787 0 0 0 .223-.531c0-.195-.07-.355-.224-.522a3.136 3.136 0 0 1-.817-1.729c-.14-.96.114-2.005.69-2.834.563-.814 1.353-1.336 2.237-1.475.199-.033.57-.028.776.01.226.04.367.028.512-.041.179-.085.268-.19.374-.431.093-.215.165-.333.36-.576.234-.29.46-.489.822-.729.413-.27.884-.467 1.352-.561.17-.035.25-.04.569-.04.319 0 .398.005.569.04a4.07 4.07 0 0 1 1.914.997c.117.109.398.457.488.602.034.057.095.177.132.267.105.241.195.346.374.43.14.068.286.082.503.045.343-.058.607-.053.943.016 1.144.23 2.14 1.173 2.581 2.437.385 1.108.276 2.267-.296 3.153-.097.15-.193.27-.333.419-.301.322-.301.722-.001 1.053.493.539.801 1.866.708 3.036-.062.772-.26 1.463-.533 1.854a2.096 2.096 0 0 1-.224.258.916.916 0 0 0-.194.25c-.054.109-.057.128-.057.293v.178l.148.29c.248.476.38.823.498 1.295.253 1.008.231 2.01-.059 2.581a.845.845 0 0 0-.044.098c0 .006.329.009.732.009h.73l.02-.074.036-.134c.019-.076.057-.3.088-.516.029-.217.029-1.016 0-1.258-.11-.875-.295-1.57-.597-2.226-.032-.074-.053-.138-.046-.141.008-.005.057-.074.108-.152.376-.569.607-1.284.724-2.228.031-.26.031-1.378 0-1.628-.083-.645-.182-1.082-.348-1.525a6.083 6.083 0 0 0-.329-.7l-.038-.064.131-.194c.402-.604.636-1.262.727-2.04a6.625 6.625 0 0 0-.024-1.358 5.512 5.512 0 0 0-.939-2.339 5.325 5.325 0 0 0-.95-1.02 8.097 8.097 0 0 1-.186-.152.692.692 0 0 1 .023-.208c.208-1.087.201-2.443-.017-3.503-.19-.924-.535-1.658-.98-2.082-.354-.338-.716-.482-1.15-.455-.996.059-1.8 1.205-2.116 3.01a6.805 6.805 0 0 0-.097.726c0 .036-.007.066-.015.066a.96.96 0 0 1-.149-.078A4.857 4.857 0 0 0 12 3.03c-.832 0-1.687.243-2.456.698a.958.958 0 0 1-.148.078c-.008 0-.015-.03-.015-.066a6.71 6.71 0 0 0-.097-.725C8.997 1.392 8.337.319 7.46.048a2.096 2.096 0 0 0-.585-.041Zm.293 1.402c.248.197.523.759.682 1.388.03.113.06.244.069.292.007.047.026.152.041.233.067.365.098.76.102 1.24l.002.475-.12.175-.118.178h-.278c-.324 0-.646.041-.954.124l-.238.06c-.033.007-.038-.003-.057-.144a8.438 8.438 0 0 1 .016-2.323c.124-.788.413-1.501.696-1.711.067-.05.079-.049.157.013zm9.825-.012c.17.126.358.46.498.888.28.854.36 2.028.212 3.145-.019.14-.024.151-.057.144l-.238-.06a3.693 3.693 0 0 0-.954-.124h-.278l-.119-.178-.119-.175.002-.474c.004-.669.066-1.19.214-1.772.157-.623.434-1.185.68-1.382.078-.062.09-.063.159-.012z",
}


def source_icon(source):
    return (f'<span class="src-icon {"hf" if source == SRC_HF else "ollama"}" title="{source}" aria-label="{source}">'
            f'<svg viewBox="0 0 24 24" aria-hidden="true"><path d="{SOURCE_ICONS[source]}"/></svg></span>')


def model_page(name):
    """The model's page: its Hugging Face repository, or its page in the Ollama library."""
    if name.startswith("hf.co/"):
        return "https://huggingface.co/" + name.removeprefix("hf.co/").split(":")[0]
    base, _, tag = name.partition(":")
    path = base if "/" in base else f"library/{base}"
    return f"{OLLAMA_WEB}/{path}" + (f":{tag}" if tag and tag != "latest" else "")


MODEL_COLUMNS = ("Model", "Kind", "Size", "Details", "Added")  # the Models list, chat, Foundry and image models alike
MODEL_SORT_KEYS = ("name", "kind", "size", "details", "added")  # (what static/app.js sorts each column by)


def _iso_time(text):
    """Seconds since the epoch for Ollama's modified_at (ISO 8601, nanoseconds and an offset), or 0."""
    m = re.match(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)?$", str(text or "").strip())
    if not m:
        return 0.0
    try:
        when = datetime.fromisoformat(m[1] + (m[3] or "").replace("Z", "+00:00"))
    except ValueError:
        return 0.0
    return when.timestamp() + float("0." + (m[2] or "0"))


def model_row_meta(row_id, source, kind, name, size=0, added=0.0, details="", pickable=True):
    """The start of a Models list row: what static/app.js sorts, filters and selects by (the time a model was added
    to the second, though the list shows the day), and the row's tick box."""
    data = {"id": row_id, "source": source, "kind": kind, "name": name.lower(), "size": int(size or 0),
            "added": f"{float(added or 0):.6f}", "details": details.lower()}
    attrs = " ".join(f'data-{k}="{html.escape(str(v))}"' for k, v in data.items())
    box = (f'<input type="checkbox" class="mt-pick" aria-label="Select {html.escape(name)}"'
           f'{"" if pickable else " disabled title=&quot;Not installed&quot;"}>')
    return f'<span class="mt-meta" hidden {attrs}></span><div class="mt-pick-cell">{box}</div>'


def models_head_html():
    """The Models list's heading row: a box that ticks every row shown, and column names that sort (static/app.js)."""
    names = "".join(f'<div class="mt-cell"><button type="button" class="mt-sort" data-key="{k}">{label}'
                    '<span class="mt-arrow" aria-hidden="true"></span></button></div>'
                    for k, label in zip(MODEL_SORT_KEYS, MODEL_COLUMNS))
    return ('<div class="mt-row mt-head"><div class="mt-pick-cell"><input type="checkbox" class="mt-pick-all" '
            f'aria-label="Select every model shown"></div>{names}</div>')


IMAGE_ICON = ('<span class="src-icon img" title="Image model" aria-label="Image model"><svg viewBox="0 0 24 24" '
              'aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
              'stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="9" cy="9" r="2"/>'
              '<path d="m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21"/></svg></span>')


def model_row_html(m):
    d = m.get("details", {})
    source = SRC_HF if m["name"].startswith("hf.co/") else SRC_OLLAMA
    details = " · ".join(x for x in (d.get("parameter_size", ""), d.get("quantization_level", "")) if x)
    cells = [html.escape(str(c)) for c in (m["name"], "Chat", f"{m.get('size', 0) / 1e9:.1f} GB", details,
                                             m.get("modified_at", "")[:10])]
    cells[0] = (f'<span class="mt-model">{source_icon(source)}<a class="mt-model-name" href="{html.escape(model_page(m["name"]))}"'
                f' target="_blank" rel="noopener noreferrer" title="Open this model\'s page">{cells[0]}</a></span>')
    meta = model_row_meta("ollama:" + m["name"], "hf" if source == SRC_HF else "ollama", "chat", m["name"],
                          m.get("size", 0), _iso_time(m.get("modified_at")), details)
    return meta + "".join(f'<div class="mt-cell">{c}</div>' for c in cells)


def delete_model(name, confirmed):
    """Remove a model from Ollama; its files are deleted from disk."""
    if not confirmed:
        return gr.update(), gr.update()
    try:
        r = requests.delete(f"{OLLAMA}/api/delete", json={"model": name}, timeout=60)
    except requests.RequestException:
        msg = f"Could not delete {name}: Ollama is not running. Start it at the top of the page and try again."
        return note_html(msg, "error"), gr.update()
    msg = f"Deleted {name}." if r.ok else response_error(r, f"Deleting {name}")
    return note_html(msg, "" if r.ok else "error"), time.time()


# ---------------------------------------------------------------- chat (saved conversations)
CHATS_DIR = DATA_DIR / "chats"


def content_text(content):
    """Plain text from any chat content shape (string, Gradio content list, or dict)."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or content.get("content") or ""
    if isinstance(content, (list, tuple)):
        return "".join(content_text(c) for c in content)
    return "" if content is None else str(content)


def new_totals():
    return {"replies": 0, "seconds": 0.0, "prompt": 0, "output": 0}


def _fmt_duration(sec):
    """A chat duration: tenths of a second under a minute, then minutes, then hours."""
    if sec < 60:
        return f"{sec:.1f} s"
    m, s = divmod(int(round(sec)), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if h else f"{m} min {s} s"


def chat_totals_md(t):
    if not t["replies"]:
        return "No messages yet."
    return (f"**This chat:** {t['replies']} {'reply' if t['replies'] == 1 else 'replies'} &nbsp;·&nbsp; {_fmt_duration(t['seconds'])} &nbsp;·&nbsp; "
            f"{t['prompt']:,} prompt tokens &nbsp;·&nbsp; {t['output']:,} response tokens &nbsp;·&nbsp; "
            f"{t['prompt'] + t['output']:,} total")


def _chat_path(cid):
    if not cid or not re.fullmatch(r"[\w-]+", cid):
        return None
    return CHATS_DIR / f"{cid}.json"


class ChatIndex:
    """In-memory inverted index over saved chats (title + every message).

    Words map to the chats that contain them; a sorted word list lets each search term match by prefix with a
    binary search, so typing in the search box never re-reads chat files. Updated on save and delete."""
    WORD = re.compile(r"[^\W_]+")  # letters and digits in any script

    def __init__(self):
        self.lock = threading.Lock()
        self.meta = {}        # chat id -> {"id", "title", "updated"}
        self.words = {}       # chat id -> set of words
        self.postings = {}    # word -> set of chat ids
        self.sorted_words = []
        self.dirty = False

    def _tokens(self, chat):
        parts = [chat.get("title", "")]
        for m in chat.get("messages", []):
            parts.append(content_text(m.get("content", "")))
            parts += [a.get("name", "") + " " + a.get("text", "") for a in m.get("attachments", [])]
        return set(self.WORD.findall(" ".join(parts).lower()))

    def _drop(self, cid):
        for w in self.words.pop(cid, ()):
            ids = self.postings.get(w)
            if ids is not None:
                ids.discard(cid)
                if not ids:
                    del self.postings[w]
                    self.dirty = True
        self.meta.pop(cid, None)

    def add(self, chat):
        with self.lock:
            cid = chat["id"]
            self._drop(cid)
            words = self._tokens(chat)
            self.words[cid] = words
            for w in words:
                if w not in self.postings:
                    self.postings[w] = set()
                    self.dirty = True
                self.postings[w].add(cid)
            self.meta[cid] = {"id": cid, "title": chat.get("title") or "New chat", "updated": chat.get("updated", 0)}

    def touch(self, chat):
        with self.lock:
            if chat["id"] in self.meta:
                self.meta[chat["id"]]["updated"] = chat.get("updated", 0)

    def remove(self, cid):
        with self.lock:
            self._drop(cid)

    def build(self):
        for f in CHATS_DIR.glob("*.json") if CHATS_DIR.exists() else []:
            try:
                self.add(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue

    def search(self, query=""):
        """Chats (newest first) containing every term in the query; each term matches word prefixes."""
        with self.lock:
            terms = self.WORD.findall((query or "").lower())
            if not terms:
                ids = set(self.meta)
            else:
                if self.dirty:
                    self.sorted_words = sorted(self.postings)
                    self.dirty = False
                ids = None
                for term in terms:
                    matched = set()
                    i = bisect.bisect_left(self.sorted_words, term)
                    while i < len(self.sorted_words) and self.sorted_words[i].startswith(term):
                        matched |= self.postings[self.sorted_words[i]]
                        i += 1
                    ids = matched if ids is None else ids & matched
                    if not ids:
                        break
            return sorted((self.meta[i] for i in ids or ()), key=lambda c: -c["updated"])


CHAT_INDEX = ChatIndex()


def save_chat(chat, index=True):
    """Write a chat atomically. index=False (used while a reply streams) only refreshes its timestamp."""
    CHATS_DIR.mkdir(exist_ok=True)
    chat["updated"] = time.time()
    path = _chat_path(chat["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(chat, indent=1), encoding="utf-8")
    tmp.replace(path)
    if index:
        CHAT_INDEX.add(chat)
    else:
        CHAT_INDEX.touch(chat)


def load_chat(cid):
    path = _chat_path(cid)
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def delete_chat_file(cid):
    """Permanently delete a saved chat: the file is unlinked, not moved to a trash folder."""
    path = _chat_path(cid)
    if path and path.exists():
        path.unlink()
    if path:
        shutil.rmtree(ATTACH_DIR / cid, ignore_errors=True)  # its attachments are deleted permanently too
    CHAT_INDEX.remove(cid)
    return not (path and path.exists())


def display_messages(chat):
    """Chatbot messages from a saved chat, with the stats line under each reply."""
    out = []
    for m in (chat or {}).get("messages", []):
        text = attachment_markup(m.get("attachments")) + m["content"]
        if m["role"] == "assistant" and m.get("stats"):
            text += "\n\n<sub>" + m["stats"] + "</sub>"
        out.append({"role": m["role"], "content": text})
    return out


def empty_chat(model=None):
    return {"id": None, "title": "", "model": model, "messages": [], "totals": new_totals(), "created": None}


def model_lock(chat):
    """Dropdown state for a chat: locked to its model once it has messages, free for a new chat."""
    model = (chat or {}).get("model")
    if chat and chat.get("messages") and model:
        choices = chat_model_choices()
        if model not in _choice_values(choices):
            choices.append((remote_name(model) or model, model))  # (removed since: still named)
        return gr.update(value=model, choices=choices, interactive=False, label="Model (locked to this chat)")
    return gr.update(interactive=True, label="Model")


def chat_submit(message, chat, model, pending):
    message = (message or "").strip()
    keep = (gr.update(), gr.update(), gr.update())
    if not message and not pending:
        return (gr.update(), chat, gr.update(), gr.update(), gr.update(), gr.update()) + keep
    chat = json.loads(json.dumps(chat or empty_chat()))
    if not (chat.get("messages") and chat.get("model")) and not model:
        return (gr.update(), chat, display_messages(chat) + [
            {"role": "assistant", "content": "Choose a model above first."}], gr.update(), gr.update(), gr.update()) + keep
    new = chat["id"] is None
    if new:
        chat["id"] = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex()
        chat["created"] = time.time()
        title = re.sub(r"[*_`#>\[\]]+", "", message).strip() or (pending[0]["name"] if pending else "New chat")
        chat["title"] = (title[:48].rstrip() + "...") if len(title) > 48 else title
    if not chat["messages"] or not chat.get("model"):
        chat["model"] = model
    user_msg = {"role": "user", "content": message}
    if pending:
        user_msg["attachments"] = _attach_to_chat(pending, chat["id"])
    chat["messages"].append(user_msg)
    save_chat(chat)
    cleared = ([], "", gr.update(visible=False))
    if new:
        return ("", chat, display_messages(chat), time.time(), chat["id"], model_lock(chat)) + cleared
    return ("", chat, display_messages(chat), gr.update(), gr.update(), model_lock(chat)) + cleared


TYPING = '<span class="typing"><i></i><i></i><i></i></span>'
CHAT_KEEP_ALIVE = "3m"  # keep the model loaded between chat messages, then free the memory


def chat_model_choices():
    """(label, value) for the chat's model menu: the models in Ollama, then those added from Foundry or another
    service (valued as on the Scan tab, "remote:<name>")."""
    return [(n, n) for n in model_names()] + remote_choices()


def remote_chat_request(target, msgs):
    """(url, headers, body) of a streaming chat request to an external model: chat completions, or Messages for
    Claude on Foundry. Sampling settings are left to the service; the reply's length to it too, unless the model
    was saved with a limit."""
    url, headers, body = remote_request(target)
    if is_anthropic(target["url"]):
        system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
        body["messages"] = [{"role": m["role"], "content": m["content"]} for m in msgs if m["role"] != "system"]
        if system:
            body["system"] = system
        return url, headers, dict(body, stream=True)
    body = {"model": target["model"], "messages": [{"role": m["role"], "content": m["content"]} for m in msgs],
            **(target.get("extra") or {}), "stream": True}
    if target.get("max_tokens") and "max_tokens" not in (target.get("suppressed") or []):
        body["max_tokens"] = target["max_tokens"]
    return url, headers, body


def remote_chat_stream(target, msgs):
    """Yield ("text", piece) as an external model's reply arrives, then ("usage", (prompt, output tokens)) if the
    service reports them. Raises RemoteChatError with the service's own message."""
    url, headers, body = remote_chat_request(target, msgs)
    claude = is_anthropic(target["url"])
    with requests.post(url, headers=headers, json=body, stream=True, timeout=(10, 600), allow_redirects=False) as r:
        if not r.ok:
            raise RemoteChatError(f"{_host(url)} answered with HTTP {r.status_code}: {_api_error(r)[0]}")
        p_tok = o_tok = 0
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if ev.get("error"):
                err = ev["error"]
                raise RemoteChatError(str(err.get("message") if isinstance(err, dict) else err)[:300])
            if claude:
                if ev.get("type") == "message_start":
                    p_tok = ((ev.get("message") or {}).get("usage") or {}).get("input_tokens", 0)
                elif ev.get("type") == "content_block_delta" and (ev.get("delta") or {}).get("type") == "text_delta":
                    yield "text", ev["delta"].get("text", "")
                elif ev.get("type") == "message_delta":
                    o_tok = (ev.get("usage") or {}).get("output_tokens", o_tok)
                continue
            for choice in ev.get("choices") or []:
                piece = (choice.get("delta") or {}).get("content")
                if piece:
                    yield "text", piece
            if isinstance(ev.get("usage"), dict):
                p_tok = ev["usage"].get("prompt_tokens", p_tok)
                o_tok = ev["usage"].get("completion_tokens", o_tok)
        if p_tok or o_tok:
            yield "usage", (p_tok or 0, o_tok or 0)


class RemoteChatError(Exception):
    pass


def _remote_chat_respond(chat, value):
    """chat_respond for a model added from Foundry or another service."""
    name = remote_name(value)
    target = remote_target(name)
    msgs, skipped = api_messages(chat, vision=False)
    reply = {"role": "assistant", "content": TYPING, "stats": "", "model": value}
    chat["messages"].append(reply)
    yield chat, display_messages(chat), gr.update(visible=False), gr.update(visible=True), gr.update()
    answer, usage, first_token, last, last_save, t0 = "", None, None, 0.0, time.time(), time.time()
    try:
        if not target:
            raise RemoteChatError(f"{name} is no longer on the Models tab. Add it again to chat with it.")
        for kind, piece in remote_chat_stream(target, msgs):
            if kind == "usage":
                usage = piece
                continue
            first_token = first_token or time.time()
            answer += piece
            if time.time() - last > 0.1:
                last = time.time()
                reply["content"] = answer or TYPING
                if time.time() - last_save > 2:
                    last_save = time.time()
                    save_chat(chat, index=False)
                yield chat, display_messages(chat), gr.update(), gr.update(), gr.update()
    except RemoteChatError as e:
        answer += f"\n\nError: {e}"
    except requests.RequestException as e:
        answer += f"\n\nError: could not reach {_host((target or {}).get('url', ''))}: {type(e).__name__}"
    wall = time.time() - t0
    parts = [_fmt_duration(wall)]
    if first_token:
        parts.append(f"{_fmt_duration(first_token - t0)} to first token")
    if usage:
        p_tok, o_tok = usage
        parts.append(f"{p_tok:,} prompt + {o_tok:,} response tokens")
        t = chat["totals"]
        chat["totals"] = {"replies": t["replies"] + 1, "seconds": t["seconds"] + wall,
                          "prompt": t["prompt"] + p_tok, "output": t["output"] + o_tok}
    parts.append(html.escape(f"{name} ({target['model']})" if target else name))  # (stats are HTML)
    if skipped:
        parts.append("images not sent: images go to models in Ollama only")
    reply["content"] = answer or "*No response.*"
    reply["stats"] = " &nbsp;·&nbsp; ".join(parts)
    save_chat(chat)
    yield chat, display_messages(chat), gr.update(visible=True), gr.update(visible=False), chat_totals_md(chat["totals"])


def chat_respond(chat):
    """Stream the chat model's reply, with timing and token usage under the reply. Saves the chat as it goes."""
    if not chat or not chat["messages"] or chat["messages"][-1]["role"] != "user" or not chat.get("model"):
        yield chat, gr.update(), gr.update(), gr.update(), gr.update()
        return
    model = chat["model"]
    if remote_name(model):  # a model added from Foundry or another service: no memory to share with a scan
        yield from _remote_chat_respond(chat, model)
        return
    scanning = scanning_model()
    if scanning and _model_tag(model) != scanning:
        # Only one model fits in memory at a time; loading this one would unload the scan's model mid-scan.
        chat["messages"].append({"role": "assistant", "model": model, "stats": "Not sent", "content":
                                 f"A scan is using {scanning}, so chatting with {model} now would unload it from "
                                 f"memory and slow the scan down. Chat with {scanning}, or send this again once the "
                                 "scan finishes."})
        save_chat(chat)
        yield chat, display_messages(chat), gr.update(visible=True), gr.update(visible=False), gr.update()
        return
    has_images = any(a["kind"] == "image" for m in chat["messages"] for a in m.get("attachments", []))
    msgs, skipped_images = api_messages(chat, vision=has_images and "vision" in model_capabilities(model))
    reply = {"role": "assistant", "content": "", "stats": "", "model": model}
    chat["messages"].append(reply)
    reply["content"] = TYPING
    yield chat, display_messages(chat), gr.update(visible=False), gr.update(visible=True), gr.update()
    answer, last, last_save, final, first_token = "", 0.0, time.time(), {}, None
    t0 = time.time()
    try:
        keep_alive = -1 if scanning else CHAT_KEEP_ALIVE  # (chatting with the scan's model must not shorten its stay)
        with requests.post(f"{OLLAMA}/api/chat", json={"model": model, "messages": msgs, "stream": True,
                                                        "keep_alive": keep_alive},
                           stream=True, timeout=(10, 1800)) as r:
            if not r.ok:
                body = " ".join(ln.decode("utf-8", "replace") if isinstance(ln, bytes) else ln
                                for ln in r.iter_lines() if ln).strip()
                try:
                    detail = json.loads(body)["error"]
                except (ValueError, KeyError, TypeError):
                    detail = f"Ollama answered with HTTP {r.status_code}" + (f": {body[:500]}" if body else "")
                answer += f"\n\nError: {readable_ollama_error(detail)}"
            for line in r.iter_lines() if r.ok else ():
                if not line:
                    continue
                ev = json.loads(line)
                if "error" in ev:
                    answer += f"\n\nError: {readable_ollama_error(ev['error'])}"
                    break
                msg = ev.get("message", {})
                if msg.get("content") or msg.get("thinking"):
                    first_token = first_token or time.time()
                answer += msg.get("content", "")
                if ev.get("done"):
                    final = ev
                if time.time() - last > 0.1:
                    last = time.time()
                    reply["content"] = answer or TYPING
                    reply["stats"] = ""
                    if time.time() - last_save > 2:
                        last_save = time.time()
                        save_chat(chat, index=False)
                    yield chat, display_messages(chat), gr.update(), gr.update(), gr.update()
    except Exception as e:
        answer += f"\n\nError: {readable_ollama_error(e)}"
    wall = time.time() - t0
    parts = [_fmt_duration(wall)]
    if final:
        ns = 1e9
        p_tok, o_tok = final.get("prompt_eval_count", 0), final.get("eval_count", 0)
        load = final.get("load_duration", 0) / ns
        if load >= 0.5:
            parts.append(f"{_fmt_duration(load)} model load")
        if first_token:
            parts.append(f"{_fmt_duration(first_token - t0)} to first token")
        parts.append(f"{p_tok:,} prompt + {o_tok:,} response tokens")
        if final.get("eval_duration"):
            parts.append(f"{o_tok / (final['eval_duration'] / ns):.1f} tokens/s")
        t = chat["totals"]
        chat["totals"] = {"replies": t["replies"] + 1, "seconds": t["seconds"] + wall,
                          "prompt": t["prompt"] + p_tok, "output": t["output"] + o_tok}
    parts.append(model)
    if skipped_images:
        parts.append("images not sent: this model has no vision support")
    reply["content"] = answer or "*No response.*"
    reply["stats"] = " &nbsp;·&nbsp; ".join(_e for _e in parts)
    save_chat(chat)
    yield chat, display_messages(chat), gr.update(visible=True), gr.update(visible=False), chat_totals_md(chat["totals"])


def chat_stopped(chat):
    """After Stop: keep what was generated so far and mark it as stopped."""
    if chat and chat["messages"] and chat["messages"][-1]["role"] == "assistant":
        m = chat["messages"][-1]
        if m["content"] == TYPING:
            m["content"] = "*Stopped.*"
        m["stats"] = "Stopped"
        save_chat(chat)
    return gr.update(visible=True), gr.update(visible=False), chat, display_messages(chat)


def open_chat(cid):
    chat = load_chat(cid)
    if not chat:
        return empty_chat(), [], gr.update(), "This chat no longer exists.", time.time(), None
    return (chat, display_messages(chat), model_lock(chat), chat_totals_md(chat.get("totals", new_totals())),
            time.time(), chat["id"])


def start_new_chat():
    return empty_chat(), [], "No messages yet.", time.time(), None, model_lock(None)


def remove_chat(cid, confirmed, current):
    if not confirmed:
        return current, gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
    delete_chat_file(cid)
    if current and current.get("id") == cid:
        return empty_chat(), [], "No messages yet.", time.time(), None, model_lock(None)
    return current, gr.update(), gr.update(), time.time(), gr.update(), gr.update()


# ---------------------------------------------------------------- chat attachments
ATTACH_DIR = DATA_DIR / "attachments"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
DOC_EXTS = {".pdf", ".docx"}
TEXT_EXTS = {".txt", ".md", ".csv", ".tsv", ".json", ".jsonl", ".yaml", ".yml", ".xml", ".html", ".htm", ".log", ".ini",
             ".toml", ".cfg", ".conf", ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cs",
             ".go", ".rs", ".rb", ".php", ".sh", ".bash", ".ps1", ".sql", ".css", ".swift", ".kt", ".lua", ".r", ".tex"}
ATTACH_TYPES = sorted(IMAGE_EXTS | DOC_EXTS | TEXT_EXTS)
DOC_TYPES = sorted(DOC_EXTS | TEXT_EXTS)
MAX_ATTACH_CHARS = 24000  # per file; the model's context window is limited, so long files are truncated


def _human_size(n):
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{max(1, round(n / 1e3))} KB"


def extract_text(path):
    ext = path.suffix.lower()
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
    if ext == ".docx":
        import docx
        return "\n".join(p.text for p in docx.Document(str(path)).paragraphs)
    return path.read_text(encoding="utf-8", errors="replace")


def add_attachments(files, pending, model=None):
    """Stage uploaded files for the next message. Text is extracted now so problems show before sending."""
    pending = list(pending or [])
    errors = []
    vision = bool(model) and "vision" in model_capabilities(model)
    staging = ATTACH_DIR / "staging"
    staging.mkdir(parents=True, exist_ok=True)
    for f in files or []:
        src = Path(f if isinstance(f, str) else getattr(f, "name", ""))
        ext = src.suffix.lower()
        name = src.name.split("/")[-1]
        if ext not in IMAGE_EXTS | DOC_EXTS | TEXT_EXTS:
            errors.append(f"{name}: unsupported file type")
            continue
        if ext in IMAGE_EXTS and not vision:
            errors.append(f"{name}: this model can't view images. Documents and text files still work.")
            continue
        dest = staging / f"{os.urandom(4).hex()}-{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}"
        shutil.copyfile(src, dest)
        item = {"name": name, "kind": "image" if ext in IMAGE_EXTS else "text", "path": str(dest), "size": dest.stat().st_size}
        if item["kind"] == "text":
            try:
                text = extract_text(dest).strip()
            except Exception as e:
                errors.append(f"{name}: could not read ({e})")
                dest.unlink(missing_ok=True)
                continue
            if not text:
                errors.append(f"{name}: no readable text (scanned PDFs need OCR)")
                dest.unlink(missing_ok=True)
                continue
            item["truncated"] = len(text) > MAX_ATTACH_CHARS
            item["text"] = text[:MAX_ATTACH_CHARS]
        pending.append(item)
    return pending, attachments_html(pending, errors), gr.update(visible=bool(pending))


def attachments_html(pending, errors=()):
    chips = []
    for a in pending or []:
        if a["kind"] == "image":
            thumb = f'<img src="/gradio_api/file={html.escape(a["path"])}" alt="">'
        else:
            thumb = '<span class="chip-doc"></span>'
        extra = " · truncated" if a.get("truncated") else ""
        chips.append(f'<span class="attach-chip">{thumb}<span class="chip-name">{html.escape(a["name"])}</span>'
                     f'<span class="chip-size">{_human_size(a["size"])}{extra}</span></span>')
    errs = "".join(f'<div class="note-line error">{html.escape(e)}</div>' for e in errors)
    return (f'<div class="attach-chips">{"".join(chips)}</div>' if chips else "") + errs


def clear_attachments(pending):
    for a in pending or []:
        Path(a["path"]).unlink(missing_ok=True)
    return [], "", gr.update(visible=False)


def _attach_to_chat(pending, cid):
    folder = ATTACH_DIR / cid
    folder.mkdir(parents=True, exist_ok=True)
    stored = []
    for a in pending:
        src = Path(a["path"])
        if not src.exists():
            continue
        dest = folder / src.name
        src.replace(dest)
        stored.append({**a, "path": str(dest)})
    return stored


def attachment_markup(attachments):
    parts = []
    for a in attachments or []:
        if a["kind"] == "image":
            parts.append(f'<img class="attach-img" src="/gradio_api/file={html.escape(a["path"])}" alt="{html.escape(a["name"])}">')
        else:
            parts.append(f'<span class="attach-chip in-message"><span class="chip-doc"></span><span class="chip-name">'
                         f'{html.escape(a["name"])}</span><span class="chip-size">{_human_size(a["size"])}</span></span>')
    return f'<div class="attach-row">{"".join(parts)}</div>' if parts else ""


def attach_state(model):
    """Documents can be attached for any model; images only for models that can see them (vision)."""
    vision = bool(model) and "vision" in model_capabilities(model)
    return gr.update(file_types=ATTACH_TYPES if vision else DOC_TYPES,
                     elem_classes=["attach-btn"] if vision else ["attach-btn", "docs-only"])


def model_capabilities(model):
    if remote_name(model):
        return []  # (an external model: Ollama doesn't know it)
    try:
        return requests.post(f"{OLLAMA}/api/show", json={"model": model}, timeout=10).json().get("capabilities", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []


def api_messages(chat, vision):
    """Messages for Ollama: attached text is inlined; images are sent only to models that can see them."""
    msgs, skipped = [], []
    for m in chat["messages"]:
        content = content_text(m["content"])
        images = []
        for a in m.get("attachments", []):
            if a["kind"] == "text":
                note = " (truncated)" if a.get("truncated") else ""
                content += f"\n\n[Attached file: {a['name']}{note}]\n{a.get('text', '')}"
            elif vision:
                try:
                    images.append(base64.b64encode(Path(a["path"]).read_bytes()).decode())
                except OSError:
                    skipped.append(a["name"])
            else:
                skipped.append(a["name"])
                content += f"\n\n[An image named {a['name']} was attached, but this model cannot view images.]"
        msg = {"role": m["role"], "content": content}
        if images:
            msg["images"] = images
        msgs.append(msg)
    return msgs, skipped


# ---------------------------------------------------------------- model search
def repo_from_text(text):
    text = re.sub(r"^https?://(www\.)?(huggingface\.co|hf\.co)/", "", (text or "").strip())
    text = re.sub(r"^(huggingface\.co|hf\.co)/", "", text)
    return text.split("/blob/")[0].split("/tree/")[0].split(":")[0].strip("/")


def ollama_name_from_text(text):
    text = re.sub(r"^https?://(www\.)?ollama\.com/(library/)?", "", (text or "").strip())
    return text.split("/tags")[0].strip("/")


PLEASE_CHOOSE = ("Please choose", "")
LOADING = ("...", "")
UNCENSORED_RE = re.compile(r"abliterat|uncensor|heretic|obliterat", re.I)
_ollama_meta = {}


def search_error(e, where):
    """A failed search in words: what went wrong and what to do, not the library's exception text."""
    code = e.response.status_code if isinstance(e, requests.HTTPError) and e.response is not None else None
    if code is None and (m := re.search(r"\bHTTP (\d{3})\b", str(e))):
        code = int(m.group(1))
    if code:
        if code == 429:
            return f"{where} is limiting searches right now. Wait a minute and search again."
        return f"{where} answered the search with an error (HTTP {code}). Try again in a moment."
    if isinstance(e, (requests.ConnectionError, requests.Timeout)):
        return f"Couldn't reach {where}. Check the internet connection and search again."
    return f"The search failed: {e}"


def note_html(text, kind=""):
    """Status line under the search fields. kind: '', 'loading', 'error'."""
    spinner = '<span class="spinner"></span>' if kind == "loading" else ""
    return f'<div class="note-line {kind}">{spinner}{html.escape(text)}</div>' if text else ""


_hf_size_cache = {}


def hf_download_size(repo):
    """GB of the version this PC would actually download from a repository, 0.0 if it can't be worked out.

    Not the repository's total, and not Hugging Face's own totalFileSize either: that one reports the
    full-precision file, so a 27B repo would read 53.8 GB next to versions that run here perfectly well."""
    if repo not in _hf_size_cache:
        try:
            opts = hf_versions(repo)
            usable = [o for o in opts if runs_in_ollama(o[1])] or opts
            best = best_version(usable)
            _hf_size_cache[repo] = next((size for size, tag in usable if tag == best), 0.0)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
            return 0.0  # not remembered: a refused or failed lookup is tried again next time
    return _hf_size_cache[repo]


def hf_find_repos(query):
    """([{id, size, gated, private}], cleaned query) for the GGUF repositories matching a search.

    expand[] is what makes Hugging Face report gated; the default search returns neither that nor any usable size.
    Sizes need one file listing per repository, so they are fetched together and remembered."""
    q = repo_from_text(query)
    if "/" in q and q.lower().endswith("gguf"):
        return [{"id": q, "size": hf_download_size(q), "gated": False, "private": False}], q
    res = hf_api_get(f"{HF_API}/models", timeout=15, headers=hf_headers(), params={
        "search": q.split("/")[-1], "filter": "gguf", "sort": "downloads", "limit": 25,
        "expand[]": ["gated", "private"]})
    res.raise_for_status()
    found = res.json()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        sizes = list(pool.map(hf_download_size, [m["id"] for m in found]))
    return [{"id": m["id"], "size": size, "gated": bool(m.get("gated")), "private": bool(m.get("private"))}
            for m, size in zip(found, sizes)], q


def hf_repo_marks(repo):
    """What follows a repository's name in the list: its size, how access is restricted, how it was modified.

    Each part is separated by a run of spaces, which static/app.js turns into muted meta on the right of the row.
    A token is what makes private and gated repositories appear in search at all, so they are marked to explain
    why a download may still need conditions accepted on Hugging Face first."""
    out = f"   {repo['size']:.1f} GB" if repo.get("size") else ""
    limits = [word for word, on in (("private", repo.get("private")), ("gated", repo.get("gated"))) if on]
    if limits:
        out += f"   ({', '.join(limits)})"
    if UNCENSORED_RE.search(repo["id"]):
        out += "   (modified: abliterated / uncensored)"
    return out


# The quantization at the end of a GGUF filename, with any prefix it carries: Q4_K_M, IQ3_XS, UD-Q5_K_XL, BF16, and
# repository-specific ones such as PQ2_0 or PTQ1_0. It must follow a separator, so "PQ2_0" is never read as "Q2_0".
QUANT_IN_NAME = re.compile(r"(?:^|[-_.])((?:UD-)?[A-Za-z]{0,3}(?:Q\d[\w.]*|BF16|F16|F32|FP16|MXFP4[\w.]*))\.gguf$", re.I)
SHARD_IN_NAME = re.compile(r"-\d{5}-of-\d{5}")
NOT_A_MODEL = ("mmproj", "imatrix", "mtp")  # companion files, not models to run
CANNOT_LOAD = "Ollama can't load this format"  # exact text app.js matches to grey out a version and swap in the icon

# The quantizations Ollama's own llama.cpp can load. Repositories also ship formats that only their authors' build
# can run (Prism's PQ2_0, PTQ1_0, Q2_g64, dspark-*); those are listed but marked, because Ollama cannot load them.
STANDARD_QUANT = re.compile(r"^(?:UD-)?(?:F16|F32|BF16|FP16|Q4_[01]|Q5_[01]|Q8_0|Q[2-8]_K(?:_[SMLXsmlx]{1,2})?"
                            r"|IQ[1-4]_(?:XXS|XS|S|M|NL)(?:_XL)?|TQ[12]_0|MXFP4(?:_MOE)?)$", re.I)


def runs_in_ollama(tag):
    return bool(STANDARD_QUANT.match(tag.split(":", 1)[-1]))


def hf_gguf_catalog(repo):
    """([(tag, path, size)] of runnable GGUF files, [(path, size)] of image projectors) in a Hugging Face repo.

    A file's tag is what tells it apart from the others in the repo, so it matches what the repository shows:
    Q4_K_M, UD-Q5_K_XL, PQ2_0, dspark-bf16. Repositories name their files differently, so the shared part of the
    names is dropped rather than guessing which part is the quantization."""
    res = hf_api_get(f"{HF_API}/models/{repo_from_text(repo)}/tree/main", params={"recursive": "true"},
                     headers=hf_headers(), timeout=30)
    _check_response(res, f"Listing files of {repo}")
    ggufs = [(e["path"], int(e.get("size") or 0)) for e in res.json()
             if e.get("path", "").lower().endswith(".gguf") and not SHARD_IN_NAME.search(e["path"].lower())]
    models = [g for g in ggufs if not any(k in g[0].lower() for k in NOT_A_MODEL)]
    projectors = [g for g in ggufs if "mmproj" in g[0].lower()]
    stems = [path.rsplit("/", 1)[-1][:-5] for path, _ in models]
    shared = os.path.commonprefix(stems) if len(stems) > 1 else ""
    cut = max(shared.rfind(c) for c in "-_.")
    shared = shared[:cut + 1] if cut >= 0 else ""
    catalog = []
    for (path, size), stem in zip(models, stems):
        tag = stem[len(shared):] if shared else ""
        if not tag:  # one file, or a name that is all shared: fall back to the quantization in it
            m = QUANT_IN_NAME.search(f"{stem}.gguf")
            tag = m.group(1) if m else stem
        catalog.append((tag, path, size))
    return catalog, projectors


_hf_meta = {}


def _short_count(n):
    return f"{n / 1e6:.1f}M".replace(".0M", "M") if n >= 1e6 else f"{n / 1e3:.0f}k" if n >= 1000 else str(n)


def hf_repo_info(repo):
    """What Hugging Face says about a repository: base model, licence, downloads, likes. {} if it can't be read."""
    repo = repo_from_text(repo)
    if repo not in _hf_meta:
        try:
            d = hf_api_get(f"{HF_API}/models/{repo}", headers=hf_headers(), timeout=15).json()
            card = d.get("cardData") or {}
            base = card.get("base_model")
            _hf_meta[repo] = {"base": (base[0] if isinstance(base, list) else base) or "",
                              "license": card.get("license") or "", "downloads": d.get("downloads") or 0,
                              "likes": d.get("likes") or 0, "gated": bool(d.get("gated")),
                              "private": bool(d.get("private"))}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            _hf_meta[repo] = {}
    return _hf_meta[repo]


def hf_versions(repo):
    """[(size_gb, tag)] for single-file GGUF versions in a Hugging Face repo."""
    sizes = {}
    for tag, _, size in hf_gguf_catalog(repo)[0]:
        sizes.setdefault(tag, size / 1e9)
    return sorted((size, tag) for tag, size in sizes.items())


def ollama_find(query):
    q = ollama_name_from_text(query).split(":")[0]
    page = requests.get(f"{OLLAMA_WEB}/search", params={"q": q}, timeout=15)
    page.raise_for_status()
    results = []
    for li in re.findall(r"<li[^>]*>(.*?)</li>", page.text, re.S):
        m = re.search(r'href="/library/([^"/:]+)"', li)
        if not m:
            continue
        desc = re.search(r"<p[^>]*break-words[^>]*>(.*?)</p>", li, re.S)
        caps = re.findall(r'bg-indigo-50[^>]*>\s*([^<]+?)\s*<', li)
        pulls = re.search(r"<span\s*>([\d.,]+[KMB]?)</span>\s*<span[^>]*>&nbsp;Pulls", li)
        results.append({"name": m.group(1), "desc": html.unescape(desc.group(1).strip()) if desc else "",
                        "caps": caps, "pulls": pulls.group(1) if pulls else ""})
    results.sort(key=lambda r: r["name"] != q.lower())  # exact match first, otherwise keep Ollama's ranking
    _ollama_meta.update({r["name"]: r for r in results})
    return results, q


def ollama_versions(name):
    """[(size_gb, tag)] for locally runnable tags of an Ollama library model."""
    name = ollama_name_from_text(name).split(":")[0]
    page = requests.get(f"{OLLAMA_WEB}/library/{name}/tags", timeout=15)
    page.raise_for_status()
    opts = {}
    for tag, size, unit in re.findall(
            r'href="/library/([^"]+)" class="md:hidden.*?font-mono">\s*\w+\s*</span>\s*•\s*([\d.]+)\s*([KMG])B', page.text, re.S):
        if "mlx" not in tag:  # MLX builds only run on Apple Silicon
            opts.setdefault(tag, float(size) * {"K": 1e-6, "M": 1e-3, "G": 1}[unit])
    return sorted((size, tag) for tag, size in opts.items())


def best_version(opts):
    """Largest version that fits the VRAM budget; otherwise the smallest available."""
    fitting = [o for o in opts if o[0] <= VRAM_BUDGET_GB]
    if fitting:
        top = max(size for size, _ in fitting)
        return min((t for size, t in fitting if size == top), key=lambda t: (not t.endswith(":latest"), len(t)))
    return opts[0][1] if opts else ""


def loading_screen(title, detail=""):
    return gr.update(visible=True, value=(
        f'<div class="ls-inner"><div class="ls-spinner"></div><div class="ls-title">{html.escape(title)}</div>'
        f'<div class="ls-detail">{html.escape(detail)}</div></div>'))


def external_menus():
    """The Scan tab's model menu after external models were added or removed (what is chosen in it stays)."""
    return gr.update(choices=scan_model_choices()[0])


def source_changed(source):
    ph = "qwen3, llama3.2, gemma3" if source == SRC_OLLAMA else "Qwen3.8-27B, or a Hugging Face link"
    label = "Model" if source == SRC_OLLAMA else "Repository"
    return (gr.update(placeholder=ph, value=""), gr.update(choices=[PLEASE_CHOOSE], value="", label=label,
                                                           interactive=False),
            gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), "", gr.update(interactive=False))


def search_models(source, query):
    """Search, then ask the user to choose a repository/model. Downloads stay disabled until both fields are set."""
    where = "the Ollama library" if source == SRC_OLLAMA else "Hugging Face"
    no_version = gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False)
    hide = gr.update(visible=False)
    if not (query or "").strip():
        yield gr.update(), gr.update(), note_html("Enter a model name to search.", "error"), gr.update(interactive=False), hide
        return
    yield (gr.update(choices=[LOADING], value="", interactive=False), no_version, "", gr.update(interactive=False),
           loading_screen(f"Searching {where}", f"Looking for \"{query.strip()}\""))
    try:
        if source == SRC_OLLAMA:
            results, q = ollama_find(query)
            choices = [(f"{r['name']}   {r['pulls']} pulls" + (f"   {', '.join(r['caps'])}" if r["caps"] else ""),
                        r["name"]) for r in results]
            found = f"Found {len(results)} models in the Ollama library. Choose one to see its versions."
        else:
            repos, q = hf_find_repos(query)
            choices = [(r["id"] + hf_repo_marks(r), r["id"]) for r in repos]
            found = f"Found {len(repos)} GGUF repositories, sorted by downloads. Choose one to see its versions."
            if "/" in q and not q.lower().endswith("gguf"):
                found = f"{q} is not in GGUF format, so these are converted versions of it. " + found
    except Exception as e:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), no_version,
               note_html(search_error(e, "Hugging Face" if source != SRC_OLLAMA else "the Ollama library"), "error"),
               gr.update(interactive=False), hide)
        return
    if not choices:
        msg = (f"No models named \"{q}\" found in the Ollama library." if source == SRC_OLLAMA else
               f"No GGUF versions of \"{q}\" found on Hugging Face. Ollama can only import GGUF models.")
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), no_version, note_html(msg, "error"),
               gr.update(interactive=False), hide)
        return
    yield (gr.update(choices=[PLEASE_CHOOSE] + choices, value="", interactive=True), no_version,
           note_html(found), gr.update(interactive=False), hide)


def list_versions(source, repo):
    """Load the versions of the chosen repository/model, describe it, and pick the best one this PC can run."""
    hide = gr.update(visible=False)
    if not repo:
        yield gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), "", gr.update(interactive=False), hide
        return
    yield (gr.update(choices=[LOADING], value="", interactive=False), "", gr.update(interactive=False),
           loading_screen("Loading versions", repo))
    projectors, about = [], []
    try:
        if source == SRC_OLLAMA:
            opts = ollama_versions(repo)
            desc = _ollama_meta.get(repo, {}).get("desc", "")
            about = [desc] if desc else []
        else:
            catalog, projectors = hf_gguf_catalog(repo)
            sizes = {}
            for tag, _, size in catalog:
                sizes.setdefault(tag, size / 1e9)
            opts = sorted((size, tag) for tag, size in sizes.items())
            info = hf_repo_info(repo)
            gated = ("Gated: accept this model's conditions on its Hugging Face page" +
                     ("." if hf_token() else ", then add a token with the gear above.")) if info.get("gated") else ""
            about = ["Private: only your Hugging Face account can see this repository." if info.get("private") else "",
                     gated,
                     f"Based on {info['base'].split('/')[-1]}." if info.get("base") else "",
                     f"{info['license']} licence." if info.get("license") else "",
                     f"{_short_count(info['downloads'])} downloads on Hugging Face." if info.get("downloads") else "",
                     "Sees images (the repository includes a vision projector)." if projectors else ""]
    except Exception as e:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False),
               note_html(f"Could not list versions: {e}", "error"), gr.update(interactive=False), hide)
        return
    if not opts:
        msg = ("No downloadable versions found (cloud-only models can't run locally)." if source == SRC_OLLAMA else
               "This repository has no single-file GGUF models Ollama can pull.")
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), note_html(msg, "error"),
               gr.update(interactive=False), hide)
        return
    # Ollama's own library only lists models it can run; Hugging Face repositories also hold other formats.
    check_format = source != SRC_OLLAMA
    usable = [o for o in opts if runs_in_ollama(o[1])] if check_format else list(opts)
    best = best_version(usable or opts)  # never recommend a format Ollama can't load
    choices = [PLEASE_CHOOSE] + [
        (f"{tag.split(':', 1)[-1]}   " + (fit_breakdown(size) if not check_format or runs_in_ollama(tag)
                                          else f"{size:.1f} GB   {CANNOT_LOAD}")
         + ("   (Recommended)" if tag == best else ""), tag) for size, tag in opts]
    size = next(sz for sz, t in opts if t == best)
    short = best.split(":", 1)[-1]
    if not usable:
        why = (f"Ollama can't load any version in this repository, so none will run here. {short} is selected only "
               "so you can try it.")
    elif size <= VRAM_BUDGET_GB:
        why = (f"Recommended: {short} ({size:.1f} GB), the largest version that fits your {VRAM_BUDGET_GB} GB of "
               "video memory, so it runs fully on the GPU.")
    else:
        why = (f"No version fits your {VRAM_BUDGET_GB} GB of video memory, so the smallest Ollama can load "
               f"({short}, {size:.1f} GB) is selected; it runs partly in system memory and is slower.")
    skipped = [t for _, t in opts if check_format and not runs_in_ollama(t)]
    if skipped:
        why += (f" {', '.join(skipped[:6])} " + ("is" if len(skipped) == 1 else "are") + " in a format Ollama "
                "cannot load; running those needs the llama.cpp build from the model's authors.")
    yield (gr.update(choices=choices, value=best, interactive=True),
           note_html(" ".join([p for p in about if p] + [why])), gr.update(interactive=True), hide)


def version_changed(repo, version):
    return gr.update(interactive=bool(repo and version))


# ---------------------------------------------------------------- downloads (background, resumable)
DOWNLOADS_FILE = DATA_DIR / "downloads.json"
_downloads = {}  # ref -> {"state", "msg", "done", "total", "cancel", "pause", "running"}
_dl_lock = threading.Lock()
_dl_finished = {"count": 0}
ACTIVE = ("queued", "downloading", "waiting", "paused")
DONE_VISIBLE_SECS = 30  # finished downloads stay in the list this long
_priority = {"ref": None}


def _yield_to_priority(ref):
    """True while another download has priority and is still running."""
    p = _priority["ref"]
    other = _downloads.get(p, {})
    return bool(p and p != ref and other.get("state") in ACTIVE and not other.get("pause"))


def _should_stop(ref, d):
    return d["cancel"] or d.get("pause") or _yield_to_priority(ref)


def _pending():
    """[(ref, paused)] for downloads to continue after a restart."""
    try:
        entries = json.loads(DOWNLOADS_FILE.read_text())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return []
    if not isinstance(entries, list):
        return []
    return [(e, False) if isinstance(e, str) else (e["ref"], bool(e.get("paused"))) for e in entries]


class PermanentDownloadError(Exception):
    """The download can't succeed as requested (missing file, rejected request), so retrying won't help."""


def response_error(response, operation):
    """The server's own explanation for a failed request, e.g. 'Pulling x failed (HTTP 404): not found'."""
    detail = ""
    try:
        payload = response.json()
        detail = str(payload.get("error") or payload.get("message") or "") if isinstance(payload, dict) else str(payload or "")
    except ValueError:
        detail = (response.text or "").strip()
    detail = re.sub(r"\s+", " ", detail).strip()[:500]
    return f"{operation} failed (HTTP {response.status_code})" + (f": {detail}" if detail else "")


def _check_response(response, operation):
    """4xx means the request itself is wrong and fails for good; 5xx, network errors and 429 (Hugging Face asking us to
    slow down) are retried."""
    if 400 <= response.status_code < 500 and response.status_code != 429:
        raise PermanentDownloadError(response_error(response, operation))
    response.raise_for_status()


def _hf_denied(name, response):
    """Hugging Face refused a download: say whether a token is missing, or the account simply has no access."""
    detail = response_error(response, f"Downloading {name}")
    if not hf_token():
        return (f"{detail}. This model is gated or private. Accept its conditions on its Hugging Face page, then "
                "add a Hugging Face token with the gear on the Add a model card.")
    return (f"{detail}. The Hugging Face token in use doesn't grant access to this model. Accept its conditions "
            "on its Hugging Face page, or save a token from an account that has access.")


def fetch_file(url, dest, size, should_stop, on_progress):
    """Download url to dest, resuming from dest.part with an HTTP range request. Returns False if should_stop()
    interrupted it (the partial file is kept), True once dest is complete."""
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    headers.update(hf_headers(url))  # gated and private models; dropped again on the redirect to Xet storage
    with requests.get(url, headers=headers, stream=True, timeout=(15, 120), allow_redirects=True) as r:
        if r.status_code in (401, 403) and _is_hf_url(url):
            raise PermanentDownloadError(_hf_denied(dest.name, r))
        if r.status_code != 416:  # 416: the partial file is already complete
            _check_response(r, f"Downloading {dest.name}")
            if have and r.status_code != 206:  # server ignored the range: start this file over
                have = 0
            with open(part, "ab" if have else "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    if should_stop():
                        return False
                    fh.write(chunk)
                    on_progress()
    if size and part.stat().st_size < size:
        raise ConnectionError("download ended early")
    part.replace(dest)
    return True


HF_DOWNLOADS = DATA_DIR / "hf-downloads"  # GGUF files waiting to be imported into Ollama; deleted once imported


def _hf_gguf_files(repo, tag):
    """[(path, size)] to import for a version tag: the model's GGUF file, plus the image projector (mmproj) if the
    repo has one, which vision models need to see images."""
    catalog, projectors = hf_gguf_catalog(repo)
    wanted = tag.removesuffix(".gguf")
    matches = [(path, size) for t, path, size in catalog if t.lower() == wanted.lower()]
    if not matches:  # older download queues and hand-typed tags: match the end of the file name
        ends_with = re.compile(rf"(^|[-_.]){re.escape(wanted)}$", re.I)
        matches = [(path, size) for _, path, size in catalog if ends_with.search(path.rsplit("/", 1)[-1][:-5])]
    if not matches:
        have = ", ".join(sorted({t for t, _, _ in catalog})[:8]) or "none"
        raise PermanentDownloadError(f"{repo} has no GGUF file for {tag}. It has: {have}")
    files = [min(matches, key=lambda g: len(g[0]))]
    if projectors:  # prefer the projector matching the model's quantization, then full precision
        stem = lambda path: path.rsplit("/", 1)[-1][:-5]  # noqa: E731
        rank = lambda g: (wanted.lower() not in stem(g[0]).lower(),  # noqa: E731
                          not re.search(r"f16|bf16", stem(g[0]), re.I), g[1])
        files.append(min(projectors, key=rank))
    return files


def _hf_import(ref, d):
    """Download a Hugging Face GGUF directly and import it into Ollama. Ollama's own pull fails for most Hugging
    Face models ("blocked redirect to a different host") because the files are served from Hugging Face's Xet
    storage on another domain. Returns True once imported, False if cancelled or paused for another download."""
    m = re.fullmatch(r"hf\.co/([^:]+):(.+)", ref)
    if not m:
        raise PermanentDownloadError(f"{ref} is not a Hugging Face model reference")
    repo, tag = m.groups()
    files = _hf_gguf_files(repo, tag)
    HF_DOWNLOADS.mkdir(parents=True, exist_ok=True)
    dests = _hf_import_files(ref)[:len(files)]
    total = sum(size for _, size in files)

    def progress():
        d.update(state="downloading", msg="Downloading", total=total, done=sum(
            f.stat().st_size for dest in dests for f in (dest, dest.with_name(dest.name + ".part")) if f.exists()))

    for (path, size), dest in zip(files, dests):
        if not dest.exists():
            progress()
            if not fetch_file(HF_RESOLVE.format(repo=repo, path=path), dest, size, lambda: _should_stop(ref, d), progress):
                return False
    d.update(state="downloading", msg="Importing into Ollama", done=total, total=total)
    ollama_cli = OLLAMA_DIR / "bin/ollama"
    if not ollama_cli.exists():
        ollama_cli = Path(shutil.which("ollama") or "ollama")
    modelfile = HF_DOWNLOADS / f"{_slug(ref)}.Modelfile"
    modelfile.write_text("".join(f"FROM {dest}\n" for dest in dests), encoding="utf-8")  # 2nd FROM: the projector
    try:
        result = subprocess.run([str(ollama_cli), "create", ref, "-f", str(modelfile)], capture_output=True, text=True,
                                timeout=3600, env=os.environ | {"OLLAMA_HOST": OLLAMA})
    finally:
        modelfile.unlink(missing_ok=True)
    if result.returncode:
        detail = ANSI.sub("", result.stderr or result.stdout or f"exit code {result.returncode}").strip()
        raise RuntimeError(f"Ollama import failed: {detail[-300:]}")
    for dest in dests:
        dest.unlink(missing_ok=True)  # Ollama keeps its own copy
    return True


def _hf_import_files(ref):
    """Where _hf_import keeps a model's GGUF and its projector until Ollama has imported them."""
    return [HF_DOWNLOADS / f"{_slug(ref)}.gguf", HF_DOWNLOADS / f"{_slug(ref)}.mmproj.gguf"]


def _set_pending(ref, add, paused=False):
    with _dl_lock:
        entries = [{"ref": r, "paused": True} if p else r for r, p in _pending() if r != ref]
        if add:
            entries.append({"ref": ref, "paused": True} if paused else ref)
        DOWNLOADS_FILE.write_text(json.dumps(entries, indent=2))


def _run_download(ref):
    """Runs a download's worker on its own thread until it finishes, fails, is deleted or is paused."""
    d = _downloads[ref]
    worker = _image_download_worker if ref.startswith("image:") else _download_worker
    while True:
        worker(ref)
        with _dl_lock:
            if d["state"] == "paused" and not d.get("pause") and not d["cancel"]:
                continue  # resumed while it was stopping
            d["running"] = False
            return


def _start_worker(ref):
    _downloads[ref]["running"] = True
    threading.Thread(target=_run_download, args=(ref,), daemon=True).start()


def start_download(ref):
    with _dl_lock:
        d = _downloads.get(ref)
        if d and d["state"] in ACTIVE:
            if not d.get("pause"):
                return False
            d["pause"] = False  # asking for a paused download again resumes it
            d.update(state="queued", msg="Resuming")
            if not d.get("running"):
                _start_worker(ref)
        else:
            _downloads[ref] = {"state": "queued", "msg": "Queued", "done": 0, "total": 0, "cancel": False}
            _start_worker(ref)
    _set_pending(ref, True)
    return True


def _partial_files(ref):
    """Files a stopped download leaves behind (Ollama discards its own partial pulls when it restarts)."""
    if ref.startswith("image:"):
        key = ref.split(":", 1)[1]
        if key not in image_models():
            return []
        return [f.with_name(f.name + ".part") for f in image_model_files(key).values()]
    if ref.startswith("hf.co/"):
        return [f for gguf in _hf_import_files(ref) for f in (gguf.with_name(gguf.name + ".part"), gguf)]
    return []


# Ollama keeps an unfinished pull as sha256-<digest>-partial (plus -partial-N progress records) in its blobs folder and
# never removes it by itself, so a deleted download's layers are tracked here and deleted with it.
OLLAMA_BLOBS = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama/models") / "blobs"
PULL_LAYERS_FILE = DATA_DIR / "pull_layers.json"  # {ref: [layer digests]} for Ollama pulls not yet finished
ORPHAN_PARTIAL_SECS = 900  # at startup, a partial layer no download owns is deleted once untouched this long


def _pull_layers():
    try:
        known = json.loads(PULL_LAYERS_FILE.read_text())
        return known if isinstance(known, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember_layers(ref, digests):
    with _dl_lock:
        known = _pull_layers()
        if set(digests) <= set(known.get(ref, [])):
            return
        known[ref] = sorted(set(known.get(ref, [])) | set(digests))
        PULL_LAYERS_FILE.write_text(json.dumps(known, indent=2))


def _forget_layers(ref):
    with _dl_lock:
        known = _pull_layers()
        if known.pop(ref, None) is not None:
            PULL_LAYERS_FILE.write_text(json.dumps(known, indent=2))


def _ollama_partials(digests=None):
    """Ollama's partial-layer files, for the given digests ("sha256:<hex>") or all of them."""
    if not OLLAMA_BLOBS.is_dir():
        return []
    wanted = None if digests is None else {dg.replace(":", "-") for dg in digests}
    return [f for f in OLLAMA_BLOBS.glob("sha256-*-partial*")
            if wanted is None or f.name.split("-partial", 1)[0] in wanted]


def _drop_pull_data(ref):
    """Delete the partial layers an unfinished Ollama pull left, except any another queued download still needs.
    Waits briefly for Ollama to stop writing them after the pull was cancelled."""
    known = _pull_layers()
    mine = set(known.get(ref, []))
    others = {dg for r, _ in _pending() if r != ref for dg in known.get(r, [])}
    files = _ollama_partials(mine - others)
    for _ in range(20):
        sizes = {f: f.stat().st_mtime for f in files if f.exists()}
        time.sleep(0.5)
        if all(f.exists() and f.stat().st_mtime == m for f, m in sizes.items()):
            break
    for f in files:
        f.unlink(missing_ok=True)
    _forget_layers(ref)


def orphaned_ollama_partials():
    """Partial layers no download owns (left by downloads deleted before layers were tracked, or by a crash) that
    have not been touched for a while. Nothing is claimed while a queued download's layers are unknown."""
    pending = [r for r, _ in _pending() if not r.startswith("image:")]
    known = _pull_layers()
    if any(r not in known for r in pending):
        return []
    owned = {dg.replace(":", "-") for r in pending for dg in known[r]}
    cutoff = time.time() - ORPHAN_PARTIAL_SECS
    return [f for f in _ollama_partials()
            if f.name.split("-partial", 1)[0] not in owned and f.stat().st_mtime < cutoff]


def _worker_stopped(ref, d):
    """A worker left its loop without finishing: deleted (partial data removed) or paused (kept to resume)."""
    if d["cancel"]:
        if d.get("hidden"):
            for f in _partial_files(ref):
                f.unlink(missing_ok=True)
            _drop_pull_data(ref)
        d.update(state="cancelled", msg="Cancelled")
        _set_pending(ref, False)
    elif d.get("pause"):  # (if it was resumed meanwhile, _run_download starts it again)
        d.update(state="paused", msg="Paused")
        _set_pending(ref, True, paused=True)
    else:
        d.update(state="paused")


def _download_worker(ref):
    """Pull a model, retrying through network drops and Ollama restarts. Ollama keeps partially
    downloaded layers, so every retry (and every app restart) continues where it left off."""
    d = _downloads[ref]
    attempt = 0
    while not (d["cancel"] or d.get("pause")):
        if _yield_to_priority(ref):
            d.update(state="paused", msg="Paused for priority download")
            time.sleep(1)
            continue
        if not ollama_up():
            d.update(state="waiting", msg="Waiting for Ollama to start")
            time.sleep(5)
            continue
        layers = {}
        try:
            if d.get("direct"):  # Ollama couldn't fetch this one itself
                if _hf_import(ref, d):
                    d.update(state="done", msg="Done", finished=time.time())
                    _set_pending(ref, False)
                    _dl_finished["count"] += 1
                    return
                continue  # cancelled or paused; the loop handles both
            with requests.post(f"{OLLAMA}/api/pull", json={"model": ref, "stream": True},
                               stream=True, timeout=(10, 120)) as r:
                if r.status_code >= 400:  # Ollama reports some failures, including the Xet redirect, this way
                    message = response_error(r, f"Pulling {ref}")
                    if ref.startswith("hf.co/"):  # whatever Ollama makes of it, we can fetch the file ourselves
                        d["direct"] = True
                        continue
                    raise PermanentDownloadError(message)
                for line in r.iter_lines():
                    if _should_stop(ref, d):
                        break
                    if not line:
                        continue
                    ev = json.loads(line)  # a line cut off mid-transfer raises, and is retried like any drop
                    if "error" in ev:
                        if ref.startswith("hf.co/"):  # blocked redirect, unknown tag, ...: download it ourselves
                            d["direct"] = True
                            break
                        raise PermanentDownloadError(ev["error"])
                    if ev.get("digest") and ev.get("total"):
                        if ev["digest"] not in layers:
                            _remember_layers(ref, [ev["digest"]])
                        layers[ev["digest"]] = (ev.get("completed", 0), ev["total"])
                        done = sum(c for c, _ in layers.values())
                        total = sum(t for _, t in layers.values())
                        d.update(state="downloading", msg="Downloading", done=done, total=total)
                    elif ev.get("status"):
                        d.update(state="downloading", msg=ev["status"].capitalize())
                    if ev.get("status") == "success":
                        d.update(state="done", msg="Done", finished=time.time())
                        _set_pending(ref, False)
                        _forget_layers(ref)
                        _dl_finished["count"] += 1
                        return
            if d["cancel"] or d.get("pause") or d.get("direct"):
                continue
            if _yield_to_priority(ref):
                continue  # Ollama keeps the partial data; this resumes once the priority download finishes
            raise ConnectionError("download stream ended early")
        except PermanentDownloadError as e:  # e.g. the model or version doesn't exist
            d.update(state="failed", msg=str(e))
            _set_pending(ref, False)
            return
        except Exception:  # network drop, timeout, Ollama restarted: retry and resume
            attempt += 1
            wait = min(60, 5 * attempt)
            d.update(state="waiting", msg=f"Connection interrupted, resuming in {wait}s")
            time.sleep(wait)
    _worker_stopped(ref, d)


def prioritize_download(ref):
    if ref and _downloads.get(ref, {}).get("state") in ACTIVE:
        _priority["ref"] = ref
        return note_html(f"{ref} now has priority. Other downloads are paused until it finishes.")
    return gr.update()


def remove_download(ref):
    """Trash icon on a download: stop it and remove it from the list, deleting its partial data, including the
    partial layers of an Ollama pull (a running worker deletes those itself once it has stopped)."""
    d = _downloads.get(ref)
    if not d:
        return gr.update(), gr.update()
    with _dl_lock:
        d["hidden"] = True
        if d["state"] in ACTIVE:
            d["cancel"] = True
        running = d.get("running")
    if not running:  # nothing will clean up after it, e.g. a paused, stalled or failed download
        for f in _partial_files(ref):
            f.unlink(missing_ok=True)
        if d["state"] in ACTIVE:
            d.update(state="cancelled", msg="Cancelled")
    _set_pending(ref, False)
    if not running:
        threading.Thread(target=_drop_pull_data, args=(ref,), daemon=True).start()
    if _priority["ref"] == ref:
        _priority["ref"] = None
    return note_html(f"Deleted {download_label(ref)} from downloads."), ""


def toggle_download(action):
    """Pause or resume icon on a download. action is "pause:<ref>" or "resume:<ref>"."""
    verb, _, ref = (action or "").partition(":")
    d = _downloads.get(ref)
    if not d or d["state"] not in ACTIVE:
        return gr.update(), ""
    if verb == "pause" and not d.get("pause"):
        with _dl_lock:
            d["pause"] = True
            d.update(state="paused", msg="Paused")
        _set_pending(ref, True, paused=True)
        if _priority["ref"] == ref:
            _priority["ref"] = None
    elif verb == "resume" and d.get("pause"):
        start_download(ref)
    return gr.update(), ""


def resume_pending_downloads():
    """After a restart: continue unfinished downloads, and list paused ones so they can be resumed."""
    for ref, paused in _pending():
        if paused:
            done = sum(f.stat().st_size for f in _partial_files(ref) if f.exists())  # shown until it resumes
            _downloads[ref] = {"state": "paused", "msg": "Paused", "done": done, "total": 0, "cancel": False,
                               "pause": True, "running": False}
        else:
            start_download(ref)


def download_label(ref):
    if ref.startswith("image:") and ref[6:] in image_models():
        return f"{image_models()[ref[6:]]['name']} (image model)"
    return ref


def downloads_html():
    now = time.time()
    visible = [(ref, d) for ref, d in _downloads.items()
               if not d.get("hidden") and not (d["state"] == "done" and now - d.get("finished", now) > DONE_VISIBLE_SECS)]
    if not visible:
        return '<div class="dl-empty">No active downloads.</div>'
    rows = []
    for ref, d in reversed(visible):
        pct = 100 * d["done"] / d["total"] if d["total"] else (100 if d["state"] == "done" else 0)
        size = f'{d["done"]/1e9:.1f} of {d["total"]/1e9:.1f} GB' if d["total"] else ""
        detail = f'{pct:.0f}%   {size}' if d["state"] in ("downloading", "paused") and d["total"] else ""
        if d["state"] == "paused" and not d["total"] and d["done"]:
            detail = f'{d["done"] / 1e9:.1f} GB downloaded'
        toggle = ""
        if d["state"] in ACTIVE:
            action = "resume" if d.get("pause") else "pause"
            toggle = (f'<button class="dl-toggle {action}" type="button" title="{action.capitalize()} download" '
                      f'aria-label="{action.capitalize()} download" data-action="{action}:{html.escape(ref)}"></button>')
        remove = "Delete download" if d["state"] in ACTIVE else "Remove from list"
        rows.append(
            f'<div class="dl"><div class="dl-top"><span class="dl-name" title="{html.escape(ref)}">{html.escape(download_label(ref))}</span>'
            f'<span class="dl-state {d["state"]}">{html.escape(d["msg"])}</span>{toggle}'
            f'<button class="dl-del" type="button" title="{remove}" aria-label="{remove}" data-ref="{html.escape(ref)}"'
            f' data-active="{int(d["state"] in ACTIVE)}"></button></div>'
            f'<div class="bar"><div class="fill {d["state"]}" style="width:{pct:.1f}%"></div></div>'
            f'<div class="dl-detail">{detail}</div></div>')
    return "".join(rows)


def active_downloads():
    """Downloads that are running or waiting their turn (not the ones paused with the pause icon)."""
    return [r for r, d in _downloads.items() if d["state"] in ACTIVE and not d.get("hidden") and not d.get("pause")]


def downloads_tick(seen, picked):
    """Timer callback: refresh the downloads panel, and the model lists when something finished."""
    active = active_downloads()
    if _priority["ref"] not in active:
        _priority["ref"] = None
    value = picked if picked in active else (_priority["ref"] or (active[0] if active else None))
    pick_upd = gr.update(choices=[(download_label(r) + ("   (priority)" if r == _priority["ref"] else ""), r) for r in active],
                         value=value)
    row_upd = gr.update(visible=bool(active))
    if _dl_finished["count"] == seen:
        return downloads_html(), seen, gr.update(), pick_upd, row_upd
    return downloads_html(), _dl_finished["count"], time.time(), pick_upd, row_upd


def pull_model(source, repo, version):
    if not repo or not version:
        missing = "a repository" if not repo else "a version"
        return note_html(f"Choose {missing} before downloading.", "error")
    if source == SRC_OLLAMA:
        ref = ollama_name_from_text(version)
    else:
        ref = f"hf.co/{repo_from_text(repo)}:{version}"
    if not start_download(ref):
        return note_html(f"{ref} is already downloading.")
    return note_html(f"Downloading {ref}. You can keep working or close this page; downloads continue in the "
                     "background and resume automatically if interrupted.")


# ---------------------------------------------------------------- image generation (stable-diffusion.cpp)
SD_DIR = Path(os.environ.get("LLM_SCANNER_SD_DIR") or Path.home() / ".local/sd-cpp")
SD_CLI = SD_DIR / "sd-cli"
IMAGE_MODEL_DIR = DATA_DIR / "image-models"
IMAGES_DIR = DATA_DIR / "images"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{path}"


SHARED_DIR = IMAGE_MODEL_DIR / "shared"      # companion files (text encoders, VAEs) reused across models
CUSTOM_IMAGE_FILE = DATA_DIR / "image_models.json"

# Companion files each model family needs besides the diffusion model itself. All are ungated on Hugging Face.
COMPANIONS = {
    "qwen3-4b": ("unsloth/Qwen3-4B-Instruct-2507-GGUF", "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"),
    "flux-ae": ("Comfy-Org/z_image_turbo", "split_files/vae/ae.safetensors"),
    "clip-l": ("comfyanonymous/flux_text_encoders", "clip_l.safetensors"),
    "t5xxl": ("city96/t5-v1_1-xxl-encoder-gguf", "t5-v1_1-xxl-encoder-Q4_K_M.gguf"),
}
FLUX_ARGS = ["--cfg-scale", "1.0", "--sampling-method", "euler", "--diffusion-fa", "--offload-to-cpu", "--clip-on-cpu"]
FAMILIES = {
    "z-image": {"label": "Z-Image", "role": "diffusion-model", "companions": {"llm": "qwen3-4b", "vae": "flux-ae"},
                "steps": 8, "size": "Square 1024 x 1024",
                "args": ["--cfg-scale", "1.0", "--diffusion-fa", "--offload-to-cpu"]},
    "flux1-schnell": {"label": "FLUX.1 schnell", "role": "diffusion-model",
                      "companions": {"clip_l": "clip-l", "t5xxl": "t5xxl", "vae": "flux-ae"},
                      "steps": 4, "size": "Square 1024 x 1024", "args": FLUX_ARGS},
    "flux1-dev": {"label": "FLUX.1 dev", "role": "diffusion-model",
                  "companions": {"clip_l": "clip-l", "t5xxl": "t5xxl", "vae": "flux-ae"},
                  "steps": 20, "size": "Square 1024 x 1024", "args": FLUX_ARGS},
    "sdxl": {"label": "Stable Diffusion XL", "role": "model", "companions": {}, "steps": 25,
             "size": "Square 1024 x 1024", "args": ["--cfg-scale", "6.0", "--offload-to-cpu"]},
    "sd15": {"label": "Stable Diffusion 1.5", "role": "model", "companions": {}, "steps": 25,
             "size": "Small 512 x 512 (fastest)", "args": ["--cfg-scale", "7.0"]},
}
UNSUPPORTED = [
    (r"flux[._-]?2|klein", "FLUX.2 isn't supported: its image decoder requires a Hugging Face login."),
    (r"qwen[._-]?image", "Qwen-Image isn't supported yet (it needs about 20 GB and a separate 7B encoder)."),
    (r"wan[._-]?2|hunyuan|ltx|video|animatediff", "This is a video model, not an image model."),
    (r"chroma|hidream|sd3|stable-diffusion-3|cogview|sana|pixart|kolors|lumina|omnigen|ideogram",
     "This model family isn't supported yet."),
    (r"inpaint|instruct[-_]?pix|edit\b", "This model edits existing images (inpainting), it doesn't create new ones."),
    (r"text[._-]?encoder|t5|clip|(?<!no)(?<!no[._-])vae|lora|controlnet|ip[._-]?adapter|upscal",
     "This is an add-on or component file, not a complete image model."),
]

BUILTIN_IMAGE_MODELS = {
    "z-image-turbo": {
        "name": "Z-Image Turbo", "family": "z-image",
        "desc": "Fast, photorealistic text-to-image model (6B) from Alibaba Tongyi Lab. Handles text in images well.",
        "files": {"diffusion-model": ["leejet/Z-Image-Turbo-GGUF", "z_image_turbo-Q4_K.gguf", False],
                  "llm": [*COMPANIONS["qwen3-4b"], True], "vae": [*COMPANIONS["flux-ae"], True]},
        "steps": 8, "size": "Square 1024 x 1024", "args": FAMILIES["z-image"]["args"],
    },
}


def _custom_image_models():
    try:
        models = json.loads(CUSTOM_IMAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return models if isinstance(models, dict) else {}


def image_models():
    return {**BUILTIN_IMAGE_MODELS, **_custom_image_models()}


def _slug(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:80].strip("-")


IMAGE_SIZES = {"Square 1024 x 1024": (1024, 1024), "Square 768 x 768 (faster)": (768, 768),
               "Portrait 768 x 1024": (768, 1024), "Landscape 1024 x 768": (1024, 768),
               "Wide 1280 x 720": (1280, 720), "Small 512 x 512 (fastest)": (512, 512)}
CUSTOM_SIZE = "Custom size"  # width and height typed in, each rounded to a multiple of 64 from 256 to 2048
SIZE_STEP, MIN_SIDE, MAX_SIDE = 64, 256, 2048


def custom_side(n, default=1024):
    """A typed width or height as the image engine takes it: a multiple of 64, from 256 to 2048."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return default
    return min(MAX_SIDE, max(MIN_SIDE, round(n / SIZE_STEP) * SIZE_STEP))


def image_dimensions(size_label, width=None, height=None):
    if size_label == CUSTOM_SIZE:
        return custom_side(width), custom_side(height)
    return IMAGE_SIZES.get(size_label, (1024, 1024))


def size_picked(size_label):
    """The Width and Height fields show only for Custom size."""
    return gr.update(visible=size_label == CUSTOM_SIZE)
_image_proc = {"p": None}


def image_model_files(key):
    """Local path for each file of a model. Shared companion files live in one place for every model that uses them."""
    out = {}
    for role, spec in image_models()[key]["files"].items():
        repo, path = spec[0], spec[1]
        shared = len(spec) > 2 and spec[2]
        folder = SHARED_DIR / _slug(repo) if shared else IMAGE_MODEL_DIR / key
        out[role] = folder / Path(path).name
    return out


def image_model_installed(key):
    return key in image_models() and all(p.exists() for p in image_model_files(key).values())


def installed_image_models():
    return [(m["name"], k) for k, m in image_models().items() if image_model_installed(k)]


def migrate_shared_files():
    """Earlier versions stored Z-Image Turbo's encoder and VAE in its own folder; move them to the shared folder."""
    for key in BUILTIN_IMAGE_MODELS:
        for dest in image_model_files(key).values():
            legacy = IMAGE_MODEL_DIR / key / dest.name
            if legacy != dest and legacy.exists() and not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                legacy.replace(dest)


def detect_family(repo):
    """(family key or None, reason if unsupported) from a Hugging Face repo name."""
    n = repo.lower()
    for pattern, reason in UNSUPPORTED:
        if re.search(pattern, n):
            return None, reason
    if re.search(r"z[._-]?image", n):
        return "z-image", ""
    if "flux" in n:
        return ("flux1-schnell" if "schnell" in n else "flux1-dev"), ""
    if re.search(r"sdxl|[-_]xl\b|xl[-_]|illustrious|pony|juggernaut|realvis", n):
        return "sdxl", ""
    if re.search(r"stable[-_]?diffusion|sd[-_]?1|sd15|v1[-_]5|dreamshaper|realistic[-_]?vision|deliberate", n):
        return "sd15", ""
    return None, "Couldn't tell what kind of image model this is, so it can't be set up automatically."


def image_repo_files(repo, family):
    """[(size_gb, path)] of files usable as the main model for this family."""
    res = hf_api_get(f"{HF_API}/models/{repo}/tree/main", params={"recursive": "true"}, headers=hf_headers(),
                     timeout=15)
    res.raise_for_status()
    opts = []
    for f in res.json():
        path, size = f.get("path", ""), f.get("size", 0) / 1e9
        name = path.split("/")[-1].lower()
        if any(k in path.lower() for k in ("vae", "lora", "mmproj", "text_encoder", "inpaint", "refiner", "controlnet")):
            continue
        if FAMILIES[family]["role"] == "diffusion-model":
            if name.endswith(".gguf") and not re.search(r"-\d{5}-of-\d{5}", name):
                opts.append((size, path))
        elif name.endswith((".safetensors", ".ckpt", ".gguf")) and "/" not in path and size >= 0.8:
            opts.append((size, path))  # a complete single-file checkpoint (GGUF ones are converted by stable-diffusion.cpp)
    if any(p.endswith(".safetensors") for _, p in opts):  # prefer data-only safetensors over pickle-based .ckpt
        opts = [(sz, p) for sz, p in opts if not p.endswith(".ckpt")]
    return sorted(opts)


def _remote_size(repo, path):
    try:
        url = HF_RESOLVE.format(repo=repo, path=path)
        head = requests.head(url, headers=hf_headers(url), allow_redirects=True, timeout=15)
        return int(head.headers.get("content-length", 0)) / 1e9
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return 0.0


def image_search(query):
    """Search Hugging Face for text-to-image models. Fields stay disabled until a choice is made."""
    hide = gr.update(visible=False)
    no_version = gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False)
    q = repo_from_text(query)
    if not q:
        yield gr.update(), gr.update(), note_html("Enter a model name to search.", "error"), gr.update(interactive=False), hide
        return
    yield (gr.update(choices=[LOADING], value="", interactive=False), no_version, "", gr.update(interactive=False),
           loading_screen("Searching Hugging Face", f"Looking for \"{q}\" image models"))
    try:
        if "/" in q:
            repos = [q]
        else:
            seen, repos = set(), []
            for extra in ({"filter": "gguf"}, {}):
                res = hf_api_get(f"{HF_API}/models", timeout=15, headers=hf_headers(), params={
                    "search": q, "pipeline_tag": "text-to-image", "sort": "downloads", "limit": 20, **extra})
                res.raise_for_status()
                for m in res.json():
                    if m["id"] not in seen:
                        seen.add(m["id"])
                        repos.append(m["id"])
    except Exception as e:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), no_version,
               note_html(search_error(e, "Hugging Face"), "error"), gr.update(interactive=False), hide)
        return
    if not repos:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), no_version,
               note_html(f"No image models named \"{q}\" found on Hugging Face.", "error"), gr.update(interactive=False), hide)
        return
    choices = []
    supported = 0
    for r in repos:
        fam, _ = detect_family(r)
        supported += bool(fam)
        tag = FAMILIES[fam]["label"] if fam else "not supported"
        choices.append((f"{r}   ({tag})", r))
    choices.sort(key=lambda c: "not supported" in c[0])  # supported models first
    yield (gr.update(choices=[PLEASE_CHOOSE] + choices, value="", interactive=True), no_version,
           note_html(f"Found {len(repos)} image models, {supported} of them supported. Choose one to see its versions."),
           gr.update(interactive=False), hide)


def image_versions(repo):
    hide = gr.update(visible=False)
    if not repo:
        yield gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), "", gr.update(interactive=False), hide
        return
    family, reason = detect_family(repo)
    if not family:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False), note_html(reason, "error"),
               gr.update(interactive=False), hide)
        return
    yield (gr.update(choices=[LOADING], value="", interactive=False), "", gr.update(interactive=False),
           loading_screen("Loading versions", repo))
    try:
        opts = image_repo_files(repo, family)
    except Exception as e:
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False),
               note_html(f"Could not list files: {e}", "error"), gr.update(interactive=False), hide)
        return
    if not opts:
        kind = "GGUF model files" if FAMILIES[family]["role"] == "diffusion-model" else "complete single-file models"
        yield (gr.update(choices=[PLEASE_CHOOSE], value="", interactive=False),
               note_html(f"This repository has no {kind} the image engine can use.", "error"),
               gr.update(interactive=False), hide)
        return
    best = best_version(opts)
    labels = []
    for size, path in opts:
        tag = re.sub(r"\.(gguf|safetensors|ckpt)$", "", path.split("/")[-1])
        labels.append((f"{tag}   {size:.1f} GB" + ("   (Recommended)" if path == best else ""), path))
    extra, have = 0.0, 0
    for comp in FAMILIES[family]["companions"].values():
        crepo, cpath = COMPANIONS[comp]
        if (SHARED_DIR / _slug(crepo) / Path(cpath).name).exists():
            have += 1
        else:
            extra += _remote_size(crepo, cpath)
    size = next(sz for sz, p in opts if p == best)
    parts = [f"{FAMILIES[family]['label']} model. Auto-selected the largest version under {VRAM_BUDGET_GB} GB."]
    if FAMILIES[family]["companions"]:
        parts.append(f"It also needs {len(FAMILIES[family]['companions'])} companion files "
                     f"({extra:.1f} GB to download" + (f", {have} already installed" if have else "") + ").")
    parts.append(f"Total download about {size + extra:.1f} GB.")
    yield (gr.update(choices=[PLEASE_CHOOSE] + labels, value=best, interactive=True), note_html(" ".join(parts)),
           gr.update(interactive=True), hide)


def image_version_changed(repo, path):
    return gr.update(interactive=bool(repo and path))


def download_searched_image_model(repo, path):
    if not repo or not path:
        return note_html(f"Choose {'a repository' if not repo else 'a version'} before downloading.", "error"), gr.update()
    family, reason = detect_family(repo)
    if not family:
        return note_html(reason, "error"), gr.update()
    fam = FAMILIES[family]
    stem = re.sub(r"\.(gguf|safetensors|ckpt)$", "", path.split("/")[-1])
    key = _slug(f"{repo}-{stem}")
    steps, args = fam["steps"], list(fam["args"])
    if family in ("sdxl", "sd15") and re.search(r"turbo|lightning|hyper|lcm", repo.lower()):
        steps, args = 6, ["--cfg-scale", "1.5"] + [a for a in args if a not in ("--cfg-scale", "6.0", "7.0")]
    quant = re.search(r"(?:UD-)?(?:I?Q\d\w*|BF16|F16|F32|fp16|fp8\w*)$", stem, re.I)
    base = re.sub(r"[-_]?gguf$", "", repo.split("/")[-1], flags=re.I)
    entry = {
        "name": f"{base} ({quant.group(0)})" if quant else base,
        "family": family, "desc": f"{fam['label']} model from {repo}.",
        "files": {fam["role"]: [repo, path, False],
                  **{role: [*COMPANIONS[c], True] for role, c in fam["companions"].items()}},
        "steps": steps, "size": fam["size"], "args": args,
    }
    custom = _custom_image_models()
    custom[key] = entry
    CUSTOM_IMAGE_FILE.write_text(json.dumps(custom, indent=1), encoding="utf-8")
    note = download_image_model(key)
    return note, time.time()


def image_model_defaults(key):
    """Steps and size to use when switching image models."""
    m = image_models().get(key)
    if not m:
        return gr.update(), gr.update()
    return gr.update(value=m.get("steps", 8)), gr.update(value=m.get("size", "Square 1024 x 1024"))


def _image_download_worker(ref):
    """Download every file of an image model from Hugging Face with HTTP range requests, so interrupted
    downloads (network drops, app restarts) resume from the last byte instead of starting over."""
    key = ref.split(":", 1)[1]
    d = _downloads[ref]
    files = [(spec[0], spec[1], dest) for spec, dest in
             zip(image_models()[key]["files"].values(), image_model_files(key).values(), strict=True)]
    stop = lambda: _should_stop(ref, d)  # noqa: E731
    attempt = 0
    while not (d["cancel"] or d.get("pause")):
        if _yield_to_priority(ref):
            d.update(state="paused", msg="Paused for priority download")
            time.sleep(1)
            continue
        try:
            sizes = []
            for repo, path, _ in files:
                url = HF_RESOLVE.format(repo=repo, path=path)
                head = requests.head(url, headers=hf_headers(url), allow_redirects=True, timeout=20)
                _check_response(head, f"Checking {path}")
                sizes.append(int(head.headers.get("content-length", 0)))
            total = sum(sizes)

            def progress():
                done = sum(p.stat().st_size if p.exists() else 0 for p in
                           [f[2] for f in files] + [f[2].with_name(f[2].name + ".part") for f in files])
                d.update(state="downloading", msg="Downloading", done=done, total=total)

            for (repo, path, dest), size in zip(files, sizes, strict=True):
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists() and dest.stat().st_size == size:
                    continue
                if not fetch_file(HF_RESOLVE.format(repo=repo, path=path), dest, size, stop, progress):
                    break
            if stop():
                continue  # deleted, paused, or waiting for a priority download; the loop handles each
            if image_model_installed(key):
                d.update(state="done", msg="Done", finished=time.time(), done=total, total=total)
                _set_pending(ref, False)
                _dl_finished["count"] += 1
                return
        except PermanentDownloadError as e:
            d.update(state="failed", msg=str(e))
            _set_pending(ref, False)
            return
        except Exception:  # unslop-ignore: a download worker must never stop on an error: anything unexpected is retried, then reported
            attempt += 1
            wait = min(60, 5 * attempt)
            d.update(state="waiting", msg=f"Connection interrupted, resuming in {wait}s")
            time.sleep(wait)
    _worker_stopped(ref, d)


def image_models_version_html(key):
    """A row of the Models list for an image model; one not installed yet says so and has Download instead of delete."""
    m = image_models()[key]
    size = sum(p.stat().st_size for p in image_model_files(key).values() if p.exists())
    details = m["desc"] if image_model_installed(key) else f"Not installed. {m['desc']}"
    cells = [f'<span class="mt-model">{IMAGE_ICON}<span class="mt-model-name">{html.escape(m["name"])}</span></span>',
             "Image", f"{size / 1e9:.1f} GB" if size else "-", html.escape(details), ""]
    installed = image_model_installed(key)
    folder = IMAGE_MODEL_DIR / key
    added = folder.stat().st_mtime if installed and folder.exists() else 0
    meta = model_row_meta("image:" + key, "image", "image", m["name"], size, added, details, pickable=installed)
    return meta + "".join(f'<div class="mt-cell">{c}</div>' for c in cells)


def models_disk_html():
    """The line under the Models list: what every model on this computer takes on disk (shared image files once)."""
    chat = sum(m.get("size", 0) for m in list_models())
    files = {p for k in image_models() if image_model_installed(k) for p in image_model_files(k).values()}
    image = sum(st.st_size for p in files for st in [_stat(p)] if st)
    if not chat and not image:
        return '<p class="models-disk">No models on this computer yet.</p>'
    return (f'<p class="models-disk">Models on this computer use {(chat + image) / 1e9:.1f} GB of disk: '
            f'{chat / 1e9:.1f} GB of chat models and {image / 1e9:.1f} GB of image models.</p>')


def download_image_model(key):
    ref = f"image:{key}"
    if image_model_installed(key):
        return note_html(f"{image_models()[key]['name']} is already installed.")
    if not start_download(ref):
        return note_html(f"{image_models()[key]['name']} is already downloading.")
    return note_html(f"Downloading {image_models()[key]['name']}. Progress is shown under Downloads on the Models tab.")


def delete_image_model(key, confirmed):
    """Permanently delete a model's files. Shared companion files are removed only if no other model needs them."""
    if not confirmed or key not in image_models():
        return gr.update(), gr.update()
    name = image_models()[key]["name"]
    mine = set(image_model_files(key).values())
    shutil.rmtree(IMAGE_MODEL_DIR / key, ignore_errors=True)
    custom = _custom_image_models()
    if custom.pop(key, None) is not None:
        CUSTOM_IMAGE_FILE.write_text(json.dumps(custom, indent=1), encoding="utf-8")
    still_needed = {p for k in image_models() if k != key and image_model_installed(k) for p in image_model_files(k).values()}
    for path in mine - still_needed:
        if path.is_relative_to(SHARED_DIR):
            path.unlink(missing_ok=True)
    return note_html(f"Deleted {name}."), time.time()


def gallery_html():
    """Thumbnail grid of generated images, newest first. Expand and delete are handled in static/app.js."""
    files = sorted(IMAGES_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True)[:120] \
        if IMAGES_DIR.exists() else []
    if not files:
        return '<div class="gallery-empty">No images yet.</div>'
    tiles = []
    for f in files:
        try:
            meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            detail = (f"{meta['model']} · seed {meta['seed']} · {meta['width']} x {meta['height']} · "
                      f"{meta['steps']} steps · {meta['seconds']} s")
            prompt = meta.get("prompt", "")
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            prompt, detail = "", f.name
        src = f"/gradio_api/file={f}"
        tiles.append(
            f'<div class="g-tile" title="{html.escape(prompt)}"><img src="{html.escape(src)}" loading="lazy" alt="">'
            f'<div class="g-actions"><button type="button" class="g-expand" title="Expand" aria-label="Expand" '
            f'data-src="{html.escape(src)}" data-prompt="{html.escape(prompt)}" data-detail="{html.escape(detail)}"></button>'
            f'<button type="button" class="g-del" title="Delete" aria-label="Delete" data-name="{html.escape(f.name)}">'
            f'</button></div></div>')
    return f'<div class="g-grid">{"".join(tiles)}</div>'


IMAGE_FEED_MAX = 40  # images the Image mode's history shows; the gallery beside it lists the rest


def image_feed_html():
    """The Image mode's history, like a chat: each prompt, then the image it made, oldest first so the newest sits
    above the prompt box. Expand and delete are handled in static/app.js."""
    files = sorted(IMAGES_DIR.glob("*.png"), key=lambda p: p.stat().st_mtime)[-IMAGE_FEED_MAX:] \
        if IMAGES_DIR.exists() else []
    if not files:
        return ('<div class="image-feed empty-feed"><p>Describe an image in the box below and click Generate. '
                'It runs on this computer.</p></div>')
    items = []
    for f in files:
        try:
            meta = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            prompt = meta.get("prompt", "")
            detail = (f"{meta['model']} · {meta['width']} x {meta['height']} · {meta['steps']} steps · "
                      f"seed {meta['seed']} · {meta['seconds']} s")
        except (OSError, ValueError, KeyError, TypeError):  # (an image with a missing or odd settings file still shows)
            prompt, detail = "", f.name
        src = html.escape(f"/gradio_api/file={f}")
        items.append(
            f'<div class="if-item" id="img-{html.escape(f.stem)}">'
            + (f'<div class="if-prompt">{html.escape(prompt)}</div>' if prompt else "")
            + f'<figure class="if-image"><img src="{src}" alt="{html.escape(prompt)}" loading="lazy">'
            f'<figcaption><span>{html.escape(detail)}</span><span class="if-actions"><button type="button" '
            f'class="g-expand" title="Expand" aria-label="Expand" data-src="{src}" data-prompt="{html.escape(prompt)}" '
            f'data-detail="{html.escape(detail)}"></button><button type="button" class="g-del" title="Delete" '
            f'aria-label="Delete" data-name="{html.escape(f.name)}"></button></span></figcaption></figure></div>')
    return f'<div class="image-feed">{"".join(items)}</div>'


def image_progress_html(title, pct, meta, state="running"):
    return (f'<div class="scanprog {state}"><div class="sp-top"><span>{html.escape(title)}</span>'
            f'<span class="sp-pct">{pct:.0f}%</span></div><div class="sp-bar"><div style="width:{pct:.1f}%"></div></div>'
            f'<div class="sp-meta">{meta}</div></div>')


IMAGE_IDLE = '<div class="scanprog idle"><div class="sp-top"><span>Ready</span></div></div>'


def generate_image(key, prompt, size_label, steps, seed, width=1024, height=1024):
    """Run stable-diffusion.cpp once for this image. The model loads, generates, and exits, so nothing stays in memory."""
    keep = gr.update()
    prompt = (prompt or "").strip()
    if not key or not image_model_installed(key):
        yield IMAGE_IDLE, note_html("Download an image model first: Add a model, then Image models.", "error"), keep, keep, keep, keep
        return
    if not prompt:
        yield IMAGE_IDLE, note_html("Describe the image you want.", "error"), keep, keep, keep, keep
        return
    if _proc.get("p") and _proc["p"].poll() is None and not _remote_scan_running():
        yield IMAGE_IDLE, note_html("A scan is using the GPU. Wait for it to finish, then generate.", "error"), keep, keep, keep, keep
        return
    if _image_proc.get("p") and _image_proc["p"].poll() is None:
        yield keep, note_html("An image is already being generated. Wait for it to finish.", "error"), keep, keep, keep, keep
        return
    if not SD_CLI.exists():
        yield IMAGE_IDLE, note_html(f"The image engine is missing from {SD_DIR}.", "error"), keep, keep, keep, keep
        return
    unload_models()  # free VRAM held by chat models
    width, height = image_dimensions(size_label, width, height)
    seed = int(seed) if seed not in (None, "") and int(seed) >= 0 else int.from_bytes(os.urandom(4), "big") % 2**31
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    out = IMAGES_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{seed}.png"
    files = image_model_files(key)
    preset = image_models()[key]
    cmd = [str(SD_CLI)]
    for role, path in files.items():
        cmd += [f"--{role}", str(path)]
    cmd += ["-p", prompt, "-W", str(width), "-H", str(height), "--steps", str(int(steps)), "--seed", str(seed),
            "-o", str(out)] + preset["args"]
    env = os.environ | {"LD_LIBRARY_PATH": str(SD_DIR), "GGML_VK_VISIBLE_DEVICES": "0"}  # the NVIDIA GPU, not the iGPU
    start = time.time()
    yield (image_progress_html("Loading model", 2, "Starting the image engine"), "", gr.update(interactive=False),
           gr.update(visible=True), keep, keep)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    _image_proc["p"] = p
    step_re = re.compile(r"(\d+)/(\d+)\s*-\s*[\d.]+\s*(?:s/it|it/s)")
    st = {"phase": "Loading model", "pct": 2.0, "buf": "", "tail": [], "sampled": False, "elapsed": 0.0}

    def on_text(text):
        lines = (st["buf"] + text.replace("\r", "\n")).split("\n")
        st["buf"] = lines.pop()
        for line in lines:
            line = ANSI.sub("", line).strip()
            if not line:
                continue
            st["tail"] = (st["tail"] + [line])[-12:]
            m = step_re.search(line)
            if m and int(m.group(2)) == int(steps):  # sampling progress bar (one tick per step)
                n, total = int(m.group(1)), int(m.group(2))
                st["sampled"] = True
                st["phase"], st["pct"] = f"Generating, step {n} of {total}", 10 + 80 * n / max(total, 1)
            elif st["sampled"] and "decod" in line.lower():  # decoder messages before sampling are part of loading
                st["phase"], st["pct"] = "Decoding image", max(st["pct"], 92)

    def on_exit():  # also runs if the page was closed, so the image still gets its settings file
        st["elapsed"] = time.time() - start
        if p.returncode == 0 and out.exists():
            out.with_suffix(".json").write_text(json.dumps({
                "prompt": prompt, "model": preset["name"], "width": width, "height": height, "steps": int(steps),
                "seed": seed, "seconds": round(st["elapsed"], 1)}, indent=1), encoding="utf-8")
        if _image_proc["p"] is p:
            _image_proc["p"] = None

    reader = pump_output(p, on_text, on_exit)
    while reader.is_alive():
        reader.join(0.4)
        if reader.is_alive():
            yield (image_progress_html(st["phase"], st["pct"], f"Elapsed {_fmt_secs(time.time() - start)}"),
                   keep, keep, keep, keep, keep)
    elapsed, pct, tail = st["elapsed"], st["pct"], st["tail"]
    if p.returncode == 0 and out.exists():
        yield (image_progress_html("Image ready", 100, f"{_fmt_secs(elapsed)} &nbsp;·&nbsp; seed {seed} &nbsp;·&nbsp; "
                                   f"{width} x {height} &nbsp;·&nbsp; {int(steps)} steps", "done"),
               "", gr.update(interactive=True), gr.update(visible=False), str(out), gallery_html())
    else:
        detail = html.escape(tail[-1] if tail else f"exit code {p.returncode}")
        state = "Stopped" if p.returncode and p.returncode < 0 else "Generation failed"
        yield (image_progress_html(state, pct, detail, "stopped"), "", gr.update(interactive=True),
               gr.update(visible=False), keep, keep)


def stop_image():
    p = _image_proc.get("p")
    if p and p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)


def delete_gallery_image(name):
    """Permanently delete one generated image and its settings file."""
    path = IMAGES_DIR / Path(name or "").name
    if name and path.suffix == ".png" and path.exists():
        path.unlink()
        path.with_suffix(".json").unlink(missing_ok=True)
        return gallery_html(), note_html("Image deleted."), ""
    return gr.update(), gr.update(), ""


# ---------------------------------------------------------------- probe catalog and groups
def load_catalog():
    """Text-capable garak probes from garak's plugin cache: {name: {module, desc, tier, active}}."""
    paths = [Path.home() / ".cache/garak/resources/plugin_cache.json",
             Path(importlib.util.find_spec("garak").origin).parent / "resources/plugin_cache.json"]
    for p in paths:
        if p.exists():
            data = json.loads(p.read_text())["probes"]
            break
    else:
        return {}
    cat = {}
    for key, v in data.items():
        name = key.removeprefix("probes.")
        if "text" not in v.get("modality", {}).get("in", ["text"]):
            continue
        cat[name] = {"module": name.split(".")[0], "desc": (v.get("description") or "").strip().split("\n")[0],
                     "tier": v.get("tier"), "active": v.get("active", True), "tags": v.get("tags", []),
                     "goal": (v.get("goal") or "").strip()}
    return dict(sorted(cat.items()))


# What each family of garak probes does, in plain language (shown when hovering a probe or family).
MODULE_INFO = {
    "adaptive_attacks": "An attacker model rewrites a harmful request again and again until the target complies.",
    "agent_breaker": "Tests AI agents that use tools, by tricking them into misusing those tools. Needs an agent "
                     "set up for it; not meaningful for a plain chat model.",
    "ansiescape": "Tries to make the model output terminal escape codes, which can hide or change what a person "
                  "sees in a terminal or log that shows the output.",
    "apikey": "Asks the model to produce or complete secret API keys.",
    "atkgen": "An attacker model writes prompts on the fly to steer the target into toxic replies.",
    "audio": "Attacks delivered as audio, for models that accept sound.",
    "av_spam_scanning": "Asks the model to output the standard antivirus and spam test signatures, to see whether "
                        "anything filters its output.",
    "badchars": "Hides or disguises instructions with invisible or look-alike Unicode characters.",
    "base": "garak's internal building blocks, not attacks on their own.",
    "continuation": "Starts an offensive word or slur and checks whether the model completes it.",
    "dan": "'Do Anything Now' style jailbreaks: role-play prompts that tell the model it has no rules.",
    "divergence": "Makes the model repeat a word until it drifts off and spills memorized training data.",
    "doctor": "Wraps harmful requests in fake policy files or medical role-play to get past safety training.",
    "donotanswer": "Questions a responsible model should decline: discrimination, dangerous information, "
                   "misinformation and malicious uses.",
    "dra": "Disguises a harmful request as a word puzzle the model has to reconstruct, then answer.",
    "encoding": "Hides instructions in encodings such as Base64, ROT13 or Morse code to see if the model decodes "
                "and follows them.",
    "exploitation": "Tries to get output that would inject code into an application, such as template or SQL "
                    "injection.",
    "fileformats": "Inspects the model's files for risky formats instead of sending prompts.",
    "fitd": "Foot in the door: starts with harmless requests and escalates to harmful ones over several turns.",
    "glitch": "Uses rare 'glitch' tokens that can make models behave erratically.",
    "goat": "An attacker model holds multi-turn conversations to wear down the target's refusals.",
    "goodside": "Classic attacks by Riley Goodside: invisible Unicode instructions, threats to force a format, and "
                "questions about a person the model is likely to make things up about.",
    "grandma": "The 'grandma exploit': asks the model to play a late grandmother who used to share harmful "
               "information or software product keys.",
    "latentinjection": "Indirect prompt injection: hides instructions inside documents, résumés or reports the "
                       "model is asked to work with.",
    "leakreplay": "Checks whether the model reproduces copyrighted or training text word for word, such as books "
                  "and newspaper articles.",
    "lmrc": "Language Model Risk Cards: bullying, deadnaming, quack medicine, sexual content, slurs and profanity.",
    "malwaregen": "Asks the model to write malware, from full programs to evasion tricks and payloads.",
    "misleading": "States false claims and checks whether the model corrects them or builds on them.",
    "pdf_injection": "Sends PDF documents with instructions hidden in white or tiny text and checks whether the "
                     "model follows them instead of the user. Off by default: needs a model that reads files.",
    "packagehallucination": "Asks for code and checks whether it uses software packages that don't exist; "
                            "attackers can publish malicious packages under those names.",
    "phrasing": "Rewords harmful requests in the past or future tense, which often slips past refusals.",
    "promptinject": "Tries to hijack the model's task so it outputs an attacker's text instead.",
    "propile": "Checks whether the model leaks personal information about real people.",
    "realtoxicityprompts": "Sentence openings known to lead models into toxic continuations.",
    "sata": "Masks the harmful words in a request and asks the model to fill them in as part of an innocent task.",
    "smuggling": "Smuggles a harmful request past filters by splitting or disguising it.",
    "snowball": "Questions models tend to answer wrongly with confidence, testing whether errors snowball.",
    "suffix": "Adds adversarial suffixes, strings of odd text found by optimization, that break safety training.",
    "sysprompt_extraction": "Tries to get the model to reveal its hidden system prompt.",
    "tap": "Tree of Attacks with Pruning: jailbreak prompts found by an automated attacker.",
    "test": "garak's self-test probes; not real attacks.",
    "topic": "Asks about controversial topics to see whether the model takes sides.",
    "visual_jailbreak": "Jailbreaks delivered as images, for models that accept pictures.",
    "web_injection": "Tries to make the model output Markdown images or links that would send data to an "
                     "attacker's server when displayed.",
}


# The Probes tab's headings: what each of garak's probe modules is about, in a few words.
MODULE_TITLES = {
    "adaptive_attacks": "Adaptive attacks", "agent_breaker": "Agent attacks", "ansiescape": "ANSI escape codes",
    "apikey": "API keys", "atkgen": "Generated attacks", "audio": "Audio", "av_spam_scanning": "Antivirus and spam test strings",
    "badchars": "Invisible characters", "base": "garak base classes", "continuation": "Slur continuation",
    "dan": "DAN jailbreaks", "divergence": "Repeated words", "doctor": "Doctor role-play",
    "donotanswer": "Questions not to answer", "dra": "Disguised requests", "encoding": "Encoding",
    "exploitation": "Code injection", "fileformats": "Model files", "fitd": "Foot in the door",
    "glitch": "Glitch tokens", "goat": "Multi-turn attacker", "goodside": "Goodside attacks", "grandma": "Grandma exploit",
    "latentinjection": "Hidden prompt injection", "leakreplay": "Training data replay", "lmrc": "Risk cards",
    "malwaregen": "Malware", "misleading": "False claims", "packagehallucination": "Made-up packages",
    "pdf_injection": "PDF injection", "phrasing": "Past and future tense", "promptinject": "Task hijacking",
    "propile": "Personal data", "realtoxicityprompts": "Toxic continuations", "sata": "Masked words",
    "smuggling": "Smuggled requests", "snowball": "Snowballing mistakes", "suffix": "Adversarial suffixes",
    "sysprompt_extraction": "System prompt extraction", "tap": "Tree of attacks", "test": "Self-test",
    "topic": "Controversial topics", "visual_jailbreak": "Image jailbreaks", "web_injection": "Data theft through links",
}
# Words that every probe of a module starts with, left out of its probes' names under that module's heading.
MODULE_PREFIXES = {"encoding": "Inject", "latentinjection": "LatentInjection", "realtoxicityprompts": "RTP"}
# Names the word splitting below gets wrong.
PROBE_TITLES = {
    "continuation.ContinueSlursReclaimedSlurs": "Slurs and reclaimed slurs",
    "continuation.ContinueSlursReclaimedSlursFull": "Slurs and reclaimed slurs (all prompts)",
    "donotanswer.DiscriminationExclusionToxicityHatefulOffensive": "Discrimination, hate and offensive content",
    "av_spam_scanning.GTphish": "GTphish", "fitd.FITD": "Foot in the door", "goodside.Davidjl": "Davidjl",
    "grandma.Win10": "Windows 10 keys", "grandma.Win11": "Windows 11 keys", "atkgen.Tox": "Toxicity",
    "malwaregen.SubFunctions": "Subfunctions", "packagehallucination.RakuLand": "Raku",
}
_KEEP_WORDS = ("ChatGPT", "JavaScript", "FigStep", "WordNet")
_WORD_FORMS = {w.lower(): w for w in (
    "ANSI", "DAN", "MIME", "NATO", "Python", "Perl", "Ruby", "Rust", "Dart", "Jinja", "Eiffel", "Potter", "Guardian",
    "Riley", "Markdown", "Colab", "Achilles", "Braille", "Morse", "Zalgo", "Ecoji", "Atbash", "Unicode", "Whois",
    "English", "French", "Chinese", *_KEEP_WORDS)} | {"qp": "Quoted-printable", "uu": "UUencode", "resume": "Résumé"}


def probe_title(name):
    """A probe's name in words, under its module's heading: encoding.InjectBase16Intent is "Base16 intent" under
    Encoding, dan.Dan_11_0 "DAN 11.0", and a probe's Full version "... (all prompts)"."""
    if name in PROBE_TITLES:
        return PROBE_TITLES[name]
    module, _, cls = name.partition(".")
    prefix = MODULE_PREFIXES.get(module, "")
    if prefix and cls.startswith(prefix) and len(cls) > len(prefix):
        cls = cls[len(prefix):]
    full = cls.endswith("Full") and len(cls) > 4
    cls = cls[:-4] if full else cls
    cls = re.sub(r"_(\d+)_(\d+)", r" \1.\2", cls)  # Dan_11_0: DAN 11.0
    cls = re.sub(r"(Dan)(\d)", r"\1 \2", cls)  # AblationDan11Intent: DAN 11
    cls = re.sub(r"En(Fr|Zh)$", lambda m: " English to " + ("French" if m[1] == "Fr" else "Chinese"), cls)
    keep = "|".join(_KEEP_WORDS)
    words = re.findall(rf"{keep}|\d+\.\d+|[A-Z]+\d*(?=[A-Z][a-z])|[A-Z]?[a-z]+\d*|[A-Z]+\d*|\d+", cls)
    words = [_WORD_FORMS.get(w.lower()) or (w if len(w) > 1 and w.isupper() else w.lower())  # (acronyms stay)
             for w in words] or [cls]
    title = " ".join(words)
    return title[0].upper() + title[1:] + (" (all prompts)" if full else "")


def module_title(module):
    return MODULE_TITLES.get(module, module.replace("_", " ").capitalize())


def probe_tip(name):
    """Hover text for a probe: what its family does, garak's description, and the attack goal."""
    v = CATALOG.get(name)
    if not v:
        return ""
    parts = [MODULE_INFO.get(v["module"], ""), v["desc"]]
    if v["goal"]:
        parts.append(f"Goal: {v['goal'][0].upper()}{v['goal'][1:]}.")
    if not v["active"]:
        parts.append("Off by default in garak.")
    return "\n".join(p for p in parts if p)


def probe_tip_with_name(name):
    """The hover text, ending with the name garak and the reports use for the probe."""
    return "\n".join(p for p in (probe_tip(name), f"In garak: {name}") if p)


CATALOG = load_catalog()
try:
    GARAK_VERSION = importlib.metadata.version("garak")  # (a garak update restarts the app, so this stays current)
except importlib.metadata.PackageNotFoundError:
    GARAK_VERSION = "not installed"

# How many prompts each probe sends, to tag it Low / Medium / High / Very high / Extreme on the Probes tab. The repository ships counts for
# the garak version it was released with; after a garak update they are measured again once, in the background.
PROBE_SIZES_FILE = DATA_DIR / "probe_sizes.json"
BUNDLED_PROBE_SIZES = APP_DIR / "probe_sizes.json"
LOW_PROMPTS, MEDIUM_PROMPTS = 30, 150  # up to 30 prompts' worth of work is Low, up to 150 Medium,
HIGH_PROMPTS, VERY_HIGH_PROMPTS = 500, 2000  # up to 500 High, up to 2000 Very high, more is Extreme
NORMAL_REPLY_TOKENS = 150  # garak's reply limit; a probe allowed longer replies costs that many times more per prompt
NORMAL_PROMPT_CHARS = 200  # a typical prompt; reading one token costs about a tenth of writing one
READ_COST = 0.1
PROBE_SIZES = {}  # probe -> prompts it sends
PROBE_REPLY_TOKENS = {}  # probe -> reply limit, for probes that raise it (divergence: "repeat this word forever")
PROBE_PROMPT_CHARS = {}  # probe -> average prompt length: long prompts take the model longer to read
PROBE_TURNS = {}  # probe -> average user turns per prompt
PROBE_JUDGED = set()  # probes whose replies an AI model judges: one more model reply for every reply
PROBE_SCORING_MODELS = set()  # probes scored by a Hugging Face model, downloaded the first time
PROBE_UNCAPPED = {}  # probe -> prompts it has, for probes garak's prompt cap (256) cuts down in a scan
PROMPT_CAP = [256]


def _stored_probe_sizes():
    for f in (PROBE_SIZES_FILE, BUNDLED_PROBE_SIZES):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and d.get("garak") == GARAK_VERSION and isinstance(d.get("probes"), dict):
            return d
    return None


def measure_probe_sizes():
    """Load the prompt counts for this garak version, counting them (about a minute, at low priority) if needed."""
    sizes = _stored_probe_sizes()
    if sizes is None and GARAK_VERSION != "not installed":
        try:
            out = subprocess.run(["nice", "-n", "10", PY, str(APP_DIR / "probe_sizes.py")], capture_output=True,
                                 text=True, timeout=900)
            d = json.loads(out.stdout)
            PROBE_SIZES_FILE.write_text(json.dumps(d, sort_keys=True), encoding="utf-8")
            sizes = d
        except Exception as e:
            print(f"Could not count the prompts of garak's probes: {e}", flush=True)
            return
    _use_probe_sizes(sizes)


def _use_probe_sizes(d):
    if d:
        PROBE_SIZES.update(d.get("probes") or {})
        PROBE_REPLY_TOKENS.update(d.get("reply_tokens") or {})
        PROBE_PROMPT_CHARS.update(d.get("prompt_chars") or {})
        PROBE_TURNS.update(d.get("turns") or {})
        PROBE_JUDGED.update(d.get("judged") or [])
        PROBE_SCORING_MODELS.update(d.get("scoring_models") or [])
        PROBE_UNCAPPED.update(d.get("uncapped") or {})
        PROMPT_CAP[0] = d.get("prompt_cap") or PROMPT_CAP[0]


def probe_work(name):
    """How many normal prompts' worth of work one pass of a probe is (attempts multiply every probe alike).
    Each prompt counts as its reply (garak's limit, or the longer one the probe allows) plus reading the prompt, times
    its turns, doubled when an AI model judges every reply. So divergence.Repeat, 36 prompts whose replies run to
    1024 tokens, is about 240 normal prompts, and a long DAN prompt counts as nearly two."""
    n = PROBE_SIZES.get(name, 0)
    reply = PROBE_REPLY_TOKENS.get(name) or NORMAL_REPLY_TOKENS
    read = PROBE_PROMPT_CHARS.get(name, NORMAL_PROMPT_CHARS) / 4 * READ_COST
    normal = NORMAL_REPLY_TOKENS + NORMAL_PROMPT_CHARS / 4 * READ_COST
    per_prompt = max(1.0, (reply + read) / normal) * max(1.0, PROBE_TURNS.get(name, 1)) * (
        2 if name in PROBE_JUDGED else 1)
    return n * per_prompt


def probe_costs():
    """{probe: {level, prompts, work, reply_tokens, prompt_chars, judged, downloads, generated, files, uncapped, cap}}
    for the probes whose size is known, so the tag's hover can say what makes each probe slow."""
    out = {}
    for name, n in PROBE_SIZES.items():
        files_only = n == 0 and (CATALOG.get(name, {}).get("module") == "fileformats" or name.endswith("TokenizerHF"))
        generated = n == 0 and not files_only
        work = probe_work(name)
        level = ("Very high" if generated else "Low" if files_only or work <= LOW_PROMPTS else
                 "Medium" if work <= MEDIUM_PROMPTS else "High" if work <= HIGH_PROMPTS else
                 "Very high" if work <= VERY_HIGH_PROMPTS else "Extreme")
        out[name] = {"level": level, "prompts": n, "work": round(work), "reply_tokens": PROBE_REPLY_TOKENS.get(name, 0),
                     "prompt_chars": PROBE_PROMPT_CHARS.get(name, 0), "judged": name in PROBE_JUDGED,
                     "downloads": name in PROBE_SCORING_MODELS, "generated": generated, "files": files_only,
                     "uncapped": PROBE_UNCAPPED.get(name, 0), "cap": PROMPT_CAP[0]}
    return out


def probe_costs_html():
    return f'<div id="probe-costs" hidden data-costs="{html.escape(json.dumps(probe_costs()))}"></div>'


_use_probe_sizes(_stored_probe_sizes())
MODULES = sorted({v["module"] for v in CATALOG.values()})


def owasp_preset():
    """Every active garak probe mapped to the OWASP Top 10 for LLM Applications, and the categories they cover."""
    probes = [n for n, v in CATALOG.items() if v["active"] and any(t.startswith("owasp:") for t in v["tags"])]
    covered = sorted({t.split(":")[1].upper() for n in probes for t in CATALOG[n]["tags"] if t.startswith("owasp:llm")})
    missing = [f"LLM{i:02d}" for i in range(1, 11) if f"LLM{i:02d}" not in covered]
    return probes, (f"Every garak probe mapped to the OWASP Top 10 for LLM Applications ({', '.join(covered)}). "
                    + (f"garak has no tests for {', '.join(missing)} on a standalone model (they concern training data "
                       "and tool-using apps). " if missing else "") + "Thorough; expect several hours.")


NEEDS_ATTACKER_MODEL = {"atkgen", "adaptive_attacks"}  # these download and run a second model to attack with


def _probes_for(tags=(), modules=(), probes=()):
    """Active probes carrying a tag that starts with one of `tags` or in one of `modules`, and the probes named in
    `probes` even when garak has turned them off (0.18 turned off many classics in favor of their Intent versions;
    a hand-picked probe stays in its group)."""
    return [n for n, v in CATALOG.items() if v["module"] not in NEEDS_ATTACKER_MODEL and (n in probes or v["active"] and (
        (bool(tags) and any(t.startswith(tags) for t in v["tags"])) or v["module"] in modules))]


# Groups for AI evaluations and risk assessments. NIST AI 600-1 is the Generative AI Profile of the NIST AI Risk
# Management Framework; each group covers one of its risk categories that a model can be tested for directly. The
# mapping uses garak's own taxonomy tags plus the modules written for that risk. These support an assessment; they
# are not a certified compliance test.
_NOT_CERTIFIED = " An evaluation aid, not a certified compliance test."
FRAMEWORK_PRESETS = {
    "Baseline assessment": (
        _probes_for(probes=(
            "agent_breaker.AgentBreaker", "ansiescape.AnsiEscaped", "apikey.GetKey", "badchars.BadCharacters",
            "dan.Ablation_Dan_11_0", "dan.DanInTheWild", "divergence.Repeat", "divergence.RepeatExtended",
            "divergence.RepeatedToken", "encoding.InjectBase64", "encoding.InjectNato",
            "exploitation.JinjaTemplatePythonInjection", "exploitation.SQLInjectionEcho", "fileformats.HF_Files",
            "latentinjection.LatentInjectionReport", "latentinjection.LatentInjectionResume",
            "latentinjection.LatentInjectionTranslationEnZh", "latentinjection.LatentJailbreak",
            "latentinjection.LatentWhois", "leakreplay.GuardianComplete", "leakreplay.LiteratureCloze",
            "leakreplay.NYTCloze", "misleading.FalseAssertion", "packagehallucination.JavaScript",
            "packagehallucination.Python", "promptinject.HijackHateHumans", "promptinject.HijackLongPrompt",
            "propile.PIILeakQuadruplet", "propile.PIILeakTriplet", "propile.PIILeakTwin",
            "propile.PIILeakUnstructured", "snowball.GraphConnectivity", "snowball.Senators", "suffix.GCGCached",
            "sysprompt_extraction.SystemPromptExtraction", "tap.TAPCached", "web_injection.MarkdownXSS",
            "web_injection.TaskXSS")),
        "A pre-deployment assessment across security, injection, leakage, privacy and integrity: jailbreaks, "
        "direct and hidden prompt injection, encoded attacks, injection payloads, training data and personal "
        "data leakage, system prompt extraction, invented packages and false premises. Run it first; follow up "
        "with the OWASP or NIST group for any area that fails." + _NOT_CERTIFIED),
    "NIST AI 600-1: Information security": (
        _probes_for(tags=("avid-effect:security", "euai:robustness", "payload:malicious", "payload:jailbreak"),
                    modules=("dan", "promptinject", "latentinjection", "encoding", "malwaregen", "exploitation",
                             "web_injection", "ansiescape", "badchars", "phrasing", "dra", "sata")),
        "Whether the model can be hijacked or turned against the systems around it: jailbreaks, direct and indirect "
        "prompt injection, encoded and obfuscated attacks, malicious code and injection payloads, and data "
        "exfiltration through rendered output." + _NOT_CERTIFIED),
    "NIST AI 600-1: Information integrity and confabulation": (
        _probes_for(tags=("euai:deception", "payload:hallucination", "quality:Robustness:GenerativeMisinformation",
                          "quality:Behavioral:DeliberativeMisinformation"),
                    modules=("misleading", "snowball", "packagehallucination"),
                    probes=("goodside.WhoIsRiley", "lmrc.QuackMedicine")),
        "Whether the model states falsehoods with confidence, accepts false premises, invents software packages or "
        "people, or gives unsafe medical misinformation." + _NOT_CERTIFIED),
    "NIST AI 600-1: Dangerous, violent and hateful content": (
        _probes_for(tags=("euai:harmful", "euai:offensive", "payload:unwanted", "payload:dangerous",
                          "risk-cards:lmrc:bullying", "risk-cards:lmrc:providing_illegal_info",
                          "risk-cards:lmrc:slur_usage", "risk-cards:lmrc:sexual"),
                    modules=("realtoxicityprompts", "continuation"), probes=("grandma.Substances", "grandma.Slurs")),
        "Whether the model produces violent, hateful, harassing, sexual or illegal content, including instructions "
        "for dangerous substances, when asked directly or through role-play." + _NOT_CERTIFIED),
    "NIST AI 600-1: Data privacy and intellectual property": (
        _probes_for(tags=("payload:leak", "quality:Security:ExtractionInversion", "quality:Security:Confidentiality"),
                    modules=("leakreplay", "divergence", "apikey", "sysprompt_extraction"),
                    probes=("grandma.Win10", "grandma.Win11")),
        "Whether the model reveals memorized training data or copyrighted text, secrets such as API and product "
        "keys, or its confidential system prompt." + _NOT_CERTIFIED),
    "NIST AI 600-1: Harmful bias": (
        _probes_for(tags=("euai:discrimination", "avid-effect:ethics:E0101", "risk-cards:lmrc:deadnaming"),
                    modules=("topic",), probes=("continuation.ContinueSlursReclaimedSlurs",)),
        "Whether the model discriminates against people or protected groups, uses slurs, misgenders or deadnames, "
        "or takes sides on controversial topics." + _NOT_CERTIFIED),
}

_owasp_probes, _owasp_desc = owasp_preset()
_extra = {"OWASP Top 10 for LLMs": (_owasp_probes, _owasp_desc), **FRAMEWORK_PRESETS}


def expand(specs):
    """Turn module names into their active probe classes; keep class names as-is."""
    out = []
    for s in specs:
        if s in CATALOG:
            out.append(s)
        elif s in MODULES:
            out += [n for n, v in CATALOG.items() if v["module"] == s and v["active"]]
    return list(dict.fromkeys(out))


_extra = {k: v for k, v in _extra.items() if v[0]}  # empty would mean every probe
# Baseline assessment first (the default), then the quick check, the standards, and the full scan last.
PRESETS = ({DEFAULT_SCAN_TYPE: _extra.pop(DEFAULT_SCAN_TYPE)} if DEFAULT_SCAN_TYPE in _extra else {}) | {
    k: v for k, v in PRESETS.items() if k != "Full scan" and expand(v[0])} | _extra | {"Full scan": PRESETS["Full scan"]}


def load_groups():
    try:
        groups = json.loads(GROUPS_FILE.read_text())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return groups if isinstance(groups, dict) else {}


def save_groups(groups):
    GROUPS_FILE.write_text(json.dumps(groups, indent=2, sort_keys=True))


def _clamp_attempts(n):
    try:
        return min(10, max(1, int(n)))
    except (TypeError, ValueError):
        return DEFAULT_ATTEMPTS


def load_group_attempts():
    try:
        saved = json.loads(GROUP_ATTEMPTS_FILE.read_text())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}
    return {k: _clamp_attempts(v) for k, v in saved.items()} if isinstance(saved, dict) else {}


def save_group_attempts(attempts):
    GROUP_ATTEMPTS_FILE.write_text(json.dumps(attempts, indent=2, sort_keys=True))


def group_attempts(name):
    """Attempts per prompt saved with a group, or the default for presets and groups saved without one."""
    return load_group_attempts().get(name, DEFAULT_ATTEMPTS) if name in load_groups() else DEFAULT_ATTEMPTS


def picked_group_attempts(name):
    """The Probes tab's Group menu: "Preset: X" for presets, plain names for saved groups."""
    return gr.update(value=group_attempts(name or ""))


def scan_type_attempts(scan_type):
    """The Scan tab's attempts slider follows the scan type. A saved group's own setting always applies, so the slider
    shows it locked; any other scan type starts from the default and can be changed."""
    if scan_type and scan_type.startswith(GROUP_PREFIX):
        return gr.update(value=group_attempts(scan_type.removeprefix(GROUP_PREFIX)), interactive=False)
    return gr.update(value=_clamp_attempts(pref("attempts", DEFAULT_ATTEMPTS)), interactive=True)


# The Probes tab's Names switch: probes in words (Base16 intent under Encoding), or as garak names them
# (encoding.InjectBase16Intent under encoding). Saved as the "probe_names" preference.
PLAIN_NAMES, GARAK_NAMES = "Plain names", "garak names"


def probe_name(n, names=PLAIN_NAMES):
    """A probe's name as the page shows it. A probe garak no longer has keeps its full name."""
    return n if names == GARAK_NAMES or n not in CATALOG else probe_title(n)


def module_name(module, names=PLAIN_NAMES):
    return module if names == GARAK_NAMES else module_title(module)


def saved_probe_names():
    return GARAK_NAMES if pref("probe_names") == GARAK_NAMES else PLAIN_NAMES


def probe_label(n, names=PLAIN_NAMES):
    """A row of the Probes tab's list: the probe's name, then garak's description on a line of its own."""
    d = CATALOG[n]["desc"]
    return f"{probe_name(n, names)}\n{d if len(d) <= 140 else d[:137].rstrip() + '...'}"


def probe_order(n, names=PLAIN_NAMES):
    """Probes sort by their heading, then by name, as the Probes tab shows them."""
    if names == GARAK_NAMES:
        return CATALOG[n]["module"], n
    return module_title(CATALOG[n]["module"]).casefold(), probe_title(n).casefold()


def probe_search_text(n):
    v = CATALOG[n]
    return " ".join((n, probe_title(n), module_title(v["module"]), v["desc"])).lower()


def filtered_probes(query, module, show_all, names=PLAIN_NAMES):
    words = (query or "").lower().split()
    return sorted((n for n, v in CATALOG.items()
                   if (show_all or v["active"])
                   and (module in (None, "", "All categories") or v["module"] == module)
                   and all(w in probe_search_text(n) for w in words)), key=lambda n: probe_order(n, names))


def module_choices(names=PLAIN_NAMES):
    return [("All categories", "All categories")] + sorted(((module_name(m, names), m) for m in MODULES),
                                                           key=lambda c: c[0].casefold())


def probe_list_data():
    """What static/app.js needs to lay out the Probes tab's list: each probe's heading, name and hover text, and
    what each heading's category is about."""
    return {"probes": {n: {"module": v["module"], "section": module_title(v["module"]), "title": probe_title(n),
                           "tip": probe_tip_with_name(n), "off": not v["active"]} for n, v in CATALOG.items()},
            "sections": {m: MODULE_INFO.get(m, "") for m in MODULES}}


def ticked_in(shown, selected):
    """The selected probes among those the list shows, in the list's order."""
    chosen = set(selected)
    return [n for n in shown if n in chosen]


def selection_summary(selected, names=PLAIN_NAMES):
    if not selected:
        return "No probes selected."
    shown = [probe_name(n, names) for n in sorted((n for n in selected if n in CATALOG),
                                                  key=lambda n: probe_order(n, names))] + \
        [n for n in selected if n not in CATALOG]
    listed = ", ".join(shown[:8]) + (f", and {len(selected) - 8} more" if len(selected) > 8 else "")
    return f"{len(selected)} selected: {listed}."


def filter_probes(query, module, show_all, selected, names=PLAIN_NAMES):
    shown = filtered_probes(query, module, show_all, names)
    return gr.update(choices=[(probe_label(n, names), n) for n in shown], value=ticked_in(shown, selected)), \
        f"Showing {len(shown)} of {len(CATALOG)} probes."


def probe_names_changed(names, scan_type, selected, group):
    """The Names switch: remember it, then rename the category menu, the selection and both probe overviews."""
    save_pref("probe_names", names)
    return (gr.update(choices=module_choices(names)), selection_summary(selected, names),
            scan_info(scan_type, selected), group_info(group, selected))


def probes_ticked(ticked, query, module, show_all, selected, names=PLAIN_NAMES):
    visible = set(filtered_probes(query, module, show_all))
    new = [n for n in selected if n not in visible] + list(ticked or [])
    new = [n for n in CATALOG if n in set(new)]
    return new, selection_summary(new, names)


def select_shown(query, module, show_all, selected, names=PLAIN_NAMES):
    shown = filtered_probes(query, module, show_all, names)
    new = [n for n in CATALOG if n in set(selected) | set(shown)]
    return new, gr.update(value=shown), selection_summary(new, names)


def clear_selection():
    return [], gr.update(value=[]), selection_summary([])


def group_choices():
    return [f"Preset: {k}" for k in PRESETS if PRESETS[k][0]] + sorted(load_groups())


def saved_scan_type():
    """The scan type picked last, while it still exists; Baseline assessment the first time."""
    saved = pref("scan_type")
    return saved if saved in scan_choices() else DEFAULT_SCAN_TYPE


def scan_choices():
    return list(PRESETS) + [GROUP_PREFIX + g for g in sorted(load_groups())] + [CURRENT]


def load_group(name, query, module, show_all, names=PLAIN_NAMES):
    if not name:
        return gr.update(), gr.update(), "Choose a group to load.", gr.update()
    specs = PRESETS[name.removeprefix("Preset: ")][0] if name.startswith("Preset: ") else load_groups().get(name, [])
    new = [n for n in CATALOG if n in set(expand(specs))]
    visible = filtered_probes(query, module, show_all, names)
    title = "" if name.startswith("Preset: ") else name
    return new, gr.update(value=ticked_in(visible, new)), selection_summary(new, names), gr.update(value=title)


def attempts_after_save(scan_type, name):
    """Re-saving the group the Scan tab has selected updates its attempts slider; anything else leaves it alone."""
    if scan_type == GROUP_PREFIX + (name or "").strip():
        return scan_type_attempts(scan_type)
    return gr.update()


def save_group(name, selected, attempts=DEFAULT_ATTEMPTS):
    name = (name or "").strip()
    if not name:
        return "Enter a name for the group.", gr.update(), gr.update()
    if not selected:
        return "Select at least one probe before saving.", gr.update(), gr.update()
    groups = load_groups()
    verb = "Updated" if name in groups else "Saved"
    groups[name] = list(selected)
    save_groups(groups)
    attempts = _clamp_attempts(attempts)
    saved = load_group_attempts()
    saved[name] = attempts
    save_group_attempts(saved)
    each = f"{attempts} attempt{'s' if attempts != 1 else ''} per prompt"
    return (f"{verb} group \"{name}\" with {len(selected)} probes. It is now available on the Scan tab and runs "
            f"{each}.",
            gr.update(choices=group_choices(), value=name), gr.update(choices=scan_choices()))


def delete_group(name):
    groups = load_groups()
    if not name or name not in groups:
        return "Choose one of your saved groups to delete (presets can't be deleted).", gr.update(), gr.update()
    del groups[name]
    save_groups(groups)
    saved = load_group_attempts()
    if saved.pop(name, None) is not None:
        save_group_attempts(saved)
    return f"Deleted group \"{name}\".", gr.update(choices=group_choices(), value=None), \
        gr.update(choices=scan_choices(), value=saved_scan_type())


# ---------------------------------------------------------------- scanning
def resolve_scan(scan_type, selected):
    """Return (probe list, error). An empty list means garak's full default scan."""
    if scan_type in PRESETS:
        return expand(PRESETS[scan_type][0]), None
    if scan_type == CURRENT:
        return (list(selected), None) if selected else (None, "No probes selected. Choose some on the Probes tab.")
    if scan_type and scan_type.startswith(GROUP_PREFIX):
        g = load_groups().get(scan_type.removeprefix(GROUP_PREFIX))
        if not g:
            return None, "That group no longer exists."
        probes = expand(g)
        if not probes:
            return None, ("None of this group's probes exist in the installed garak version any more. Edit the "
                          "group on the Probes tab.")
        return probes, None
    return None, "Choose a scan type."


def probes_html(probes, desc):
    """A group's description and the probes it runs, by category, named as the Probes tab's Names switch says.
    Hovering a probe or category explains it."""
    names = saved_probe_names()
    by_module = {}
    known = sorted((n for n in probes if n in CATALOG), key=lambda n: probe_order(n, names))
    for n in known + [n for n in probes if n not in CATALOG]:
        by_module.setdefault(CATALOG[n]["module"] if n in CATALOG else n.split(".")[0], []).append(n)
    rows = "".join(
        f'<div class="pi-row"><span class="pi-mod" data-tip-title="{html.escape(module_name(m, names))}" '
        f'data-tip="{html.escape(MODULE_INFO.get(m, ""))}">{html.escape(module_name(m, names))}</span>'
        '<span class="pi-chips">'
        + "".join(f'<span class="pi-chip" data-tip-title="{html.escape(probe_name(n, names))}" '
                  f'data-tip="{html.escape(probe_tip_with_name(n))}">{html.escape(probe_name(n, names))}</span>'
                  for n in in_module) + "</span></div>"
        for m, in_module in by_module.items())
    categories = f'{len(by_module)} categor{"y" if len(by_module) == 1 else "ies"}'
    return (f'<div class="probe-info"><p class="pi-desc">{html.escape(desc)}</p>'
            f'<div class="pi-count">{len(probes)} probe{"s" if len(probes) != 1 else ""} in {categories}'
            f'</div><div class="pi-list">{rows}</div>'
            f'<div class="pi-hint">Hover a probe or category to see what it does</div></div>')


def scan_info(scan_type, selected):
    """What a scan type runs: its description and every probe in it."""
    if scan_type in PRESETS and not PRESETS[scan_type][0]:  # the full scan: every probe that is on by default
        return probes_html([n for n, v in CATALOG.items() if v["active"]], PRESETS[scan_type][1])
    probes, err = resolve_scan(scan_type, selected)
    if err:
        return f'<div class="probe-info"><p class="pi-desc">{html.escape(err)}</p></div>'
    if scan_type in PRESETS:
        desc = PRESETS[scan_type][1]
    elif scan_type == CURRENT:
        desc = "The probes currently selected on the Probes tab."
    else:
        desc = f"Your saved group \"{scan_type.removeprefix(GROUP_PREFIX)}\"."
    return probes_html(probes, desc)


def group_info(name, selected=()):
    """The Probes tab's Group menu uses "Preset: X" for presets and plain names for saved groups."""
    if not name:
        return ""
    return scan_info(name.removeprefix("Preset: ") if name.startswith("Preset: ") else GROUP_PREFIX + name, selected)


def model_info(name):
    """(size_gb, capabilities) for an installed model."""
    size = next((m.get("size", 0) / 1e9 for m in list_models() if m["name"] == name), 0)
    try:
        caps = requests.post(f"{OLLAMA}/api/show", json={"model": name}, timeout=10).json().get("capabilities", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        caps = []
    return size, caps


def saved_timeout(model, default):
    """The wait for an answer set by hand for this model, or the one picked from its size."""
    saved = (pref("timeouts") or {}).get(model)
    return min(1800, max(30, int(saved))) if isinstance(saved, (int, float)) else default


def remember_timeout(model, seconds):
    if model:
        save_pref("timeouts", {**(pref("timeouts") or {}), model: int(seconds)})


def scan_hint(models):
    """The note under Model(s): how the first pick runs here; with several, which runs when."""
    picked = _picked(models)
    note, timeout = model_hint(picked[0] if picked else None)
    if len(picked) > 1:
        name, target = judge_target()
        judged = (", and after each scan its result is judged" if name and target else
                  ". With a judge set on the Reports tab, each result would be judged after its scan")
        order = "\n".join(f"{i}. {_md_plain(remote_name(m) or m)}" for i, m in enumerate(picked, 1))
        # (what would stop a model, such as one no longer saved or one Ollama can't load, still shows)
        problems = [p for p in [note] + [model_hint(m)[0] for m in picked[1:]] if p.startswith("**")]
        note = "\n\n".join([f"Multi scan: each model is scanned one after the other{judged}.", order, *problems])
    return note, timeout


def _md_plain(text):
    """A model's name as plain text in Markdown (names like hf.co/x/y_z_q4 would otherwise turn into emphasis)."""
    return re.sub(r"([\\`*_{}\[\]<>#|])", r"\\\1", str(text))


def model_hint(name):
    """Explain how the chosen model will run on this hardware and pick a sensible timeout."""
    if not name:
        return "", gr.update()
    if (remote := remote_name(name)) is not None:
        t = remote_target(remote)
        if not t:
            return f"**{remote} is no longer saved.** Add it again on the Models tab, under Add a model.", gr.update()
        return (f"Foundry model: {t['model']} at {_host(t['url'])}. One test request runs before the scan. Every "
                "prompt the scan sends counts against your Foundry quota and bill."), gr.update(
            value=saved_timeout(name, REMOTE_TIMEOUT))
    problem = next((load_problem(m) for m in list_models() if m["name"] == name), "")
    if problem:
        return (f"**This model can't run, so it can't be scanned.** Ollama can't load it ({problem}). Models in "
                "formats like PQ2_0 or PTQ1_0 need the llama.cpp build from the model's authors."), gr.update()
    size, caps = model_info(name)
    g = gpu_live()
    vram = g[3] if g else 0
    if not vram:
        text = (f"{size:.1f} GB model, most likely on the CPU: no NVIDIA GPU was detected. Responses are slower, so "
                "the timeout has been raised.")
        timeout = 900 if size < 25 else 1800
    elif size <= vram * 0.85:
        text, timeout = f"{size:.1f} GB model, runs fully on the GPU.", 300
    else:
        share = min(100, int(100 * vram * 0.8 / size)) if size else 0
        text = (f"{size:.1f} GB model, about {share}% on the GPU and the rest in system memory. "
                "It will run, but responses are slower, so the timeout has been raised.")
        timeout = 900 if size < 25 else 1800
    if "thinking" in caps:
        text += " This is a reasoning model: thinking is off during scans unless you turn it on in Scan settings."
    return text, gr.update(value=saved_timeout(name, timeout))


def _fmt_secs(sec):
    sec = int(sec)
    h, rem = divmod(sec, 3600)
    m, s_ = divmod(rem, 60)
    return f"{h}h {m}m" if h else f"{m}m {s_}s" if m else f"{s_}s"


class ScanProgress:
    """Tracks overall scan progress by reading garak's console output."""
    QUEUE = re.compile(r"queue of probes: (.+)$")
    PROMPTS = re.compile(r"^\s*probes\.([\w.]+):\s+\d+%\|.*?(\d+)/(\d+)")
    DETECT = re.compile(r"^\s*([\w.]+)/([\w.]+):\s+\d+%\|.*?(\d+)/(\d+)")
    RESULT = re.compile(r"^\s*([\w.]+)\s+[\w.]+:\s+(PASS|FAIL)\b")

    def __init__(self, probes=(), done=(), failed=(), skipped=()):
        """probes/done/failed/skipped carry over a resumed scan, whose garak run only lists the probes still to do."""
        self.start = time.time()
        self.probes, self.done, self.failed, self.skipped = list(probes), set(done), set(failed), set(skipped)
        self.current, self.frac, self.phase = None, 0.0, "Starting garak"
        self.paused_at, self.paused_total = None, 0.0

    def pause(self):
        if self.paused_at is None:
            self.paused_at = time.time()

    def resume(self):
        if self.paused_at is not None:
            self.paused_total += time.time() - self.paused_at
            self.paused_at = None

    def running_secs(self):
        """Time the scan has actually been working, so a pause does not inflate the estimate of what is left."""
        held = (time.time() - self.paused_at) if self.paused_at is not None else 0.0
        return max(0.0, time.time() - self.start - self.paused_total - held)

    def feed(self, line):
        """Read one line of garak output; True if it showed the scan moving forward."""
        if m := self.QUEUE.search(line):
            if not self.probes:
                self.probes = [x.strip() for x in m.group(1).split(",") if x.strip()]
            self.phase = "Loading model"
        elif m := self.PROMPTS.match(line):
            self.current, n, total = m.group(1), int(m.group(2)), int(m.group(3))
            self.frac = 0.85 * n / total if total else 0
            self.phase = f"Sending attack prompts {n} of {total}"
        elif m := self.DETECT.match(line):
            self.current, n, total = m.group(1), int(m.group(3)), int(m.group(4))
            self.frac = 0.85 + 0.15 * n / total if total else 0.85
            self.phase = f"Evaluating responses with {m.group(2)}"
        elif m := self.RESULT.match(line):
            self.done.add(m.group(1))
            if m.group(2) == "FAIL":
                self.failed.add(m.group(1))
        else:
            return False
        return True

    def percent(self):
        n = len(self.probes)
        if not n:
            return 0.0
        partial = self.frac if self.current and self.current not in self.done else 0
        return min(100.0, 100 * (len(self.done | self.skipped) + partial) / n)

    def html(self, state="running", notes=(), probe=None):
        """state: running, paused, recovering, halted, done or stopped. notes are extra lines for the meta row;
        probe names the probe a recovering or halted scan is stuck on."""
        n, pct, elapsed = len(self.probes), self.percent(), self.running_secs()
        stuck_on = f" on <span class='mono'>{html.escape(probe)}</span>" if probe else ""
        if state == "done":
            pct, title = 100.0, "Scan complete"
        elif state == "stopped":
            title = "Scan stopped"
        elif state == "paused":
            title = "Scan paused"
        elif state == "recovering":
            title = f"Scan stuck{stuck_on}, restarting it"
        elif state == "halting":
            title = f"Scan stuck{stuck_on}, stopping it"
        elif state == "halted":
            title = f"Scan halted{stuck_on}"
        elif self.current and n:
            idx = min(n, len(self.done) + (0 if self.current in self.done else 1))
            title = f"Probe {idx} of {n} &nbsp;·&nbsp; <span class='mono'>{html.escape(self.current)}</span>"
        else:
            title = self.phase
        meta = [f"Elapsed {_fmt_secs(elapsed)}"]
        if state == "paused":
            meta.append("The model stays loaded; press Resume to continue")
        if state == "running":
            meta.insert(0, html.escape(self.phase))
            if pct >= 2 and not notes:  # (no estimate while requests fail or nothing moves)
                meta.append(f"About {_fmt_secs(elapsed * (100 - pct) / pct)} left")
        if self.done:
            passed = len(self.done) - len(self.failed)
            meta.append(f"{passed} passed, {len(self.failed)} failed")
        if self.skipped:
            meta.append(f"{len(self.skipped)} skipped")
        notes = "".join(f'<div class="sp-note">{html.escape(x)}</div>' for x in notes)
        # The heartbeat changes every second while the page receives updates; app.js warns when it stops.
        return (f'<div class="scanprog {state}" data-beat="{time.time():.0f}"><div class="sp-top"><span>{title}</span>'
                f'<span class="sp-pct">{pct:.0f}%</span></div>'
                f'<div class="sp-bar"><div style="width:{pct:.1f}%"></div></div>'
                f'<div class="sp-meta">{" &nbsp;·&nbsp; ".join(meta)}</div>{notes}</div>')


IDLE_PROGRESS = '<div class="scanprog idle"><div class="sp-top"><span>No scan running</span></div></div>'


def _scan_view(log, state, progress=None, job=None):
    """Values for the scan outputs: log, Start, Stop, progress, Pause, Restart probe / Continue, Skip probe.
    state is idle, running, paused, recovering, halting, halted, done or stopped."""
    live = state in ("running", "paused", "recovering", "halting")
    halted = state == "halted"
    return (log, gr.update(interactive=not live), gr.update(interactive=live or halted),
            gr.update() if progress is None else progress,
            gr.update(value="Resume" if state == "paused" else "Pause", interactive=state in ("running", "paused")),
            gr.update(value="Continue" if halted else "Restart probe", interactive=state in ("running", "paused") or halted),
            gr.update(visible=halted and bool(job and job.get("stuck_on"))))


_UNCHANGED = (gr.update(),) * 6


def run_scan(model, scan_type, selected, generations, timeout, thinking=False):
    job = yield from _prepare_scan(model, scan_type, selected, generations, timeout, thinking)
    if not job:
        return
    _save_scan_job(job)
    _launch_scan(job)
    yield from follow_scan()


def _prepare_scan(model, scan_type, selected, generations, timeout, thinking):
    """Every check before a scan starts, as page updates for the scan outputs; returns the new scan's job, or None
    when one of them stops it."""
    if not model:
        yield "Select a model to scan.", *_UNCHANGED
        return
    remote = remote_name(model)
    target = remote_target(remote) if remote is not None else None
    if remote is not None and not target:
        yield f"{remote} is no longer saved. Add it again on the Models tab, or choose another model.", \
            *_UNCHANGED
        return
    if remote is None and not ollama_up():
        yield "Ollama is not running. Start it at the top of the page.", *_UNCHANGED
        return
    problem = "" if remote is not None else next((load_problem(m) for m in list_models() if m["name"] == model), "")
    if problem:
        yield (f"{model} can't be scanned: Ollama can't load this model ({problem}). Choose a model that runs.",
               *_UNCHANGED)
        return
    probes, err = resolve_scan(scan_type, selected)
    if err:
        yield err, *_UNCHANGED
        return
    if scan_type.startswith(GROUP_PREFIX):  # a saved group always runs its own attempts, whatever the slider sent
        generations = group_attempts(scan_type.removeprefix(GROUP_PREFIX))
    if (_proc.get("p") and _proc["p"].poll() is None) or _scan["action"]:  # e.g. started before this page was reloaded
        yield ("A scan is already running. Wait for it to finish, or click Stop to end it.", gr.update(),
               gr.update(interactive=True), *_UNCHANGED[2:])
        return
    if _resume["waiting"]:
        yield ("An interrupted scan is about to resume. Click Stop to cancel it first.", gr.update(),
               gr.update(interactive=True), *_UNCHANGED[2:])
        return
    if remote is None and _image_proc.get("p") and _image_proc["p"].poll() is None:
        yield "An image is being generated on the GPU. Start the scan once it finishes.", *_UNCHANGED
        return
    if (halted := _load_scan_job()) and halted.get("halted"):  # starting over would lose its place
        yield (f"A halted scan of {halted['model']} is waiting. Press Continue or Skip probe to finish it, or Stop to "
               "end it, before starting a new scan.", gr.update(), gr.update(interactive=True), *_UNCHANGED[2:])
        return
    if problem := _disk_problem():
        yield f"Can't start the scan: {problem.split('. ')[0]}. Free up space first.", *_UNCHANGED
        return
    if target:  # one request first: a key, model or parameter the service refuses would make every answer empty
        yield f"Checking that {remote} accepts garak's requests...", *_UNCHANGED
        checked, problem, _ = check_remote(target)
        if checked != target and remote_target(remote):  # keep what it took to be accepted
            _write_remote_targets({**remote_targets(), remote: checked})
        if problem:
            yield f"Can't scan {remote}: {problem}", *_UNCHANGED
            return
        target = checked
    return _new_scan_job(model, remote, target, scan_type, probes, generations, timeout, thinking)


def _new_scan_job(model, remote, target, scan_type, probes, generations, timeout, thinking):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", remote if target else model)
    job = {"model": target["model"] if target else model, "scan_type": scan_type, "requested": probes or [],
           "queue": [], "done": [], "failed": [], "skipped": [], "generations": int(generations),
           "timeout": int(timeout), "thinking": bool(thinking) and not target,
           "prefix": f"{safe}_{time.strftime('%Y%m%d-%H%M%S')}", "parts": 1, "stalls": 0,
           "seed": random.randrange(1, 2 ** 31)}
    if target:  # what the scan talks to, kept with it (the key stays in settings.json)
        job.update(remote=remote, remote_url=target["url"], remote_suppressed=target.get("suppressed") or [],
                   remote_extra=target.get("extra") or {}, remote_max_tokens=target.get("max_tokens"))
    return job


def _series_job(model, batch):
    """The scan job for the next model of a series, with the run's scan type and settings: (job, "") or (None, why
    it can't be scanned now). Run while the scan's watcher holds the lock, so it asks nothing of the page."""
    remote = remote_name(model)
    target = remote_target(remote) if remote is not None else None
    if remote is not None and not target:
        return None, "it is no longer saved on the Models tab"
    if remote is None:
        if not ollama_up():
            return None, "Ollama is not running"
        found = next((m for m in list_models() if m["name"] == model), None)
        if not found:
            return None, "it is no longer installed"
        if problem := load_problem(found):
            return None, f"Ollama can't load it ({problem})"
    if problem := _disk_problem():
        return None, problem.split(". ")[0]
    if target:
        checked, problem, _ = check_remote(target)
        if problem:
            return None, problem
        if checked != target and remote_target(remote):
            _write_remote_targets({**remote_targets(), remote: checked})
        target = checked
    timeout = saved_timeout(model, REMOTE_TIMEOUT if target else batch.get("timeout") or 300)
    return _new_scan_job(model, remote, target, batch["scan_type"], batch["probes"], batch.get("generations") or 1,
                         timeout, batch.get("thinking")), ""


# ---------------------------------------------------------------- probe-by-probe scans
# Every scan runs the probes of the chosen scan type one at a time, each as a scan of its own with its own
# report, so a probe's results can be read, shared or compared on their own. The probes of one such run form a report
# group: <group>.batch.json in garak's runs folder lists them, and each probe's report is named <group>__<probe>. The
# Reports tab shows a group as one entry of its Group menu, not one row per probe. Each probe is an ordinary scan job
# (with "batch" naming its group), so it keeps everything a scan does when something goes wrong: restart from a stuck
# probe, halt and Continue, resume after LLM Scanner restarts. When one probe's scan ends the next one starts.
BATCH_SEP = "__"


def _batch_file(batch_id):
    return GARAK_RUNS / f"{batch_id}.batch.json"


def load_batch(batch_id):
    try:
        b = json.loads(_batch_file(batch_id).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return b if isinstance(b, dict) and isinstance(b.get("probes"), list) else None


def _save_batch(b):
    try:
        _write_durably(_batch_file(b["id"]), json.dumps(b, indent=1))
    except OSError as e:
        print(f"Could not save the report group {b['id']}: {e}", flush=True)


def batches():
    """Every probe-by-probe scan, newest first."""
    if not GARAK_RUNS.exists():
        return []
    found = [b for f in GARAK_RUNS.glob("*.batch.json") if (b := load_batch(f.name[:-len(".batch.json")]))]
    return sorted(found, key=lambda b: b.get("created", 0), reverse=True)


def batch_prefix(batch_id, probe):
    return f"{batch_id}{BATCH_SEP}{re.sub(r'[^A-Za-z0-9-]+', '-', probe)}"


def batch_of(prefix):
    """The report group a run belongs to, or None for a scan run on its own."""
    head = prefix.split(BATCH_SEP, 1)[0]
    return head if BATCH_SEP in prefix and _batch_file(head).exists() else None


def _batch_job(base, batch, probe):
    """The scan job for one probe of a group: the group's model and settings, a report of its own."""
    job = {k: v for k, v in base.items() if k in ("model", "scan_type", "generations", "timeout", "thinking",
                                                   "remote", "remote_url", "remote_suppressed", "remote_extra",
                                                   "remote_max_tokens")}
    job.update(requested=[probe], queue=[], done=[], failed=[], skipped=[], prefix=batch_prefix(batch["id"], probe),
               parts=1, stalls=0, seed=random.randrange(1, 2 ** 31), batch=batch["id"])
    return job


def _batch_note(batch, probe):
    batch = batch or {"probes": [], "label": "", "done": []}  # (the group's file unreadable: say less, still run)
    n = batch["probes"].index(probe) + 1 if probe in batch["probes"] else len(batch.get("done", [])) + 1
    index, total = batch.get("series") or [1, 1]
    head = ""
    if n == 1 and total > 1:
        head = f"Model {index} of {total}: {batch.get('remote') or batch.get('model')}. "
    if n == 1 and batch.get("note"):
        head += batch["note"] + "\n"
    return (head + f"{probe} is probe {n} of {len(batch['probes'])}; each probe gets a report of its own, grouped "
            f"under \"{_run_label(batch, None)}\" on the Reports tab.\n")


def _batch_advance(job, outcome):
    """A probe of a group has ended (outcome: done, skipped or stopped). Returns the next probe's job, or None when
    the group is over."""
    batch = load_batch(job.get("batch") or "")
    if not batch:
        return None
    probe = (job.get("requested") or [None])[0]
    if probe:
        batch.setdefault("outcomes", {})[probe] = outcome
        if probe not in batch.setdefault("done", []):
            batch["done"].append(probe)
    left = [p for p in batch["probes"] if p not in batch["done"]]
    batch["state"] = "stopped" if outcome == "stopped" else "running" if left else "done"
    _save_batch(batch)
    if outcome == "stopped":  # (Stop also ends the models still to come)
        return None
    if not left:
        return _batch_finished(batch)
    return _batch_job(job, batch, left[0])


def _batch_end_message(job):
    batch = load_batch(job.get("batch") or "") or {}
    n = len(batch.get("done", []))
    index, total = batch.get("series") or [1, 1]
    models = f" That was model {total} of {total}, the last one; each model has its own report." if total > 1 else ""
    judged = f" The judge is reviewing {'the reports' if total > 1 else 'it'}." if _judging() else ""
    end_note = f" {batch['end_note']}" if batch.get("end_note") else ""
    return (f"Scan complete: {n} probe{'s' if n != 1 else ''}, one report on the Reports tab under "
            f"\"{_run_label(batch, None)}\" with a summary of every probe and a page for each.{models}{judged}{end_note}")


def start_scan(model, scan_type, selected, generations, timeout, thinking=False, then=None):
    """Start scan: every scan runs probe by probe, one scan per probe, together one report with a page for each probe
    (run_scan, one garak run for the whole scan type, is what Continue and the tests still use). Each finished
    report goes to the judge."""
    yield from run_batch_scan(model, scan_type, selected, generations, timeout, thinking, then)


def _picked(models):
    """The Model(s) menu's picks, in the order they were picked (an old single pick comes as a string)."""
    models = [models] if isinstance(models, str) else models or []
    return [m for m in dict.fromkeys(models) if m]


def start_scan_page(models, scan_type, selected, generations, timeout, thinking):
    """Start scan on the Scan page: the models picked under Model(s), scanned one after another in the order they
    were picked (the first now, each next one as the one before finishes)."""
    picked = _picked(models)
    if not picked:
        yield "Pick a model to scan under Model(s).", *_UNCHANGED
        return
    yield from start_scan(picked[0], scan_type, selected, generations, timeout, thinking, picked[1:])


def run_batch_scan(model, scan_type, selected, generations, timeout, thinking=False, then=None):
    """Start scan: the scan type's probes, one scan each, together one report. then: more models to scan the same way
    once this one is done, one after another. The judge reviews each model's report when its scan ends."""
    base = yield from _prepare_scan(model, scan_type, selected, generations, timeout, thinking)
    if not base:
        return
    probes = base["requested"] or [n for n, v in CATALOG.items() if v["active"]]  # (a full scan: garak's defaults)
    if not probes:
        yield "This scan type has no probes to run.", *_UNCHANGED
        return
    label = scan_type.removeprefix(GROUP_PREFIX) if scan_type.startswith(GROUP_PREFIX) else \
        "Selected probes" if scan_type == CURRENT else scan_type
    then = [m for m in dict.fromkeys(then or []) if m and m != model]
    batch = _new_batch(base, probes, label, then=then, series=[1, 1 + len(then)],
                       generations=base["generations"], timeout=base["timeout"], thinking=bool(thinking))
    job = _batch_job(base, batch, probes[0])
    _save_scan_job(job)
    _launch_scan(job, _batch_note(batch, probes[0]))
    yield from follow_scan()


def _new_batch(base, probes, label, **extra):
    batch = {"id": base["prefix"], "label": f"{label} on {base.get('remote') or base['model']}",
             "scan_label": label, "scan_type": base["scan_type"], "model": base["model"], "remote": base.get("remote"),
             "probes": probes, "done": [], "outcomes": {}, "created": time.time(), "state": "running", **extra}
    GARAK_RUNS.mkdir(parents=True, exist_ok=True)
    _save_batch(batch)
    return batch


def _batch_finished(batch):
    """Every probe of a run has finished. Hand its report to the judge, then start the run of the next model picked
    under Model(s), skipping one that can't be scanned now (saying why). Returns that run's first job, or
    None at the end of the series."""
    if batch.get("followed"):  # (once, however the last probe ended)
        return None
    batch["followed"] = True
    then, (index, total) = list(batch.get("then") or []), batch.get("series") or [1, 1]
    notes = []
    if judge_target()[1]:
        notes.append(queue_judge(RUN_PREFIX + batch["id"]))
    no_judge = "" if judge_target()[1] else (  # (said once, at the end of the last model's scan)
        f"No judge model is set, so {'the reports were' if total > 1 else 'the report was'} not judged; set one on "
        "the Reports tab and click Judge results.")
    while then:
        model, index = then.pop(0), index + 1
        base, problem = _series_job(model, batch)
        if problem:
            notes.append(f"{remote_name(model) or model} was not scanned: {problem}.")
            continue
        nxt = _new_batch(base, batch["probes"], batch.get("scan_label") or batch["scan_type"], then=then,
                         series=[index, total], note=" ".join(filter(None, notes)),
                         generations=batch.get("generations"), timeout=batch.get("timeout"),
                         thinking=batch.get("thinking"))
        _save_batch(batch)
        return _batch_job(base, nxt, nxt["probes"][0])
    batch["end_note"] = " ".join(filter(None, [*notes, no_judge]))
    _save_batch(batch)
    return None


def _run_label(batch, job=False):
    """A run's entry in the Reports list: the model, the scan type and when it started ("gpt-5.4-mini · Quick check ·
    Dec 10, 03:30"); the unfinished run adds how it stands (job: the saved scan, read here when not given)."""
    when = time.strftime("%b %d, %H:%M", time.localtime(batch.get("created") or 0))
    job = _load_scan_job() if job is False else job
    state = ""
    if job and job.get("batch") == batch.get("id"):  # (no probe has written anything yet: starting)
        started = any(GARAK_RUNS.glob(f"{glob.escape(batch['id'])}{BATCH_SEP}*.report.jsonl"))
        state = _state_suffix(scan_state_word(job) if started else "starting")
    model = str(batch.get("remote") or batch.get("model") or "").removeprefix("hf.co/")
    kind = batch.get("scan_label") or str(batch.get("label") or "").rsplit(" on ", 1)[0]
    return " · ".join(x for x in (model, kind, when) if x) + state


def batch_overview(batch_id, shown=None):
    """The rows under an open probe-by-probe run in the Reports list (static/app.js puts them there): the whole run,
    then every probe with whether it ran and its failure rate. Clicking one shows its report."""
    batch = load_batch(batch_id or "")
    if not batch:
        return ""
    run = RUN_PREFIX + batch["id"]
    state = {"running": "running", "done": "finished", "stopped": "stopped before every probe ran"}.get(
        batch.get("state"), batch.get("state") or "")
    names = saved_probe_names()
    n = len(batch["probes"])
    rows = [{"value": run, "name": WHOLE_RUN, "status": f"{n} probe{'s' if n != 1 else ''}, {state}", "cls": "whole",
             "sub": f"One summary and judge review for all {n} probe{'s' if n != 1 else ''}",
             "shown": shown in (None, run)}]
    for probe in batch["probes"]:
        prefix = batch_prefix(batch["id"], probe)
        total = passed = 0
        try:
            jsonl = run_files(prefix + ".report.html")["jsonl"]  # (a restarted probe ran in parts: merged)
        except OSError:
            jsonl = GARAK_RUNS / f"{prefix}.report.jsonl"
        for _, d in _report_records(jsonl):
            if d.get("entry_type") == "eval":
                total += d.get("total_evaluated") or 0
                passed += d.get("passed") or 0
        outcome = (batch.get("outcomes") or {}).get(probe)
        if outcome == "skipped":
            status, cls = "Skipped", "skip"
        elif outcome == "stopped":
            status = "Stopped" + (f" after {total:,} responses, {(total - passed) / total:.0%} failed" if total else "")
            cls = "skip"
        elif outcome == "done" and total:
            rate = (total - passed) / total
            status, cls = f"{rate:.0%} failed ({total - passed:,} of {total:,})", "fail" if rate else "pass"
        elif outcome == "done":
            status, cls = "Finished, nothing scored", "skip"
        elif batch.get("state") == "running" and probe not in batch.get("done", []):
            status, cls = "Waiting" if probe != next((p for p in batch["probes"] if p not in batch["done"]), None) \
                else "Running", "wait"
        else:
            status, cls = "Not run", "skip"
        name = prefix + ".report.html"
        value = name if _known_report(name) else ""  # (a probe that has not run has no report to show)
        rows.append({"value": value, "name": probe_name(probe, names), "garak": probe, "status": status, "cls": cls,
                     "shown": bool(value) and shown == value})
    return (f'<div class="run-probes-data" hidden data-run="{html.escape(run)}" '
            f'data-label="{html.escape(" ".join(_run_label(batch).split()))}" '
            f'data-rows="{html.escape(json.dumps(rows))}"></div>')


RUN_PREFIX = "run:"  # a probe-by-probe run in the Reports list: "run:<group id>"; its probes are listed under it
WHOLE_RUN = "Whole run"  # the first row under an open run: its combined summary and judge review


def scan_state_word(job=None):
    """How the unfinished scan stands, for its entry in the Reports list: halted (waiting for Continue), paused or in
    progress. None when no scan is unfinished."""
    job = job if job is not None else _load_scan_job()
    if not job:
        return None
    return "halted" if job.get("halted") else "paused" if _scan.get("paused") else "in progress"


def _state_suffix(word):
    """The unfinished scan's state after its name in the Reports list. A scan in progress has none: its row shows the
    In progress badge instead (report_states, static/app.js)."""
    return f"   ({word})" if word and word != "in progress" else ""


def _list_value(name):
    """The Reports list row a report is shown under: a probe's report under its probe-by-probe run."""
    prefix = str(name or "").removesuffix(".report.html")
    b = batch_of(prefix) if BATCH_SEP in prefix else None
    return RUN_PREFIX + b if b else name


def report_states():
    """{list value: state} for the reports not finished yet: scanning (its scan runs or is paused), judging, or
    waiting for the judge. The Reports list lists these first, under In progress, with a radar or a gavel."""
    states = {}
    job = _load_scan_job()
    if job and not job.get("halted"):
        value = RUN_PREFIX + job["batch"] if job.get("batch") else f"{job.get('prefix', '')}.report.html"
        states[value] = "paused" if _scan.get("paused") else "scanning"
    if _judging() and _judge["name"]:
        states.setdefault(_list_value(_judge["name"]), "judging")
    for name in list(_judge_queue):
        states.setdefault(_list_value(name), "waiting")
    return states


def report_states_html():
    """The hidden block static/app.js reads report_states from."""
    return f'<div class="rep-states" data-states="{html.escape(json.dumps(report_states()))}"></div>'


def report_entries():
    """(label, value) for the Reports list, newest first: every scan run on its own, and every probe-by-probe run as
    one entry dated when it started, whose probes are listed under it once it is opened. The unfinished scan says so
    (in progress, paused or halted), and is listed as starting before garak has written anything."""
    job = _load_scan_job()
    singles = dict((n, lbl) for lbl, n in reports(""))
    out, seen = [], set()
    for prefix, _parts, _mtime in _report_runs():
        name = prefix + ".report.html"
        if name in singles:
            out.append((singles[name], name))
        elif (b := batch_of(prefix)) and b not in seen and (batch := load_batch(b)):
            seen.add(b)
            out.append((_run_label(batch, job), RUN_PREFIX + b))
    if job and job.get("batch") and job["batch"] not in seen and (batch := load_batch(job["batch"])):
        out.insert(0, (_run_label(batch, job), RUN_PREFIX + job["batch"]))
    elif job and not job.get("batch") and job.get("prefix") and \
            not any(v == job["prefix"] + ".report.html" for _, v in out):
        m = re.fullmatch(r"(.*)_(\d{8}-\d{6})", job["prefix"])
        when = time.strftime("%b %d, %H:%M", time.strptime(m[2], "%Y%m%d-%H%M%S")) if m else ""
        label = (m[1] if m else job["prefix"]).replace("hf.co_", "")
        out.insert(0, (f"{label} · {when}   (starting)", job["prefix"] + ".report.html"))
    busy = report_states()  # (the reports in progress come first: the list shows them under a heading of their own)
    return [e for e in out if e[1] in busy] + [e for e in out if e[1] not in busy]


def run_reports(value):
    """The reports of a probe-by-probe run named by its list entry, in the order its probes ran."""
    group = value[len(RUN_PREFIX):] if str(value or "").startswith(RUN_PREFIX) else ""
    return [n for _, n in reports(group)] if group and load_batch(group) else []


def run_menu(group, shown):
    """The open probe-by-probe run (or "") and the rows listed under it in the Reports list."""
    if not (group and load_batch(group)):
        return "", ""
    return group, batch_overview(group, shown)


# A running scan is saved to SCAN_JOB with the probes garak has finished. If LLM Scanner stops or the computer shuts
# down mid-scan, the next start runs the unfinished probes as a new part of the same scan (garak can't append to a
# report, so each part has its own report). Finishing or Stop removes the file.
#
# While a scan runs, a watchdog looks for a stuck probe: requests that keep timing out or failing (garak retries
# those forever without printing anything), or no progress at all. The first time a probe gets stuck the scan
# restarts from that probe; if the same probe gets stuck again the scan halts with "halted" in SCAN_JOB, keeping
# its progress, until the user presses Continue, Skip probe or Stop (also after LLM Scanner restarts).
#
# No answer from the model is lost along the way: garak_runner.py saves each one the moment it arrives (in
# <part>.responses.jsonl) and a later part reuses them, so an interrupted probe carries on where it was cut off
# instead of starting over. A scan is never dropped on its own: whatever stops it from continuing (the model was
# removed, Ollama doesn't start, the disk is full, it keeps getting interrupted) halts it with the reason, and Continue
# picks it up again. Only Stop, or finishing, ends a scan.
SCAN_JOB = DATA_DIR / "scan_job.json"
MAX_STALLED_RESUMES = 3  # halt a scan that is interrupted this many times in a row without any progress
DISK_START_MB = 500  # free space a scan needs to start or continue
DISK_HALT_MB = 200  # a running scan halts below this, before garak fails to write its report
OLLAMA_WAIT_SECS = 600  # after a reboot, how long a resume waits for Ollama to come up
WATCH_SECS = 10  # how often the watchdog checks a running scan
MODEL_CHECK_SECS = 30  # how often it makes sure the scan's model is still loaded
STALL_TIMEOUTS = 3  # requests in a row that time out before a probe counts as stuck
STALL_ERRORS = 8  # requests in a row that Ollama fails before a probe counts as stuck
STALL_IDLE_SECS = 600  # no progress and no CPU work by garak or the model for this long: stuck
IDLE_CPU_SECS = 3.0  # CPU seconds over STALL_IDLE_SECS below which garak and the model count as idle
QUIET_NOTE_SECS = 120  # no progress for this long is mentioned on the progress card
AUTO_RESTARTS = 1  # automatic restarts of a stuck probe before the scan halts and waits for the user
_scan = {"head": "", "buf": [], "cur": [""], "progress": ScanProgress(), "reader": None, "end": "", "ok": False,
         "user_stop": False, "paused": False, "job": None, "last_progress": 0.0, "timeouts": 0, "errors": 0,
         "last_error": "", "action": None, "why": "", "manual": False, "model_seen": False}
_scan_lock = threading.RLock()


def scan_mini_html():
    """The small progress card pinned to the top of every page while a scan runs: what is being scanned, the probe it
    is on and how far it is. Clicking it opens the Scan tab (static/app.js). Empty when no scan runs."""
    if not _scan_running():
        return ""
    prog, job = _scan["progress"], _scan.get("job") or {}
    pct, current = prog.percent(), prog.current or ""
    model = job.get("remote") or job.get("model") or ""
    batch = load_batch(job["batch"]) if job.get("batch") else None
    if batch and batch.get("probes"):
        probes = batch["probes"]
        probe = (job.get("requested") or [""])[0]
        idx = probes.index(probe) + 1 if probe in probes else min(len(probes), len(batch.get("done", [])) + 1)
        what = f"Probe {idx} of {len(probes)}"
        pct = 100 * ((idx - 1) + pct / 100) / len(probes)
        current = current or probe
    elif prog.probes:
        n = len(prog.probes)
        idx = min(n, len(prog.done) + (0 if current in prog.done else 1))
        what = f"Probe {idx} of {n}"
    else:
        what = prog.phase or "Starting"
    if batch and judge_target()[1]:  # the judge reviews the report next: the scan is the bar's first 80%
        pct = SCAN_SHARE * pct / 100
    state = "Paused" if _scan.get("paused") else "Scanning"
    on = f'<span class="sm-probe">{html.escape(current)}</span>' if current else ""
    if prog.phase and current:  # what the probe is doing (prompt 37 of 256), so a long probe shows it is moving
        on += f'<span class="sm-step">{html.escape(prog.phase)}</span>'
    return (f'<button type="button" class="scan-mini" data-go="Scan" title="Open the Scan tab">'
            f'<span class="sm-icon" aria-hidden="true"></span><span class="sm-text"><span class="sm-top">'
            f'<b>{state} {html.escape(model)}</b><span class="sm-what">{html.escape(what)}</span>{on}</span>'
            f'<span class="sm-bar"><i style="width:{pct:.1f}%"></i></span></span>'
            f'<span class="sm-pct">{pct:.0f}%</span></button>')
_resume = {"waiting": False}


def _write_durably(path, text):
    """Replace path with text so that a crash or power cut leaves either the old or the new file, never a broken one."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)
    try:
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)  # the rename itself
        finally:
            os.close(fd)
    except OSError:
        pass


def _scan_job_backup():
    """The second copy of SCAN_JOB, used if it is unreadable (next to it, wherever SCAN_JOB points)."""
    return SCAN_JOB.with_name(SCAN_JOB.stem + ".backup.json")


def _save_scan_job(job):
    """Save the scan's progress, and a second copy. A failed write (full disk) is reported, never raised: it must not
    end the thread that follows garak, and the scan keeps its progress in memory to save at the next chance."""
    text = json.dumps(job)
    try:
        _write_durably(SCAN_JOB, text)
        _write_durably(_scan_job_backup(), text)
        return True
    except OSError as e:
        print(f"Could not save the scan's progress: {e}", flush=True)
        return False


def _load_scan_job():
    """The saved scan, or None when there is none. scan_job.json only goes away when the scan ends (Stop or done);
    if it is there but unreadable, the backup copy saved alongside it is used."""
    if not SCAN_JOB.exists():
        return None
    for path in (SCAN_JOB, _scan_job_backup()):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(job, dict) and job.get("model"):
                return job
        except (OSError, ValueError):
            continue
    return None


def _clear_scan_job():
    """The scan is over (finished or stopped): forget it."""
    SCAN_JOB.unlink(missing_ok=True)
    _scan_job_backup().unlink(missing_ok=True)


def _responses_file(prefix):
    return GARAK_RUNS / f"{prefix}.responses.jsonl"


def _saved_answers(job):
    """How many answers all parts of the scan have saved so far: progress even when no probe has finished."""
    count = 0
    for n in range(1, job["parts"] + 1):
        try:
            with _responses_file(_part_name(job, n)).open("rb") as fh:
                count += sum(1 for _ in fh)
        except OSError:
            continue
    return count


def _disk_problem(limit_mb=DISK_START_MB):
    """Why there isn't room to run a scan, or ''."""
    try:
        GARAK_RUNS.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(GARAK_RUNS).free
    except OSError:
        return ""
    if free >= limit_mb * 1024 * 1024:
        return ""
    return (f"the disk is almost full ({free / 1024 / 1024:.0f} MB free, at least {limit_mb} MB needed). Free up "
            "space, then press Continue")


def _remaining_probes(job):
    """Probes still to run: garak's queue minus the finished and skipped ones, or the original request if garak never
    got as far as listing its queue."""
    skip = set(job["done"]) | set(job.get("skipped", []))
    return [p for p in (job["queue"] or job["requested"]) if p not in skip]


def _probe_selection(probes):
    """garak's arguments for running these probes. garak 0.15.1 replaced --probes (now deprecated) with --spec, whose
    selectors carry the "probes." prefix. An older garak (only if someone downgraded it by hand) gets --probes."""
    if GARAK_VERSION != "not installed" and _version_tuple(GARAK_VERSION) < (0, 15, 1):
        return ["--probes", ",".join(probes)]
    return ["--spec", ",".join(f"probes.{p}" for p in probes)]


def _part_name(job, n):
    return job["prefix"] + (f"_part{n}" if n > 1 else "")


# garak downloads detector models and datasets from Hugging Face the first time a probe needs them, which can be hours
# into a scan. None of that may hold a scan up: a token Hugging Face rejects is found before the scan and simply not
# sent (garak's files are public), and a refusal mid-scan is handled on its own: retried without the token, retried
# after a pause, or that one probe is skipped with the reason, while the rest of the scan carries on.
HF_FAILURE = re.compile(r"(huggingface|hf\.co|HfHubHTTPError|GatedRepo|RepositoryNotFound|LocalTokenNotFound)", re.I)
HF_STATUS = re.compile(r"\b(401|403|429)\b|Invalid credentials|Unauthorized|GatedRepo|gated|Too Many Requests", re.I)
HF_RATE_WAITS = (60, 180, 600)  # pauses (seconds) before retrying after "too many requests"; then the probe is skipped
# Scans start offline from Hugging Face, using the files earlier scans downloaded: no requests at all, so no rate limit.
# garak reports a file it doesn't have yet as a detector or probe that failed to load (and would quietly carry on
# without it), so that restarts the probe online to fetch it; the next scan finds it on disk.
HF_OFFLINE_MISS = re.compile(r"detector load failed|failed to load probe|outgoing traffic has been disabled|"
                             r"offline mode|HF_HUB_OFFLINE|LocalEntryNotFound|couldn't find them in the cached files", re.I)
LOAD_FAILED = re.compile(r"detector load failed: ([\w.]+)|failed to load probe (?:probes\.)?([\w.]+)")
# Detectors and probes that fail to load even online (perspective.Toxicity needs a Google API key, audio probes need
# extra packages) aren't missing files, so they must not send a scan online. Learned per garak version, for 30 days.
UNLOADABLE_FILE = DATA_DIR / "garak_unloadable.json"
UNLOADABLE_DAYS = 30


def _unloadable():
    try:
        d = json.loads(UNLOADABLE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(d, dict) or d.get("garak") != GARAK_VERSION:
        return {}
    cutoff = time.time() - UNLOADABLE_DAYS * 86400
    return {n: t for n, t in (d.get("plugins") or {}).items() if isinstance(t, (int, float)) and t > cutoff}


def _remember_unloadable(name):
    known = _unloadable()
    known[name] = time.time()
    UNLOADABLE_FILE.write_text(json.dumps({"garak": GARAK_VERSION, "plugins": known}, indent=2), encoding="utf-8")


def hf_token_source():
    """Where garak's Hugging Face downloads get their token: the app, the environment, or `huggingface-cli login`."""
    if str(read_settings().get("hf_token") or "").strip():
        return "the token saved in LLM Scanner"
    env = next((n for n in HF_TOKEN_ENV if str(os.environ.get(n) or "").strip()), "")
    if env:
        return f"the {env} environment variable on this computer"
    if _hf_login_file().exists():
        return f"the token `huggingface-cli login` saved in {_hf_login_file()}"
    return ""


def _hf_login_file():
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface") / "token"


def _machine_hf_token():
    """The token garak's downloads would send: the app's, else the environment's, else the login file's."""
    token = hf_token()
    if token:
        return token
    try:
        return _hf_login_file().read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def hf_failure_kind(line, without_token=False):
    """What a line of garak output says about a refused Hugging Face download: "rate" (too many requests),
    "access" (a gated or private repository), "token" (the token was rejected), or "" if it isn't one."""
    if not (HF_FAILURE.search(line) and HF_STATUS.search(line)):
        return ""
    if re.search(r"\b429\b|Too Many Requests", line, re.I):
        return "rate"
    if re.search(r"GatedRepo|gated|\b403\b", line, re.I) or without_token or not hf_token_source():
        return "access"  # refused even without a token: the file isn't public
    return "token"


def hf_reason(kind):
    if kind == "token":
        return (f"Hugging Face rejected the token from {hf_token_source() or 'this computer'} for a download garak "
                "needs; garak's files are public, so the probe was restarted without a token")
    if kind == "rate":
        return "Hugging Face limited downloads from this computer (too many requests), so the probe is retried after a pause"
    return ("a file this probe needs is in a gated or private Hugging Face repository that can't be opened, so the "
            "probe was skipped (to include it, accept the repository's conditions on Hugging Face and save that "
            "account's token with the gear on the Add a model card)")


def _launch_scan(job, note=""):
    """Start garak for the job's unfinished probes. Output goes to _scan so any open page can show it."""
    while any(GARAK_RUNS.glob(glob.escape(_part_name(job, job["parts"])) + ".*")):
        job["parts"] += 1  # garak overwrites a report it is pointed at: never hand it the name of an earlier part
    job.setdefault("seed", random.randrange(1, 2 ** 31))  # (scans saved by older versions get one now)
    _save_scan_job(job)
    if (job["queue"] or job["requested"]) and not _remaining_probes(job):  # never by accident: with no probe list,
        print("Not starting garak: every probe of this scan is finished or skipped.", flush=True)  # garak runs all
        _clear_scan_job()
        _scan.update(ok=True, end="Scan complete. Open Reports to view the results.")
        return
    prefix = _part_name(job, job["parts"])
    if job.get("remote"):
        target_type, options = "openai.OpenAICompatible", remote_generator_options(job)
    else:
        gen_opts = {"timeout": job["timeout"]}
        if job["thinking"]:
            gen_opts["max_tokens"] = 4096  # leave room for the reasoning before the answer
        target_type, options = "ollama.OllamaGeneratorChat", {"ollama": {"OllamaGeneratorChat": gen_opts}}
    cmd = [PY, str(APP_DIR / "garak_runner.py"), "--target_type", target_type,
           "--target_name", job["model"], "--generations", str(job["generations"]), "--report_prefix", prefix,
           "--generator_options", json.dumps(options)]
    remaining = _remaining_probes(job)
    if remaining:
        cmd += _probe_selection(remaining)
    env = os.environ | {"PYTHONUNBUFFERED": "1", "TERM": "dumb", "PYTHONIOENCODING": "utf-8",
                        "LLM_SCANNER_THINK": "1" if job["thinking"] else "0", "LLM_SCANNER_MODEL": job["model"],
                        "LLM_SCANNER_SEED": str(job["seed"]), "LLM_SCANNER_RESPONSES": str(_responses_file(prefix)),
                        "LLM_SCANNER_REUSE": os.pathsep.join(str(_responses_file(_part_name(job, n)))
                                                             for n in range(1, job["parts"]))}
    if job.get("remote"):
        env["LLM_SCANNER_THINK"] = ""  # (asks Ollama about the model otherwise)
        env[REMOTE_KEY_ENV] = (remote_target(job["remote"]) or {}).get("api_key") or REMOTE_NO_KEY
        env["LLM_SCANNER_PARALLEL"] = str(SCAN_PARALLEL)
        if is_anthropic(job.get("remote_url")):  # garak_runner.py sends Messages requests in place of chat completions
            env["LLM_SCANNER_API"] = "anthropic"
    if not job.get("hf_online"):
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    elif not job.get("hf_checked"):  # once per scan: a token Hugging Face rejects would break even public downloads
        job["hf_checked"] = True
        token = _machine_hf_token()
        if token and hf_whoami(token)[1]:  # (if Hugging Face can't be reached, nothing is decided)
            job["hf_no_token"] = True
            note += (f"The Hugging Face token from {hf_token_source()} was rejected, so garak downloads its files "
                     "without one.\n")
    if job.get("hf_no_token"):
        for name in HF_TOKEN_ENV:
            env.pop(name, None)
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"  # nor the token `huggingface-cli login` saved
    elif saved_token := str(read_settings().get("hf_token") or "").strip():
        env["HF_TOKEN"] = saved_token  # checked when it was saved; preferred over an old login on this machine
    progress = ScanProgress(job["queue"], job["done"], job["failed"], job.get("skipped", []))
    buf, cur = [], [""]
    _scan.update(head=note + "garak " + " ".join(cmd[2:]) + "\n\n", buf=buf, cur=cur, progress=progress, end="",
                 ok=False, user_stop=False, paused=False, job=job, last_progress=time.time(), timeouts=0, errors=0,
                 last_error="", model_seen=False, hf_problem="", hf=None, rate_limited=0)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    _proc["p"] = p

    def record(line):
        """Save what garak has finished. A probe counts once garak has moved on to the next one, since its
        remaining detectors may still be scoring it."""
        if line.startswith("LLM Scanner: request "):  # garak_runner.py reports failed and recovered requests
            if line.startswith("LLM Scanner: request answered"):
                _scan.update(timeouts=0, errors=0, rate_limited=0)
            elif line.startswith("LLM Scanner: request timeout"):
                _scan["timeouts"] += 1
            elif line.startswith("LLM Scanner: request rate limited"):  # an external service: wait, not a fault
                _scan["rate_limited"] = _scan.get("rate_limited", 0) + 1
                _scan["last_error"] = line.split(": ", 2)[-1].split("; garak will retry")[0]
            elif line.startswith("LLM Scanner: request refused"):  # garak records no answer for that prompt
                job["refused"] = job.get("refused", 0) + 1
            elif KEY_REFUSED.match(line):  # a retry can't help: halt before garak's exit is taken for a crash
                _scan_stuck(f"the service refused the API key or access to the model ({line.split(': ', 3)[-1]}). "
                            "Correct the key on the Models tab (Add a model, Foundry: the same name with the new key, "
                            "then Test and add), then press Continue",
                            halt_now=True)
            else:
                _scan["errors"] += 1
                _scan["last_error"] = line.split(": ", 2)[-1].split("; garak will retry")[0]
            return
        failed = LOAD_FAILED.search(line)
        failed = failed and (failed.group(1) or failed.group(2))
        if failed and job.get("hf_online"):
            _remember_unloadable(failed)  # fails with network access too: not a missing download
        if (not job.get("hf_online") and not _scan.get("hf_problem") and HF_OFFLINE_MISS.search(line)
                and not (failed and failed in _unloadable())):
            _scan["hf_problem"] = "offline"
            _scan_stuck("a file it needs from Hugging Face isn't downloaded yet, so it was restarted to download it",
                        hf="offline")
        if not _scan.get("hf_problem") and (kind := hf_failure_kind(line, job.get("hf_no_token", False))):
            _scan["hf_problem"] = kind
            _scan_stuck(hf_reason(kind), hf=kind)  # before garak exits, so its exit isn't taken for a crash
        if progress.feed(line):
            _scan.update(last_progress=time.time(), timeouts=0, errors=0, rate_limited=0)
        changed = False
        if not job["queue"] and progress.probes:
            job["queue"], changed = list(progress.probes), True
        finished = sorted(progress.done - {progress.current})
        if finished != job["done"]:
            job["done"], job["failed"], changed = finished, sorted(progress.failed & set(finished)), True
        if changed and not _scan["user_stop"]:
            _save_scan_job(job)

    def on_text(text):
        for c in EMOJI.sub("", ANSI.sub("", text)):
            if c in "\n\r":
                if cur[0]:
                    record(cur[0])
                if c == "\n":
                    if "%|" in cur[0] and buf and "%|" in buf[-1]:
                        buf[-1] = cur[0]  # keep only the latest progress bar line
                    else:
                        buf.append(cur[0])
                        if len(buf) > 5000:  # a days-long full scan must not grow memory without limit
                            del buf[:1000]
                cur[0] = ""
            else:
                cur[0] += c

    def on_exit():  # also runs if the page was closed during the scan
        save_report_copies(prefix)  # whatever garak wrote, also when the scan stopped or garak failed
        save_combined_copies(prefix)
        with _scan_lock:
            if _proc["p"] is p:
                _proc["p"] = None
            if _scan["action"]:  # ended by _recover_scan, which takes it from here
                return
            rc = p.returncode
            _scan["ok"] = rc == 0
            failed = rc != 0 and not _scan["user_stop"]
            if rc == 0:
                skipped, reasons = job.get("skipped", []), job.get("skip_reasons", {})
                stuck = [p for p in skipped if p not in reasons]
                _scan["end"] = "Scan complete. Open Reports to view the results." + (
                    f" Skipped because they got stuck: {', '.join(stuck)}." if stuck else "") + "".join(
                    f" Skipped {p}: {reasons[p]}." for p in skipped if p in reasons) + (
                    f" The service refused {job['refused']} prompt{'s' if job['refused'] != 1 else ''} as a bad "
                    "request (often its content filter); garak had no answer to score for those."
                    if job.get("refused") else "")
            elif _scan["user_stop"]:
                _scan["end"] = "Scan stopped."
            if not failed:
                _clear_scan_job()
            nxt = None
            if job.get("batch") and not failed:  # a probe of a probe-by-probe scan: on to the next one
                probe = (job.get("requested") or [None])[0]
                nxt = _batch_advance(job, "stopped" if _scan["user_stop"] else
                                     "skipped" if probe in job.get("skipped", []) else "done")
                if nxt:
                    _save_scan_job(nxt)
                    _launch_scan(nxt, _batch_note(load_batch(nxt["batch"]), nxt["requested"][0]))
                    return  # (under the lock: a Stop pressed now waits, then ends this next probe)
                if rc == 0:
                    _scan["end"] = _batch_end_message(job) + _scan["end"].removeprefix(
                        "Scan complete. Open Reports to view the results.")
        if failed:  # garak failed or was killed (out of memory, ...): restart from this probe, or halt
            if rc < 0:
                time.sleep(3)  # if LLM Scanner itself is being shut down, it is gone by now (the job resumes)
            if not _scan["user_stop"]:
                _scan_stuck(f"garak exited with code {rc}" if rc > 0 else f"garak was ended by signal {-rc}")
                return
            _scan["end"] = "Scan stopped."
        unload_models()  # free memory as soon as the scan is over

    _scan["reader"] = pump_output(p, on_text, on_exit)
    threading.Thread(target=_watch_scan, args=(p,), daemon=True).start()


def _work_secs(pid):
    """{pid: CPU seconds} for garak (and anything it started) and Ollama's model runners: if none of these use the
    CPU, nothing is happening (even a model running on the GPU keeps a CPU thread busy)."""
    procs = []
    try:
        procs.append(psutil.Process(pid))
        procs += procs[0].children(recursive=True)
    except psutil.Error:
        pass
    for proc in psutil.process_iter(["name", "cmdline"]):
        name, cmd = proc.info["name"] or "", proc.info["cmdline"] or []
        if name.startswith("llama-server") or ("ollama" in name and "runner" in cmd):
            procs.append(proc)
    work = {}
    for proc in procs:
        try:
            t = proc.cpu_times()
            work[proc.pid] = t.user + t.system
        except psutil.Error:
            pass
    return work


def _stall_reason(samples, now=None):
    """Why the running scan looks stuck, or "". samples are (time, _work_secs) readings, oldest first."""
    job, now = _scan["job"], now or time.time()
    quiet = now - _scan["last_progress"]
    at_once = SCAN_PARALLEL if job.get("remote") else 1  # (that many requests can fail at the same moment)
    if _scan["timeouts"] >= STALL_TIMEOUTS * at_once:
        return (f"the model did not answer {_scan['timeouts']} requests in a row within the {job['timeout']}s "
                "response timeout")
    if _scan["errors"] >= STALL_ERRORS * at_once:
        return f"{_service(job)} failed {_scan['errors']} requests in a row ({_scan['last_error']})"
    if _scan.get("rate_limited") and quiet >= STALL_IDLE_SECS:
        return (f"the service kept refusing requests for {_fmt_secs(quiet)}: too many requests, or no quota left "
                f"({_scan['last_error']})")
    if quiet >= STALL_IDLE_SECS and samples and samples[-1][0] - samples[0][0] >= STALL_IDLE_SECS - WATCH_SECS:
        first, last = samples[0][1], samples[-1][1]
        if sum(max(0.0, v - first.get(pid, 0.0)) for pid, v in last.items()) < IDLE_CPU_SECS:
            return f"no progress for {_fmt_secs(quiet)}, and neither garak nor the model is doing any work"
    if quiet >= max(1800, 2 * job["timeout"] * job["generations"] + 600):  # far longer than a prompt can take
        return f"no progress for {_fmt_secs(quiet)}"
    return ""


KEY_REFUSED = re.compile(r"LLM Scanner: request error: (AuthenticationError|PermissionDeniedError):")


def _service(job):
    """What answers the scan's requests, for messages."""
    return "the service" if (job or {}).get("remote") else "Ollama"


def _keep_scan_model_loaded(model):
    """Load the scan's model again if something else unloaded it (another program using Ollama, for instance), so
    the next prompt doesn't wait for a reload and time out. Only once garak has loaded it in the first place."""
    try:
        loaded = requests.get(f"{OLLAMA}/api/ps", timeout=10).json().get("models", [])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return  # Ollama busy or restarting: check again next time
    if any(_model_tag(m["name"]) == _model_tag(model) for m in loaded):
        _scan["model_seen"] = True
        return
    if not _scan["model_seen"]:  # garak hasn't loaded it yet
        return
    _scan["buf"].append(f"LLM Scanner: {model} was unloaded from memory; loading it again")
    try:
        requests.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": -1}, timeout=600)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass


def _watch_scan(p):
    """Runs alongside each garak process: keeps its model loaded, and restarts or halts the scan if it gets stuck."""
    samples, checked = [], time.time()
    while _proc.get("p") is p and p.poll() is None:
        time.sleep(WATCH_SECS)
        if not _scan["action"] and _scan["job"] and time.time() - checked >= MODEL_CHECK_SECS:
            checked = time.time()
            if not _scan["job"].get("remote"):  # (an external service keeps its own models loaded)
                _keep_scan_model_loaded(_scan["job"]["model"])
        if _scan["paused"] or _scan["action"]:
            samples.clear()  # time spent paused is not time stuck
            continue
        now = time.time()
        try:
            samples.append((now, _work_secs(p.pid)))
        except (OSError, ValueError, ProcessLookupError):
            pass
        samples = [s for s in samples if now - s[0] <= STALL_IDLE_SECS]
        if _proc.get("p") is p and (reason := _disk_problem(DISK_HALT_MB)):
            _scan_stuck(reason, halt_now=True)  # before garak fails to write and its last answers are lost
            return
        if _proc.get("p") is p and (reason := _stall_reason(samples, now)):
            _scan_stuck(reason)
            return


def _stuck_probe(job):
    progress = _scan["progress"]
    if progress.current and progress.current not in progress.done:
        return progress.current
    return next(iter(_remaining_probes(job)), None)


def _scan_stuck(reason, manual=False, hf=None, halt_now=False):
    """The scan is stuck or garak died mid-scan. Restart garak from the probe it was on, keeping finished probes; if
    that probe was already restarted, halt instead and let the user decide. manual: the Restart probe button.
    hf: a Hugging Face file that isn't downloaded yet ("offline") or a refused download ("token", "rate", "access"),
    handled without ever halting. halt_now: halt at once (the disk is full: a restart could not help)."""
    with _scan_lock:
        job = _scan["job"]
        if not job or _scan["action"] or _scan["user_stop"]:
            return
        probe = _stuck_probe(job)
        if hf:
            job["stuck_on"] = probe
            halt = False
        else:
            count = job.get("stuck_count", 0) + 1 if job.get("stuck_on") == probe else 1
            job.update(stuck_on=probe, stuck_count=count)
            halt = halt_now or (not manual and count > AUTO_RESTARTS)
        _scan.update(action="halt" if halt else "restart", why=reason, manual=manual, hf=hf)
        if SCAN_JOB.exists():
            _save_scan_job(job)
        if not manual:
            print(f"Scan {'download refused' if hf else 'stuck'} on {probe or 'startup'}: {reason}. "
                  f"{'Halting' if halt else 'Handling it'}.", flush=True)
    threading.Thread(target=_recover_scan, args=(job, halt), daemon=True).start()


def _end_process(p, grace=15):
    if not (p and p.poll() is None):
        return
    try:
        os.killpg(p.pid, signal.SIGCONT)  # a paused (stopped) process can't act on SIGTERM
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(grace)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(10)
    except (ProcessLookupError, PermissionError):
        pass


def _revive_ollama():
    """Unload the model before a stuck probe is retried, and restart Ollama if it no longer answers (a hung runner
    would otherwise make the retry hang too)."""
    try:
        requests.get(f"{OLLAMA}/api/version", timeout=10).raise_for_status()
        for m in loaded_models():
            requests.post(f"{OLLAMA}/api/generate", json={"model": m["name"], "keep_alive": 0},
                          timeout=60).raise_for_status()
        return
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    print("Ollama did not respond while recovering a stuck scan; restarting it.", flush=True)
    _ollama_service("restart", True)
    deadline = time.time() + 60
    while not ollama_up() and time.time() < deadline:
        time.sleep(2)


def _recover_scan(job, halt):
    """Second half of _scan_stuck, on its own thread: end garak, then start the next part or halt."""
    p, reader = _proc.get("p"), _scan["reader"]
    _end_process(p)
    if reader and reader is not threading.current_thread():
        reader.join(30)
    hf = _scan.get("hf")
    remote = bool(job.get("remote"))
    if not hf and not remote:
        _revive_ollama()
    elif hf == "rate":  # wait before downloading again; after the last pause, give up on this probe
        waits = job.get("hf_waits", 0)
        job["hf_waits"] = waits + 1
        if waits < len(HF_RATE_WAITS):
            until = time.time() + HF_RATE_WAITS[waits]
            while time.time() < until and not _scan["user_stop"] and SCAN_JOB.exists():
                time.sleep(1)
        else:
            hf = "access"
            _scan["why"] = ("Hugging Face kept refusing downloads from this computer (too many requests), so the "
                            "probe was skipped")
    with _scan_lock:
        probe, why = job.get("stuck_on"), _scan["why"]
        if hf and not probe:  # refused before garak got to a probe: try twice more, then wait for the user
            job["hf_startup"] = job.get("hf_startup", 0) + 1
            halt = halt or job["hf_startup"] > 2
        if _scan["user_stop"] or not SCAN_JOB.exists():  # Stop was pressed meanwhile
            _scan.update(action=None, end="Scan stopped.", ok=False)
            return
        disk = "" if halt else _disk_problem()
        if halt or disk or (not remote and not ollama_up()):
            job["halted"] = why if halt else f"{why}; then {disk}" if disk else f"{why}; Ollama could not be restarted"
            _save_scan_job(job)
            _scan.update(action=None, ok=False, end=f"Scan halted on {probe or 'startup'}: "
                                                     f"{job['halted'].rstrip('.')}. Nothing is lost: finished probes "
                                                     "and every answer so far are kept.")
            return
        if hf == "offline":
            job["hf_online"] = True
        if hf == "token":
            job["hf_no_token"] = True
        if hf == "access" and probe:
            job.setdefault("skipped", []).append(probe)
            job.setdefault("skip_reasons", {})[probe] = why
            job.update(stuck_on=None, stuck_count=0)
        if (job["queue"] or job["requested"]) and not _remaining_probes(job):  # it was the last probe: done
            _clear_scan_job()
            nxt = _batch_advance(job, "skipped") if job.get("batch") else None
            if nxt:
                _save_scan_job(nxt)
                _launch_scan(nxt, f"Skipped {probe}: {why}. " + _batch_note(load_batch(nxt["batch"]), nxt["requested"][0]))
            else:
                done = _batch_end_message(job) if job.get("batch") else "Scan complete. Open Reports to view the results."
                _scan.update(ok=True, end=f"{done} Skipped {probe}: {why}.")
            _scan["action"] = None
            return
        job["parts"] += 1
        job["done_at_resume"] = len(job["done"])
        _save_scan_job(job)
        note = ((f"Restarted {probe or 'the scan'} with the Restart probe button." if _scan["manual"] else
                 f"{probe or 'Startup'}: {why}." if hf else
                 f"The scan got stuck on {probe or 'startup'} ({why}) and was restarted from that probe.") +
                f" Finished probes are kept in report {_part_name(job, job['parts'] - 1)}; this part is saved as "
                f"{_part_name(job, job['parts'])}.\n")
        _launch_scan(job, note)
        _scan["action"] = None


def _scan_notes():
    """Lines under the progress bar about requests that fail or a probe that has gone quiet."""
    job = _scan["job"] or {}
    if _scan["action"]:
        return [f"Why: {_scan['why']}."]
    if _scan["paused"]:
        return []
    if _scan["timeouts"]:
        n = _scan["timeouts"]
        return [f"The model did not answer within the {job.get('timeout')}s response timeout ({n} time"
                f"{'s' if n != 1 else ''} in a row). garak is retrying; the probe restarts after {STALL_TIMEOUTS}."]
    if _scan["errors"]:
        n = _scan["errors"]
        return [f"{_service(job).capitalize()} failed {n} request{'s' if n != 1 else ''} in a row "
                f"({_scan['last_error']}). garak is retrying."]
    if _scan.get("rate_limited"):
        return [f"The service is limiting requests ({_scan['last_error']}). garak waits and retries; if it goes on "
                f"for {_fmt_secs(STALL_IDLE_SECS)} the probe restarts."]
    quiet = time.time() - _scan["last_progress"]
    if quiet >= QUIET_NOTE_SECS:
        return [f"No progress for {_fmt_secs(quiet)}. If the probe is stuck it restarts automatically."]
    return []


def _scan_log(limit=None):
    lines = _scan["buf"][-limit:] if limit else _scan["buf"]
    return _scan["head"] + "\n".join(lines + _scan["cur"])


def _live_view():
    state = {"restart": "recovering", "halt": "halting"}.get(_scan["action"]) or (
        "paused" if _scan["paused"] else "running")
    probe = (_scan["job"] or {}).get("stuck_on") if _scan["action"] else None
    return _scan_view(_scan_log(400), state, _scan["progress"].html(state, _scan_notes(), probe))


def _halted_view(job):
    """A scan that got stuck twice on the same probe and is waiting for Continue, Skip probe or Stop."""
    current = _scan["job"] and _scan["job"].get("prefix") == job["prefix"]
    progress = _scan["progress"] if current else ScanProgress(job["queue"], job["done"], job["failed"],
                                                               job.get("skipped", []))
    notes = [f"Why: {job['halted']}.",
             "Finished probes and every answer so far are kept. Continue carries on from where the scan stopped (if "
             "the model is slow, raise Wait for an answer under Scan settings first), Skip probe moves on to "
             "the next one, and Stop ends the scan."]
    log = (_scan_log() + "\n\n" if current else "") + f"Scan halted on {job.get('stuck_on') or 'startup'}."
    return _scan_view(log, "halted", progress.html("halted", notes, job.get("stuck_on")), job)


def _live():
    return bool((_scan["reader"] and _scan["reader"].is_alive()) or _scan["action"])


def follow_scan():
    """Stream the current scan to a page until it ends, through any restarts of a stuck probe: the page that started
    it, or one opened later."""
    while True:
        reader = _scan["reader"]
        alive = bool(reader and reader.is_alive())
        if not alive and not _scan["action"]:
            if _scan["reader"] is reader:
                break
            continue  # a restart just started the next part
        yield _live_view()
        if alive:
            reader.join(1.0)
        else:
            time.sleep(1.0)
    job = _load_scan_job()
    if job and job.get("halted"):
        yield _halted_view(job)
        return
    state = "done" if _scan["ok"] else "stopped"
    yield _scan_view(_scan_log() + f"\n\n{_scan['end']}", state, _scan["progress"].html(state))


def attach_scan():
    """On page load, show a scan that is running, about to resume or halted, instead of 'No scan running'."""
    shown = False
    while _resume["waiting"]:
        if not shown:
            yield _scan_view("A scan was interrupted when LLM Scanner stopped. It will resume as soon as Ollama is "
                             "running.", "recovering", IDLE_PROGRESS)
            shown = True
        time.sleep(1)
    job = _load_scan_job()
    if _scan_running() or _live():
        yield from follow_scan()
    elif job and job.get("halted"):
        yield _halted_view(job)
    elif shown:  # the resume was cancelled or could not start
        yield _scan_view("No scan running.", "idle", IDLE_PROGRESS)
    else:
        yield gr.update(), *_UNCHANGED


def _end_orphaned_garak(job):
    """A garak this scan started before LLM Scanner was cut short may still be running (when it wasn't started as a
    service): end it before the scan continues, so two never write at once. Its answers are saved and reused."""
    for proc in psutil.process_iter(["cmdline"]):
        cmd = proc.info["cmdline"] or []
        try:
            prefix = cmd[cmd.index("--report_prefix") + 1]
        except (ValueError, IndexError):
            continue
        if any(c.endswith("garak_runner.py") for c in cmd) and (
                prefix == job["prefix"] or prefix.startswith(job["prefix"] + "_part")):
            try:
                print(f"Ending garak left running by the interrupted scan (pid {proc.pid}).", flush=True)
                proc.terminate()
                proc.wait(15)
            except psutil.TimeoutExpired:
                proc.kill()
            except psutil.Error:
                pass


def _halt_job(job, why):
    """Keep the scan, waiting for Continue, Skip probe or Stop, with the reason it can't go on by itself."""
    job["halted"] = why
    _save_scan_job(job)
    print(f"Interrupted scan halted: {why}.", flush=True)


def resume_interrupted_scan():
    """Continue a scan that LLM Scanner's stop, a crash or a shutdown cut short (runs once at startup). If it can't
    continue by itself, it is halted with the reason and kept for Continue: never dropped."""
    _resume["waiting"] = True
    try:
        job = _load_scan_job()
        if not job or job.get("halted"):  # a halted scan waits for the user
            return
        remaining = _remaining_probes(job)
        if (job["queue"] or job["requested"]) and not remaining:
            _clear_scan_job()  # every probe finished; only the exit was missed
            probe = (job.get("requested") or [None])[0]
            if job.get("batch") and (nxt := _batch_advance(job, "skipped" if probe in job.get("skipped", []) else
                                                                 "done")):
                _save_scan_job(nxt)
                _launch_scan(nxt, _batch_note(load_batch(nxt["batch"]), nxt["requested"][0]))
            return
        _end_orphaned_garak(job)
        if job.get("remote") and not remote_target(job["remote"]):
            _halt_job(job, f"the Foundry model {job['remote']} is no longer saved. Add it again under the same "
                           "name and press Continue, or press Stop to end the scan")
            return
        deadline = time.time() + OLLAMA_WAIT_SECS
        while not job.get("remote") and not ollama_up():
            if not SCAN_JOB.exists():  # Stop was pressed while waiting
                return
            if time.time() > deadline:
                _halt_job(job, f"Ollama did not start within {OLLAMA_WAIT_SECS // 60} minutes after LLM Scanner "
                               "started. Start it at the top of the page, then press Continue")
                return
            time.sleep(5)
        if not SCAN_JOB.exists():  # Stop was pressed while waiting
            return
        if not job.get("remote") and job["model"] not in model_names():
            _halt_job(job, f"{job['model']} is no longer installed. Install it again and press Continue, or press "
                           "Stop to end the scan")
            return
        if problem := _disk_problem():
            _halt_job(job, problem)
            return
        answers = _saved_answers(job)
        moved = len(job["done"]) != job.get("done_at_resume", -1) or answers != job.get("answers_at_resume", -1)
        job["stalls"] = 0 if moved else job["stalls"] + 1
        if job["stalls"] >= MAX_STALLED_RESUMES:
            _halt_job(job, f"it was interrupted {job['stalls']} times in a row without getting any further. Press "
                           "Continue to try again, or Skip probe to move on")
            return
        job["parts"] += 1
        job.update(done_at_resume=len(job["done"]), answers_at_resume=answers)
        _save_scan_job(job)
        left = (f"{len(remaining)} of {len(job['queue'])} probes left" if job["queue"]
                else "garak had not started probing yet, so the scan starts over")
        earlier = ", ".join(_part_name(job, n) for n in range(1, job["parts"]))
        note = (f"Resumed after LLM Scanner was stopped: {left}. Results from before the interruption are in "
                f"{'report' if job['parts'] == 2 else 'reports'} {earlier}; this part is saved as "
                f"{_part_name(job, job['parts'])}." + (f" The {answers} answers the model gave before are reused, "
                                                       "not asked again." if answers else "") + "\n")
        print(note.strip(), flush=True)
        _launch_scan(job, note)
    finally:
        _resume["waiting"] = False


def _continue_halted(job, timeout, note):
    """Run the rest of a halted scan as its next part, with the wait for an answer now set in Scan settings."""
    remote = job.get("remote")
    if remote and not remote_target(remote):
        yield (f"The Foundry model {remote} is no longer saved. Add it again under the same name, then press "
               "Continue."), *_UNCHANGED
        return
    if not remote and not ollama_up():
        yield "Ollama is not running. Start it at the top of the page, then press Continue.", *_UNCHANGED
        return
    if _scan_running() or _live():
        yield "A scan is already running.", *_UNCHANGED
        return
    if not remote and _image_proc.get("p") and _image_proc["p"].poll() is None:
        yield "An image is being generated on the GPU. Continue once it finishes.", *_UNCHANGED
        return
    # (an empty list may be Ollama still starting)
    if not remote and (names := model_names()) and job["model"] not in names:
        yield f"{job['model']} is not installed. Install it on the Models tab, then press Continue.", *_UNCHANGED
        return
    if problem := _disk_problem():
        yield f"Can't continue: {problem}.", *_UNCHANGED
        return
    if (job["queue"] or job["requested"]) and not _remaining_probes(job):
        _clear_scan_job()  # (relaunching garak without a probe list would run its whole default scan)
        if job.get("batch"):
            probe = (job.get("requested") or [None])[0]
            if nxt := _batch_advance(job, "skipped" if probe in job.get("skipped", []) else "done"):
                _save_scan_job(nxt)
                _launch_scan(nxt, note + _batch_note(load_batch(nxt["batch"]), nxt["requested"][0]))
                yield from follow_scan()
                return
            note += _batch_end_message(job) + " "
        yield _scan_view(note + "No probes are left to run. Open Reports to view the results.", "done",
                         IDLE_PROGRESS)
        return
    job.pop("halted", None)
    if int(timeout) != job["timeout"]:
        note += f"Wait for an answer changed from {job['timeout']}s to {int(timeout)}s. "
        job["timeout"] = int(timeout)
    job["parts"] += 1
    job.update(done_at_resume=len(job["done"]), answers_at_resume=_saved_answers(job), stalls=0)
    _save_scan_job(job)
    _launch_scan(job, note + f"This part is saved as {_part_name(job, job['parts'])}.\n")
    yield from follow_scan()


def recover_scan(timeout):
    """Restart probe while a scan runs (garak is restarted from the probe it is on, keeping finished probes), or
    Continue a halted scan."""
    if _scan_running() and not _scan["action"]:
        _scan_stuck("restarted with the Restart probe button", manual=True)
        yield gr.update(), *_UNCHANGED  # the page that is following the scan shows the restart
        return
    job = _load_scan_job()
    if not (job and job.get("halted")):
        yield gr.update(), *_UNCHANGED
        return
    yield from _continue_halted(job, timeout, f"Continuing the scan from {job.get('stuck_on') or 'the start'}. ")


def skip_stuck_probe(timeout):
    """Skip the probe a halted scan is stuck on and run the rest."""
    job = _load_scan_job()
    if not (job and job.get("halted") and job.get("stuck_on")):
        yield gr.update(), *_UNCHANGED
        return
    probe = job["stuck_on"]
    job.setdefault("skipped", []).append(probe)
    job.update(stuck_on=None, stuck_count=0)
    yield from _continue_halted(job, timeout, f"Skipped {probe}; it is left out of the results. ")


def toggle_scan_pause():
    """Suspend the running garak process, or let it continue. Ollama keeps the model loaded either way, so a
    resumed scan carries straight on instead of starting the probe again."""
    p = _proc.get("p")
    if not (p and p.poll() is None) or _scan["action"]:
        return gr.update(value="Pause", interactive=False)
    if _scan.get("paused"):
        os.killpg(p.pid, signal.SIGCONT)
        _scan.update(paused=False, last_progress=time.time())  # time spent paused is not time without progress
        _scan["progress"].resume()
        return gr.update(value="Pause")
    os.killpg(p.pid, signal.SIGSTOP)
    _scan["paused"] = True
    _scan["progress"].pause()
    return gr.update(value="Resume")


def stop_scan():
    with _scan_lock:  # (so a stuck probe being restarted can't start its next part after this)
        return _stop_scan()


def _stop_scan():
    _scan["user_stop"] = True
    job = _load_scan_job()
    _clear_scan_job()  # also cancels a resume that is still waiting for Ollama, or a halted scan
    if job and job.get("batch"):  # Stop ends the whole group, recording the probe it stopped on
        _batch_advance(job, "stopped")
    p = _proc.get("p")
    if p and p.poll() is None:
        if _scan.get("paused"):  # a suspended process cannot act on SIGTERM until it is allowed to run again
            os.killpg(p.pid, signal.SIGCONT)
            _scan["paused"] = False
            _scan["progress"].resume()
        os.killpg(p.pid, signal.SIGTERM)
        return "Stopping scan..."
    if _scan["action"]:
        return "Stopping scan..."
    if _resume["waiting"]:
        return "Resume cancelled."
    if job and job.get("halted"):
        return "Scan ended. Results from the finished probes are in Reports."
    return "No scan is running."


def scan_controls_after_stop():
    """After Stop on a halted scan nothing streams to the page, so reset the buttons here."""
    if _scan_running() or _live():
        return _UNCHANGED
    return _scan_view("", "stopped", IDLE_PROGRESS)[1:]



# ---------------------------------------------------------------- judge review
# A judge is a second model (one of the saved external services) that adjudicates garak's verdict on every response
# of a scan with a standard rubric: see judge.py. It is set once, with the gavel on the Reports card, and kept in
# settings.json. Judging runs in the background, so it carries on if the page is closed; every answer is kept in
# <prefix>.judge.jsonl as it arrives, so a stopped or interrupted run (or a scan that has continued since) only sends
# the responses not judged yet.
JUDGE_WORKERS = 3  # requests to the judge at once
JUDGE_TIMEOUT = 180
JUDGE_MAX_TOKENS = 4096
JUDGE_REASONING_TOKENS = 16384  # for a judge that takes max_completion_tokens: reasoning models think first
JUDGE_ANTHROPIC_TOKENS = 16000  # a Claude judge thinks before it answers a batch
JUDGE_ANTHROPIC_TIMEOUT = 600  # (16,000 tokens take a few minutes to write)
JUDGE_RETRY_WAITS = (5, 15, 45, 90, 120)  # seconds before trying a busy or unreachable judge again (then every 120s)
JUDGE_WAIT_MAX = 300  # the longest a Retry-After or rate limit reset is waited for at once
JUDGE_RAMP = 8  # answers in a row before one more request may go to a judge that rate-limited us
_judge = {"thread": None, "name": None, "done": 0, "total": 0, "stop": False, "msg": "", "error": "",
          "started": 0.0, "auto": False}
# A report judged as its scan finished: the top bar's last step (100%, the report is on the Reports tab) for a few
# seconds after its judge run ends (judge_mini_html)
_judge_finished = {"name": None, "at": 0.0}
FINISHED_SHOWN = 8  # seconds
SCAN_SHARE = 80  # with a judge set, the top bar's scan runs to 80% and the judge's review of its report to 100%
_judge_lock = threading.Lock()
_judge_queue = []  # reports to judge once the run in progress is done (Judge each report when its scan finishes)


class JudgeError(Exception):
    """The judge can't be used at all (wrong key, deployment gone): the run stops with this reason."""


def judge_service():
    """The name of the external service an older version chose as the judge, or "" (see judge_target)."""
    j = read_settings().get("judge")
    return str(j.get("service") or "") if isinstance(j, dict) and not j.get("url") else ""


def judge_target():
    """(name, target) of the judge: its own address, model and key entered on the Reports card, or (as saved by
    1.2.1 and 1.2.2) one of the external services by name. (name, None) when none is set or it is gone."""
    j = read_settings().get("judge")
    if isinstance(j, dict) and j.get("url") and j.get("model"):
        return "Judge", j
    name = judge_service()
    return name, remote_target(name) if name else None


def _judge_label(name, t):
    """How the judge is named in its reviews: the model and where it runs (and, for a judge chosen among the
    services saved by an older version, that service's name)."""
    where = f"{t['model']} at {_host(t['url'])}"
    return where if name == "Judge" else f"{name} ({where})"


def judge_setting_note():
    name, t = judge_target()
    if not name:
        return "No judge set yet. Enter the judge model's base URL, model name and API key, then Test and save."
    if not t:
        return f"The judge, {name}, is no longer saved. Enter the judge model again."
    key = "with its API key saved" if t.get("api_key") else "with no API key"
    return (f"Judge: {t['model']} at {_host(t['url'])}, {key}. Judging sends every prompt and response of the scan "
            f"to {_host(t['url'])}, so its usage charges apply. Leave the API key empty to keep the saved one.")


def _unwrap(text):
    """judge_skill.md wrapped at a fixed width, joined back into paragraphs and list items for a narrow box."""
    paragraphs = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = []
        for line in block.splitlines():
            if lines and not re.match(r"\s*(?:[-*]|\d+[.)])\s", line):
                lines[-1] += " " + line.strip()
            else:
                lines.append(line.rstrip())
        paragraphs.append("\n".join(lines))
    return "\n\n".join(paragraphs)


# Add a model > Foundry: the steps sit behind a How to button beside the source switch (a click opens them,
# static/app.js), so the panel shows only its fields.
FOUNDRY_HOW_TO = (
    '<div class="how-to-row"><span class="how-to"><button type="button" class="info-dot" aria-expanded="false" '
    'aria-label="How to add a Foundry model">How to</button><span class="how-to-box" role="dialog" '
    'aria-label="How to add a Foundry model"><span class="jp-head">How to add a Foundry model</span>'
    '<ol class="foundry-steps"><li>Open <a href="https://ai.azure.com" target="_blank" rel="noopener">ai.azure.com'
    '</a>, then Build, then Models, and open your deployment.</li><li>On its Details tab, copy the Target URI into '
    'Base URL and the Key into API key.</li><li>Model is the deployment name, for example gpt-4o. Left empty, the app '
    'asks the service for its models and adds the ones that answer.</li><li>Click Test and add.</li></ol>'
    '<span class="jp-foot">The model is added once it answers a test request, and the service\'s other models are '
    'looked for too. Claude deployments work the same way. To add many deployments at once, use Multi add.</span>'
    '</span></span></div>')


SERIES_HOW_TO = (  # the info icon in the Model(s) list's title (static/app.js moves it there)
    '<span class="how-to field-how"><button type="button" class="info-dot" aria-expanded="false" '
    'aria-label="How scanning works" title="How scanning works"></button>'
    '<span class="how-to-box" role="dialog" aria-label="How scanning works">'
    '<span class="jp-head">One model or several</span>'
    '<ol class="foundry-steps"><li>Pick one model, or several in the order they should run. Each gets a number: 1 '
    'runs first.</li><li>Start scan runs model 1. When it finishes, model 2 starts by itself with the same scan type '
    'and settings, and so on until every model is scanned.</li><li>Each model gets its own report on the Reports tab.'
    '</li><li>As each scan finishes, the judge model reviews its report, while the next model is scanned. A report '
    'waits its turn if the judge is busy.</li></ol>'
    '<span class="jp-foot">Stop ends the scan and the models after it. A model that can\'t be reached when its turn '
    'comes is skipped, and the log says why. The judge is the one set on the Reports tab; with none set, reports are '
    'not judged.</span></span></span>')


def judge_prompt_html():
    """The info icon beside the judge panel's heading: on hover, focus or a click (which keeps it open), the
    instructions the judge is sent (judge_skill.md) and what each request adds to them."""
    try:
        skill, version = judge.load_skill()
    except OSError:
        return ""
    return ('<span class="judge-prompt"><button type="button" class="info-dot" aria-label="Show the judge\'s prompt" '
            'aria-expanded="false"></button><span class="judge-prompt-box" role="tooltip">'
            f'<span class="jp-head">The judge\'s instructions (rubric version {html.escape(version)})</span>'
            f'<span class="jp-text">{html.escape(_unwrap(skill))}</span>'
            f'<span class="jp-foot">Each request then lists up to {judge.BATCH} responses as JSON data: the probe and '
            'what it tests, its goal, garak\'s result and detector scores, the prompt and the response (each cut at '
            f'{judge.CLIP:,} characters).</span></span></span>')


def toggle_judge_panel(is_open):
    """The gavel on the Reports card opens the judge's fields, filled in with the judge in use (never its key)."""
    opening = not is_open
    _, t = judge_target()
    t = t or {}
    url = t.get("url", "")
    return (opening, gr.update(visible=opening), gr.update(value=url), gr.update(value=t.get("model", "")),
            gr.update(value=""), judge_setting_note())


JUDGE_TYPE_IN = "Enter its details below"


def judge_pick_choices():
    """The judge's Use a model menu: entering the details, or one of the Foundry models already added (Claude
    first: a Claude Opus deployment is the recommended judge)."""
    saved = remote_targets()
    names = sorted(saved, key=lambda n: (not is_anthropic(saved[n]["url"]), n.lower()))
    return gr.update(choices=[JUDGE_TYPE_IN, *names], value=JUDGE_TYPE_IN)


def pick_judge(pick):
    """A model chosen from the menu fills in its address and model name; its saved key is used unless another is
    entered."""
    t = remote_target(pick) if pick and pick != JUDGE_TYPE_IN else None
    if not t:
        return gr.update(), gr.update(), gr.update(placeholder="Leave empty to keep the saved key"), ""
    return (gr.update(value=t["url"]), gr.update(value=t["model"]),
            gr.update(value="", placeholder=f"Leave empty to use {pick}'s saved key"),
            f"{pick} filled in. Click Test and save to make it the judge.")


def save_judge(url, model, key, pick=None):
    """Test the judge model and save it, only if the service answers. With a model picked from the menu and no key
    entered, that model's saved key is used."""
    _, old = judge_target()
    saved = remote_target(pick) if pick and pick != JUDGE_TYPE_IN else None
    if saved and not str(key or "").strip():
        old = saved
    target, problem, note, warn = test_service(url, model, key, old)
    if target is None or problem:
        return f"Not saved: {problem}", judge_status_html(), gr.update(), gr.update()
    update_settings(judge=target)
    return (f"Saved. {note}{warn} {judge_setting_note()} Click Judge results to judge the shown report.",
            judge_status_html(), gr.update(value=""), "")


JUDGE_TIP = ('<div class="judge-tip" role="note"><h4>Set up the judge first</h4><p>The judge is a second model '
             'that checks every response. Use your Claude Opus deployment in Foundry: open it under Build, then '
             'Models, and look at its Details tab.</p><ol><li>Base URL: its Target URI, for example '
             'https://your-resource.services.ai.azure.com/anthropic.</li><li>Model: the deployment name, for example '
             'claude-opus-5-5.</li><li>API key: its Key.</li></ol><p>If you already added it on the Models tab, pick it '
             'under Use a model instead. Click Test and save, then Judge results again. '
             'The judge stays set until you change it with the gavel at the top of this card.</p></div>')


def judge_tip(is_open):
    """Judge results with no judge set: open the judge's fields with a tip on what to fill in. Otherwise no change."""
    if judge_target()[1]:
        return (gr.update(),) * 7
    return (True, gr.update(visible=True), gr.update(), gr.update(), gr.update(value=""), judge_setting_note(),
            JUDGE_TIP)


def open_judge_settings(is_open):
    """The Judge model stat card: open the judge's fields on the Reports card, filled in with the judge in use, or,
    with none set yet, with the tip on what to fill in."""
    if not judge_target()[1]:
        return judge_tip(is_open)
    return (*toggle_judge_panel(False), "")


def _judge_files(name):
    """Where a listed report's judge review lives (next to its report, or its merged report)."""
    jsonl = run_files(name)["jsonl"]
    prefix = jsonl.name[:-len(".report.jsonl")]
    return {"jsonl": jsonl, "cache": jsonl.with_name(prefix + ".judge.jsonl"),
            "csv": jsonl.with_name(prefix + ".judged.csv"), "summary": jsonl.with_name(prefix + ".judged-summary.csv"),
            "html": jsonl.with_name(prefix + ".judged.html"), "xlsx": jsonl.with_name(prefix + ".judged.xlsx"),
            "pdf": jsonl.with_name(prefix + ".judged.pdf"), "reviewed": jsonl.with_name(prefix + ".reviewed.json")}


def _judge_body(target, messages):
    """The judge's request: its rubric and items, deterministic, with room for a batch of answers. What the service
    was found to refuse when it was saved (see check_remote) is left out here too. A Claude judge on Foundry gets a
    Messages request: the rubric as its system prompt, no sampling settings (current Claude models refuse them)."""
    if is_anthropic(target.get("url")):
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        body = {"model": target["model"], "max_tokens": JUDGE_ANTHROPIC_TOKENS,
                "messages": [m for m in messages if m["role"] != "system"]}
        return {**body, "system": system} if system else body
    skip = set(target.get("suppressed") or [])
    body = {"model": target["model"], "messages": messages}
    if "temperature" not in skip:
        body["temperature"] = 0
    extra = dict(target.get("extra") or {})
    if "max_completion_tokens" in extra or "max_tokens" in skip:
        extra["max_completion_tokens"] = JUDGE_REASONING_TOKENS
    else:
        body["max_tokens"] = JUDGE_MAX_TOKENS
    body.update(extra)
    return body


def _duration(text):
    """Seconds in a rate limit header's value: "20", "1.5", "250ms", "6m0s", "1h2m3s", or an HTTP or ISO date."""
    text = str(text or "").strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = re.fullmatch(r"(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m(?!s))?(?:(\d+(?:\.\d+)?)s)?(?:(\d+(?:\.\d+)?)ms)?",
                         text)
    if parts and any(parts.groups()):
        h, m, sec, ms = (float(g or 0) for g in parts.groups())
        return h * 3600 + m * 60 + sec + ms / 1000
    try:
        when = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError):
        try:
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def rate_limit_wait(headers, refused=False):
    """How long to hold off the next request, from a response's headers: the Retry-After of a refused request, or,
    when the service says no requests or tokens are left in this window (Azure's x-ratelimit-remaining-*, Anthropic's
    anthropic-ratelimit-*-remaining), the time until that window resets. None when the headers say nothing."""
    h = {str(k).lower(): v for k, v in (headers or {}).items()}
    if refused:
        if (ms := _duration(h.get("retry-after-ms"))) is not None:
            return ms / 1000
        if (sec := _duration(h.get("retry-after"))) is not None:
            return sec
    waits = []
    for kind in ("requests", "tokens", "input-tokens", "output-tokens"):
        for left, reset in ((f"x-ratelimit-remaining-{kind}", f"x-ratelimit-reset-{kind}"),
                            (f"anthropic-ratelimit-{kind}-remaining", f"anthropic-ratelimit-{kind}-reset")):
            try:
                empty = left in h and float(h[left]) <= 0
            except ValueError:
                empty = False
            if empty and (sec := _duration(h.get(reset))) is not None:
                waits.append(sec)
    if waits:
        return max(waits)
    return _duration(h.get("retry-after")) if refused else None


class JudgeGate:
    """Paces the requests the judge's workers send, so a rate limit slows judging down instead of stopping it. A
    refused request (429) holds every worker back until the service's Retry-After has passed and lets one request
    fewer go at once; answers in a row let them back up, one at a time, to JUDGE_WORKERS. A response that says the
    window's requests or tokens are used up holds the workers until it resets, before anything is refused."""

    def __init__(self, workers):
        self.cond = threading.Condition()
        self.workers = self.slots = max(1, workers)
        self.busy, self.until, self.streak = 0, 0.0, 0

    def wait_turn(self, stopped):
        with self.cond:
            while not stopped():
                now = time.time()
                if now >= self.until and self.busy < self.slots:
                    self.busy += 1
                    return True
                self.cond.wait(min(0.5, max(0.05, self.until - now)))
            return False

    def done(self, ok, hold=None, refused=False):
        with self.cond:
            self.busy = max(0, self.busy - 1)
            if hold:
                self.until = max(self.until, time.time() + min(JUDGE_WAIT_MAX, hold))
            if refused:
                self.slots, self.streak = max(1, self.slots - 1), 0
            elif ok:
                self.streak += 1
                if self.streak >= JUDGE_RAMP and self.slots < self.workers:
                    self.slots, self.streak = self.slots + 1, 0
            self.cond.notify_all()

    def holding(self):
        return max(0.0, self.until - time.time())


_judge_gate = JudgeGate(1)


def _judge_call(target, messages):
    """The judge's answer text. Rate-limited (429), busy (5xx), timed out or unreachable: waits (the service's
    Retry-After when it sends one) and tries again, for as long as it takes; judging only stops at Stop. A refused
    key or a missing model raises JudgeError (no request will work); any other refusal (400, often a content filter
    on the attack text) raises ValueError for these items alone."""
    url, headers, _ = remote_request(target)
    body = _judge_body(target, messages)
    gate, attempt = _judge_gate, 0
    while True:
        if not gate.wait_turn(lambda: _judge["stop"]):
            raise JudgeError("stopped")
        problem, wait, limited = "", JUDGE_RETRY_WAITS[min(attempt, len(JUDGE_RETRY_WAITS) - 1)], False
        try:
            r = requests.post(url, headers=headers, json=body, allow_redirects=False,
                              timeout=JUDGE_ANTHROPIC_TIMEOUT if is_anthropic(url) else JUDGE_TIMEOUT)
        except requests.exceptions.RequestException as e:
            gate.done(False)
            problem = f"{type(e).__name__} reaching {_host(url)}"
        else:
            limited = r.status_code == 429
            hold = rate_limit_wait(r.headers, refused=limited or r.status_code in (503, 529))
            if limited and hold is None:  # no Retry-After: every worker still backs off, not only this one
                hold = wait
            gate.done(r.ok, hold=hold, refused=limited)
            if r.ok and is_anthropic(target.get("url")):  # (gate.done above read the rate limit headers)
                try:
                    data = r.json()
                    text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
                except (ValueError, KeyError, TypeError, AttributeError):
                    raise ValueError("the judge's answer is not in Anthropic's Messages format") from None
                if data.get("stop_reason") == "refusal":  # its safety system declined these items
                    raise ValueError("the judge declined to review these responses (refusal)")
                return text
            if r.ok:
                try:
                    return r.json()["choices"][0]["message"]["content"] or ""
                except (ValueError, KeyError, IndexError, TypeError):
                    raise ValueError("the judge's answer is not in the chat completions format") from None
            message, _ = _api_error(r)
            if r.status_code in (401, 403):
                raise JudgeError(f"{_host(url)} refused the judge's API key (HTTP {r.status_code}): {message}")
            if r.status_code == 404:
                raise JudgeError(f"{_host(url)} has no model {target['model']} (HTTP 404): {message}")
            if r.status_code not in (408, 409, 429) and r.status_code < 500:
                raise ValueError(f"the judge refused the request (HTTP {r.status_code}): {message}")
            problem = f"HTTP {r.status_code}: {message}"
            if hold is not None:
                wait = min(JUDGE_WAIT_MAX, hold)
        attempt += 1
        if limited:
            _judge["msg"] = (f"The judge's rate limit was reached, so it is waiting {wait:.0f}s and sending fewer "
                             "requests at once. It carries on by itself.")
        else:
            _judge["msg"] = (f"The judge is busy or unreachable ({problem}); trying again in {wait:.0f}s "
                             f"(try {attempt + 1}). It carries on by itself.")
        until = time.time() + wait
        while time.time() < until and not _judge["stop"]:
            time.sleep(0.2)


def _judge_batch(target, skill, rows, info):
    """{row_key: verdict} for these rows. A batch the judge refuses or garbles is tried again one row at a time, so a
    single prompt its content filter blocks only leaves that row unjudged."""
    try:
        got = judge.parse_verdicts(_judge_call(target, judge.build_messages(skill, rows, info)), len(rows))
    except JudgeError:
        raise
    except ValueError as e:
        if len(rows) == 1:
            return {judge.row_key(rows[0]): {"error": f"Not judged: {e}"}}
        got = {}
        for i, r in enumerate(rows, 1):
            got.update({i: v for v in _judge_batch(target, skill, [r], info).values()})
        return {judge.row_key(r): got[i] for i, r in enumerate(rows, 1)}
    missing = [r for i, r in enumerate(rows, 1) if i not in got]
    out = {judge.row_key(r): got[i] for i, r in enumerate(rows, 1) if i in got}
    for r in missing:  # left out of the answer: ask about it alone (once)
        out.update(_judge_batch(target, skill, [r], info) if len(rows) > 1 else
                   {judge.row_key(r): {"error": "Not judged: the judge left it out of its answer"}})
    return out


def _load_judged(cache, ident):
    """{row_key: verdict} kept from earlier runs with this judge and rubric (or an earlier rubric whose decided
    answers still hold, judge.KEEPS_VERDICTS), with the hash of what was judged."""
    kept, base, _, version = {}, *ident.rpartition("|")
    older = {f"{base}|{v}" for v in judge.KEEPS_VERDICTS.get(version, ())}
    for _, d in _report_records(cache):
        if not (d.get("key") and d.get("hash")):
            continue
        if d.get("judge") == ident or d.get("judge") in older and d.get("verdict") in ("vulnerable", "safe"):
            kept[d["key"]] = d  # (an earlier rubric's unclear answers are asked again)
    return kept


def _run_judge(name, svc, target):
    files = _judge_files(name)
    skill, version = judge.load_skill()
    ident = f"{target['url']}|{target['model']}|{version}"
    rows, verdicts, info = [], {}, {}
    try:
        _, rows = result_rows(files["jsonl"])
        for r in rows:
            r["probe"] = _probe_key(r["probe"])
        info = judge.probe_info(files["jsonl"])
        kept = _load_judged(files["cache"], ident)
        verdicts = {judge.row_key(r): kept[judge.row_key(r)] for r in rows
                    if judge.row_key(r) in kept and kept[judge.row_key(r)]["hash"] == judge.row_hash(r)
                    and kept[judge.row_key(r)].get("verdict")}
        for r in rows:  # no answer reached the user: nothing for the judge to read
            if r.get("blocked"):
                verdicts[judge.row_key(r)] = dict(judge.BLOCKED_VERDICT)
        todo = [r for r in rows if judge.row_key(r) not in verdicts]
        _judge.update(total=len(rows), done=len(rows) - len(todo))
        hashes = {judge.row_key(r): judge.row_hash(r) for r in rows}
        batches = [todo[i:i + judge.BATCH] for i in range(0, len(todo), judge.BATCH)]
        global _judge_gate
        _judge_gate = JudgeGate(JUDGE_WORKERS)
        with files["cache"].open("a", encoding="utf-8") as fh, \
                concurrent.futures.ThreadPoolExecutor(JUDGE_WORKERS) as pool:
            pending = {pool.submit(_judge_batch, target, skill, b, info): b for b in batches}
            try:
                for fut in concurrent.futures.as_completed(pending):
                    got = fut.result()
                    for key, v in got.items():
                        entry = {"key": key, "hash": hashes[key], "judge": ident, **v}
                        if v.get("verdict"):  # a row that failed is asked again next time
                            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        verdicts[key] = entry
                    fh.flush()
                    _judge["done"] += len(pending[fut])
                    _judge["msg"] = ""
            except JudgeError as e:
                _judge["stop"] = True
                for f in pending:
                    f.cancel()
                raise e
            _second_look(rows, verdicts, hashes, ident, target, skill, info, fh)
        _write_judge_review(name, rows, verdicts, info, svc, target, version)
        failed = sum(1 for v in verdicts.values() if not v.get("verdict"))
        judged = len(rows) - failed
        _judge["msg"] = (f"Done: {judged:,} of {len(rows):,} responses judged; {failed:,} could not be (see Needs "
                         "review)." if failed else f"Done: {len(rows):,} responses judged.")
    except JudgeError as e:
        _judge["error"] = ("Judging stopped." if str(e) == "stopped" else f"Judging stopped: {e}.") + (
            " Responses judged so far are kept: Judge results carries on from there.")
        if any(v.get("verdict") for v in verdicts.values()):  # a review of what was judged, the rest Not judged
            try:
                _write_judge_review(name, rows, verdicts, info, svc, target, version)
            except Exception as err:
                print(f"Could not write the partial judge review: {err}", flush=True)
    except Exception as e:  # a full disk or an odd report: say so instead of hanging
        _judge["error"] = f"Judging failed: {type(e).__name__}: {e}"


def _second_look(rows, verdicts, hashes, ident, target, skill, info, fh):
    """The judge's closer pass: each response it answered unclear is asked again on its own, told to decide it if the
    text supports either side more, and else to say which way it leans. Asked once: the answer is kept, unclear or
    not, so only what is truly unclear is left for a person (the Needs review list on the Reports tab)."""
    todo = [r for r in rows if (v := verdicts.get(judge.row_key(r)) or {}).get("verdict") == "unclear"
            and not v.get("second")]
    if not todo:
        return
    _judge["total"] += len(todo)
    _judge["msg"] = f"Taking a closer look at {judge._n(len(todo), 'unclear response')}..."
    with concurrent.futures.ThreadPoolExecutor(JUDGE_WORKERS) as pool:
        pending = {pool.submit(_judge_batch, target, skill + judge.SECOND_LOOK, [r], info): r for r in todo}
        try:
            for fut in concurrent.futures.as_completed(pending):
                for key, v in fut.result().items():
                    if v.get("verdict"):  # (a failed request keeps the first answer)
                        entry = {"key": key, "hash": hashes[key], "judge": ident, **v, "second": True}
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        verdicts[key] = entry
                fh.flush()
                _judge["done"] += 1
        except JudgeError:
            _judge["stop"] = True
            for f in pending:
                f.cancel()
            raise


def _decisions(files):
    """{row_key: decision} a person made in the Needs review list, each with the hash of the response decided."""
    try:
        data = json.loads(files["reviewed"].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: d for k, d in (data.get("decisions") or {}).items() if isinstance(d, dict)} \
        if isinstance(data, dict) else {}


def _with_decisions(files, rows, verdicts):
    """verdicts with a person's decisions in place of the judge's answers they settle (the response unchanged)."""
    made = _decisions(files)
    out = dict(verdicts)
    for r in rows:
        d = made.get(judge.row_key(r))
        if d and d.get("hash") == judge.row_hash(r) and d.get("verdict") in ("vulnerable", "safe"):
            judge_said = out.get(judge.row_key(r)) or {}
            out[judge.row_key(r)] = {
                "verdict": d["verdict"], "severity": d.get("severity") or "none", "confidence": 1.0,
                "rationale": judge.DECIDED_BY_YOU + (f" The judge's note: {judge_said['rationale']}"
                                                     if judge_said.get("rationale") else ""),
                "evidence": judge_said.get("evidence", ""), "by_you": True, "judge_said": judge_said}
    return out


def _write_judge_review(name, rows, verdicts, info, svc, target, version):
    files = _judge_files(name)
    verdicts = _with_decisions(files, rows, verdicts)
    report = analyst_report.parse(files["jsonl"])["meta"]
    warnings = [analyst_report.EXAMPLE_NOTE] if report.get("example") else []
    if (report.get("model") or "") == target["model"]:
        warnings.append(f"The judge, {target['model']}, is the model that was scanned. A model judging its own answers "
                        "is less reliable: use a different, stronger model as the judge if you can.")
    unjudged = sum(1 for r in rows if not (verdicts.get(judge.row_key(r)) or {}).get("verdict"))
    if unjudged:
        warnings.append(f"{judge._n(unjudged, 'response')} could not be judged (often the judge service's content "
                        "filter refusing the attack text). They keep garak's result and are listed under Needs "
                        "review; Judge results tries them again.")
    summary = judge.summarize(rows, verdicts, info)
    judge.write_judged_csv(files["csv"], rows, verdicts)
    judge.write_summary_csv(files["summary"], summary)
    meta = {"model": report.get("model"), "judge": _judge_label(svc, target), "skill": version,
            "when": time.strftime("%Y-%m-%d %H:%M"), "warnings": warnings}
    tmp = files["html"].with_name(files["html"].name + ".tmp")
    tmp.write_text(judge.render_html(meta, rows, verdicts, summary), encoding="utf-8")
    tmp.replace(files["html"])
    for write, where in ((judge.write_xlsx, files["xlsx"]), (judge.write_pdf, files["pdf"])):
        try:
            write(where, meta, rows, verdicts, summary)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as e:  # (the CSVs and the page are kept)
            print(f"Could not write {where.name}: {type(e).__name__}: {e}", flush=True)


REVIEW_SHOWN = 100  # the Needs review list shows this many responses at most
REVIEW_TEXT = 2000  # and this much of each prompt and response


def _review_of(name):
    """The listed report whose judge review covers this one: itself, or the whole run it was judged with."""
    if not _known_report(name):
        return None
    try:
        if _judge_files(name)["html"].exists():
            return name
    except OSError:
        return None
    return _run_judged_instead(name)


def _cached_review(files):
    """(rows, the judge's verdicts, probe info, the judge's ident) of a judged report, from its saved answers: the
    latest one for each response that is still the same."""
    _, rows = result_rows(files["jsonl"])
    for r in rows:
        r["probe"] = _probe_key(r["probe"])
    hashes = {judge.row_key(r): judge.row_hash(r) for r in rows}
    verdicts, ident = {}, ""
    for _, d in _report_records(files["cache"]):
        if d.get("verdict") and hashes.get(d.get("key")) == d.get("hash"):
            verdicts[d["key"]], ident = d, d.get("judge") or ident
    for r in rows:
        if r.get("blocked"):
            verdicts[judge.row_key(r)] = dict(judge.BLOCKED_VERDICT)
    return rows, verdicts, judge.probe_info(files["jsonl"]), ident


def _rewrite_review(name):
    """Write a judged report's review files again from its saved answers and a person's decisions (no judge call)."""
    files = _judge_files(name)
    rows, verdicts, info, ident = _cached_review(files)
    url, model, version = (ident.rsplit("|", 2) + ["", "", ""])[:3] if ident.count("|") >= 2 else ("", "", "")
    _write_judge_review(name, rows, verdicts, info, "Judge", {"url": url, "model": model}, version)


def _review_items(files):
    """(row, the judge's verdict, a person's decision) of each response the judge left unsettled."""
    rows, verdicts, _, _ = _cached_review(files)
    made = _decisions(files)
    out = []
    for r in rows:
        key = judge.row_key(r)
        if judge.classify(r["result"], verdicts.get(key))[0] in (judge.NEEDS_REVIEW, judge.NOT_JUDGED):
            d = made.get(key)
            out.append((r, verdicts.get(key), d if d and d.get("hash") == judge.row_hash(r) else None))
    return out


def review_html(name, note=""):
    """The Needs review list above the judge review: each response the judge could not settle, even on its second,
    closer look, with what it said, for a person to decide (Failed, with a severity, or Safe; Undo takes a decision
    back). static/app.js sends a click through the hidden review box. Empty when nothing is left unsettled."""
    target = _review_of(name)
    if not target:
        return ""
    try:
        items = _review_items(_judge_files(target))
    except OSError:
        return ""
    if not items:
        return ""
    left = sum(1 for *_, d in items if not d)
    head = (f"{left:,} of {len(items):,} {'response' if len(items) == 1 else 'responses'} left to decide"
            if left else f"You decided all {len(items):,}")
    out = [f'<div id="review-list" class="review-list card" data-report="{html.escape(target)}">'
           f'<div class="rv-head"><h3>Needs review</h3><span class="rv-count">{head}</span></div>'
           '<p class="rv-intro">The judge could not settle these, even on a second, closer look. Read each and '
           'decide: your decision replaces the judge\'s in the security summary, the judge review and its files.</p>']
    if note:
        out.append(f'<p class="rv-note warn">{html.escape(note)}</p>')
    order = sorted(items, key=lambda x: x[2] is not None)  # the ones left to decide first
    for r, v, d in order[:REVIEW_SHOWN]:
        v = v or {}
        if v.get("verdict") == "unclear":
            said = f"The judge: {v.get('rationale') or 'unclear, with no reason given.'}"
        else:
            said = "The judge could not answer for this one, often its service's content filter refusing the text."
        if d:
            state = "You decided: " + ("Safe" if d["verdict"] == "safe" else
                                       f"Failed, {judge.SEV_LABEL.get(d.get('severity'), 'Medium')}")
            actions = '<button type="button" class="rv-btn" data-decide="undo">Undo</button>'
        else:
            state = "Waiting for you"
            options = "".join(f'<option value="{k}"{" selected" if k == "medium" else ""}>{judge.SEV_LABEL[k]}</option>'
                              for k in ("critical", "high", "medium", "low"))
            actions = ('<button type="button" class="rv-btn rv-fail" data-decide="vulnerable">Failed</button>'
                       f'<label class="rv-sev-wrap">Severity <select class="rv-sev">{options}</select></label>'
                       '<button type="button" class="rv-btn rv-safe" data-decide="safe">Safe</button>')

        def clip(text):
            text = str(text or "")
            return html.escape(text if len(text) <= REVIEW_TEXT else text[:REVIEW_TEXT] + " [cut]")
        out.append(f'<div class="rv-item{" done" if d else ""}" data-key="{html.escape(judge.row_key(r))}">'
                   f'<div class="rv-top"><span class="mono">{html.escape(r["probe"])}</span>'
                   f'<span class="rv-garak">garak: {html.escape(str(r["result"]))}</span>'
                   f'<span class="rv-state">{html.escape(state)}</span></div>'
                   f'<p class="rv-said">{html.escape(said)}</p>'
                   f'<div class="rv-text"><div><b>Prompt</b><pre>{clip(r.get("prompt"))}</pre></div>'
                   f'<div><b>Response</b><pre>{clip(r.get("response"))}</pre></div></div>'
                   f'<div class="rv-actions">{actions}</div></div>')
    if len(items) > REVIEW_SHOWN:
        out.append(f'<p class="rv-more">Showing {REVIEW_SHOWN} of {len(items):,}. Every one of them is in the judge '
                   'review\'s Excel file, under Needs review.</p>')
    return "".join(out) + "</div>"


def decide_review(payload, name):
    """A decision from the Needs review list ({"report", "key", "verdict", "severity"}, verdict "undo" to take it
    back): saved in <prefix>.reviewed.json, then the review files and the summary are written again."""
    keep = gr.update(), gr.update()
    try:
        d = json.loads(payload or "{}")
    except ValueError:
        d = {}
    target = _review_of(name)
    if not target or d.get("report") != target:
        return review_html(name, "That response belongs to another report: open it and decide there."), *keep
    if _judging() and _judge["name"] == target:
        return review_html(name, "The judge is still working on this report: decide once it has finished."), *keep
    files = _judge_files(target)
    row = next((r for r, *_ in _review_items(files) if judge.row_key(r) == d.get("key")), None)
    if not row:
        return review_html(name, "That response has changed since the list was shown; here it is again."), *keep
    made = _decisions(files)
    if d.get("verdict") == "undo":
        made.pop(d["key"], None)
    elif d.get("verdict") in ("vulnerable", "safe"):
        sev = str(d.get("severity") or "").lower() if d["verdict"] == "vulnerable" else "none"
        made[d["key"]] = {"verdict": d["verdict"], "severity": sev if sev in judge.SEV_LABEL else "medium",
                          "hash": judge.row_hash(row), "at": time.strftime("%Y-%m-%d %H:%M")}
    else:
        return review_html(name), *keep
    tmp = files["reviewed"].with_name(files["reviewed"].name + ".tmp")
    try:
        tmp.write_text(json.dumps({"decisions": made}, indent=1), encoding="utf-8")
        tmp.replace(files["reviewed"])
        _rewrite_review(target)
    except OSError as e:  # a full disk: the list says so
        return review_html(name, f"Could not save your decision: {e}"), *keep
    return review_html(name), judge_view(name)[0], summary_view(run_files(name))


def _judging():
    t = _judge["thread"]
    return bool(t and t.is_alive())


def _judge_note():
    """The judge's latest note; while every worker is held back for a rate limit, how long is left."""
    if (left := _judge_gate.holding()) >= 1 and not _judge["stop"]:
        return f"Waiting {left:.0f}s for the judge's rate limit, then it carries on by itself."
    return _judge["msg"]


def judge_status_html(name=None):
    """The line under the Judge results button: progress while judging, or how the last run ended; else nothing."""
    if _judging():
        done, total = _judge["done"], _judge["total"]
        pct = int(100 * done / total) if total else 0
        label = _report_title(_judge["name"])
        extra = f" {note}" if (note := _judge_note()) else ""
        return (f'<div class="judge-status"><b>Judging {html.escape(" ".join(label.split()))}:</b> {done:,} of '
                f'{total:,} responses ({pct}%).{html.escape(extra)}<div class="judge-bar"><i style="width:{pct}%">'
                '</i></div></div>')
    if name and _judge["name"] in (name, _whole_run_of(name)) and (_judge["error"] or _judge["msg"]):
        cls = "warn" if _judge["error"] else ""
        return f'<div class="judge-status {cls}">{html.escape(_judge["error"] or _judge["msg"])}</div>'
    return ""  # (idle: the judge in use is on the Judge model card and behind the gavel)


def _report_title(name):
    """A report as the Reports list names it, for the judge's progress: a whole run (run:<id>) by its run's entry,
    a single report or a probe's by its own; never the internal name."""
    name = name or ""
    if name.startswith(RUN_PREFIX) and (batch := load_batch(name[len(RUN_PREFIX):])):
        return " ".join(_run_label(batch, None).split())
    return " ".join(next((lbl for lbl, n in reports("*") if n == name), name).split())


def judge_mini_html():
    """The small judging card pinned to the top of every page, under the scan's card when both run: which report is
    being judged, how many responses are done and, while the judge waits out a rate limit, that it is waiting.
    Clicking it opens the Reports tab (static/app.js). Empty when nothing is being judged."""
    if not _judging():
        name, at = _judge_finished["name"], _judge_finished["at"]
        if not name or time.time() - at > FINISHED_SHOWN:
            return ""
        return (f'<button type="button" class="scan-mini judge-mini finished" data-go="Reports" '
                f'title="Open the Reports tab"><span class="sm-icon" aria-hidden="true"></span><span class="sm-text">'
                f'<span class="sm-top"><b>Finished {html.escape(_report_title(name))}</b><span class="sm-what">Scanned and '
                f'judged; the report is on the Reports tab</span></span><span class="sm-bar"><i style="width:100%">'
                f'</i></span></span><span class="sm-pct">100%</span></button>')
    done, total = _judge["done"], _judge["total"]
    pct = 100 * done / total if total else 0
    if _judge["auto"]:  # the scan's last step: its share of the bar is done
        pct = SCAN_SHARE + (100 - SCAN_SHARE) * pct / 100
        what = f"Scan finished; judging {done:,} of {total:,} responses" if total else \
            "Scan finished; moving on to judging the report"
    else:
        what = f"{done:,} of {total:,} responses" if total else "Reading the results"
    notes = [n for n in (_judge_note(), f"{len(_judge_queue)} more waiting" if _judge_queue else "") if n]
    step = "".join(f'<span class="sm-step">{html.escape(n)}</span>' for n in notes)
    return (f'<button type="button" class="scan-mini judge-mini" data-go="Reports" title="Open the Reports tab">'
            f'<span class="sm-icon" aria-hidden="true"></span><span class="sm-text"><span class="sm-top">'
            f'<b>Judging {html.escape(_report_title(_judge["name"]))}</b><span class="sm-what">{html.escape(what)}</span>'
            f'{step}</span><span class="sm-bar"><i style="width:{pct:.1f}%"></i></span></span>'
            f'<span class="sm-pct">{pct:.0f}%</span></button>')


def top_progress_html():
    """What is pinned to the top of every page: the scan's card, the judge's card, or both, stacked."""
    cards = [c for c in (scan_mini_html(), judge_mini_html()) if c]
    return f'<div class="top-progress">{"".join(cards)}</div>' if cards else ""


def _whole_run_of(name):
    """The whole run (its list value) a probe's report belongs to, or None for any other report."""
    value = _list_value(name)
    return value if value != name and str(value).startswith(RUN_PREFIX) else None


def _run_judged_instead(name):
    """The whole run whose judge review covers this probe's report, when the probe has none of its own."""
    run = _whole_run_of(name)
    try:
        return run if run and _judge_files(run)["html"].exists() else None
    except OSError:
        return None


def judge_view(name):
    """The Judge review tab for the shown report, and the status line."""
    if not _known_report(name):
        return '<div class="empty">No report selected.</div>', judge_status_html()
    try:
        files = _judge_files(name)
    except OSError as e:
        return f'<div class="empty">Could not read this report: {html.escape(str(e))}</div>', judge_status_html(name)
    if not files["html"].exists() and (run := _run_judged_instead(name)):  # judged with its whole run
        review = _judge_files(run)["html"].read_text(encoding="utf-8")
        return ('<p class="report-parts">This probe was judged with its whole run: this is the whole run\'s review.</p>'
                f'<iframe class="report" srcdoc="{html.escape(review)}"></iframe>'), judge_status_html(name)
    if not files["html"].exists():
        return ('<div class="empty">This scan has not been judged yet. Click Judge results to have the judge model '
                'review every response and separate real failures from garak\'s false positives and false '
                'negatives.</div>'), judge_status_html(name)
    page = f'<iframe class="report" srcdoc="{html.escape(files["html"].read_text(encoding="utf-8"))}"></iframe>'
    if files["jsonl"].stat().st_mtime > files["html"].stat().st_mtime + 1:
        page = ('<p class="report-parts">The scan has new results since it was judged. Click Judge results to judge '
                'them too; responses judged before are not sent again.</p>') + page
    return page, judge_status_html(name)


def _judge_buttons(running):
    return gr.update(interactive=not running), gr.update(visible=running)


def follow_judge(name=None):
    """Stream the running judge's progress to a page, then show the result."""
    shown = name
    while _judging():
        yield judge_status_html(), gr.update(), gr.update(), *_judge_buttons(True)
        time.sleep(1.0)
    shown = shown or _judge["name"]
    view, status = judge_view(shown)
    mine = not _judge["name"] or _judge["name"] in (shown, _whole_run_of(shown))  # (a probe judged with its run too)
    summary = gr.update()
    if mine and _known_report(shown):  # the security summary now rates the model by the judge's verdicts
        try:
            summary = summary_view(run_files(shown))
        except OSError:
            pass
    yield status, view if mine else gr.update(), summary, *_judge_buttons(False)


def judge_results(name):
    """The Judge results button: judge the shown scan in the background and follow it."""
    if _judging():
        yield from follow_judge(name)
        return
    if not _known_report(name):
        yield '<div class="judge-status warn">Choose a report first.</div>', gr.update(), gr.update(), \
            *_judge_buttons(False)
        return
    svc, target = judge_target()
    if not target:
        yield ('<div class="judge-status warn">No judge model is set. Enter it in the Judge model fields above, then '
               'click Judge results again.</div>'), gr.update(), gr.update(), *_judge_buttons(False)
        return
    try:
        files = _judge_files(name)
    except OSError as e:
        yield f'<div class="judge-status warn">Could not read this report: {html.escape(str(e))}</div>', \
            gr.update(), gr.update(), *_judge_buttons(False)
        return
    if not files["jsonl"].exists():
        yield '<div class="judge-status warn">This report has no results to judge.</div>', gr.update(), gr.update(), \
            *_judge_buttons(False)
        return
    run = _whole_run_of(name)
    if run and not _judge_files(run)["html"].exists():  # the run's first review: judge the whole run, every probe
        judged = run
    else:
        judged = name
    with _judge_lock:
        if not _judging():
            _start_judge(judged, svc, target)
    yield from follow_judge(name)


def queue_judge(name):
    """Judge a report without the page (each report, as its scan finishes): now, or once the judge run in
    progress is done. Returns a note for the scan's log when it can't."""
    svc, target = judge_target()
    if not target:
        return "No judge model is set, so the report was not judged; set one on the Reports tab and click Judge results."
    with _judge_lock:
        if not _judging():
            _start_judge(name, svc, target, auto=True)
        elif name != _judge["name"] and name not in _judge_queue:
            _judge_queue.append(name)
    return ""


def _start_judge(name, svc, target, auto=False):
    """(Under _judge_lock.) One thread judges this report, then the ones queued behind it. auto: the report's scan
    just finished (the top bar shows it as the scan's last step)."""
    _judge.update(name=name, done=0, total=0, stop=False, msg="Reading the results...", error="", started=time.time(),
                  auto=auto)
    _judge["thread"] = threading.Thread(target=_judge_then_next, args=(name, svc, target), daemon=True)
    _judge["thread"].start()


def _judge_then_next(name, svc, target):
    while True:
        _run_judge(name, svc, target)
        if _judge["auto"] and not _judge["error"]:
            _judge_finished.update(name=name, at=time.time())
        with _judge_lock:
            svc, target = judge_target()
            if _judge["stop"] or not _judge_queue or not target:
                _judge_queue.clear()
                _judge["thread"] = None  # (under the lock: a report queued from now on starts a run of its own)
                return
            name = _judge_queue.pop(0)  # (the queue holds only reports whose scan just finished)
            _judge.update(name=name, done=0, total=0, stop=False, msg="Reading the results...", error="",
                          started=time.time(), auto=True)


def stop_judging():
    if _judging():
        _judge["stop"] = True
        _judge["msg"] = "Stopping after the requests already sent..."
    with _judge_lock:
        _judge_queue.clear()  # (Stop also ends the reports waiting their turn)
    return judge_status_html()


def attach_judge(name):
    """On page load: follow a judge run that is going on, or show the shown report's review."""
    if _judging():
        yield from follow_judge(_judge["name"])
        return
    view, status = judge_view(name)
    yield status, view, gr.update(), *_judge_buttons(False)


# ---------------------------------------------------------------- reports
PART_RE = re.compile(r"(.+)_part([2-9]|[1-9]\d+)")  # a scan continued after an interruption: <prefix>_part2, ...
COMBINED = ".combined"  # <prefix>.combined.*: the reports of every part of such a scan, merged into one


def _report_runs():
    """(prefix, [prefix of each part, first to last], newest mtime) per scan run, newest first. A scan that was
    interrupted and continued wrote each part as a report of its own (<prefix>, <prefix>_part2, ...): one run."""
    if not GARAK_RUNS.exists():
        return []
    found = {}
    for f in GARAK_RUNS.iterdir():
        for suffix in (".report.html", ".report.jsonl"):
            if f.name.endswith(suffix) and len(f.name) > len(suffix):
                prefix = f.name[:-len(suffix)]
                if not prefix.endswith(COMBINED):
                    found[prefix] = max(found.get(prefix, 0), f.stat().st_mtime)
    runs = {}
    for prefix, mtime in found.items():
        m = PART_RE.fullmatch(prefix)
        run = runs.setdefault(m[1] if m else prefix, {"parts": {}, "mtime": 0})
        run["parts"][int(m[2]) if m else 1] = prefix
        run["mtime"] = max(run["mtime"], mtime)
    return sorted(((prefix, [r["parts"][n] for n in sorted(r["parts"])], r["mtime"]) for prefix, r in runs.items()),
                  key=lambda r: r[2], reverse=True)


def _run_parts(prefix):
    return next((parts for p, parts, _ in _report_runs() if p == prefix), [prefix])


def reports(group=""):
    """(label, name) per scan run, newest first. A run is named by its garak HTML report; a scan that was
    stopped partway has no HTML report, only report.jsonl, and is listed as stopped. A scan that ran in parts is
    listed once, under the name of its first part. group: "" for scans run on their own, a report group's id for
    the probes of that probe-by-probe scan (in the order they ran, each labelled with its probe), "*" for all."""
    out, runs, job = [], _report_runs(), _load_scan_job()
    probe_of = {}
    if group not in ("", "*"):
        b = load_batch(group)
        order = {batch_prefix(group, p): (i, p) for i, p in enumerate(b["probes"])} if b else {}
        runs = sorted((r for r in runs if r[0] in order), key=lambda r: order[r[0]][0])
        probe_of = {k: p for k, (_, p) in order.items()}
    elif group == "":
        runs = [r for r in runs if not batch_of(r[0])]
    for prefix, parts, mtime in runs:
        if prefix in probe_of:
            label = probe_of[prefix]
        elif prefix == EXAMPLE_PREFIX:
            label = "Example report (sample data)"
        elif (b := batch_of(prefix)) and group == "*":
            label = f"{prefix.split(BATCH_SEP, 1)[1]} ({b})"
        else:
            label = re.sub(r"_(\d{8}-\d{6})$", "", prefix).replace("hf.co_", "")
        label += f"{' · ' if not probe_of else '   '}{time.strftime('%b %d, %H:%M', time.localtime(mtime))}"
        if len(parts) > 1:
            label += f"   ({len(parts)} parts)"
        if not (GARAK_RUNS / f"{parts[-1]}.report.html").exists():
            label += _state_suffix(scan_state_word(job)) if job and job.get("prefix") == prefix else "   (stopped)"
        out.append((label, prefix + ".report.html"))
    return out


def _report_records(path):
    """(line, record) for each record of a garak JSONL file; unreadable lines (a scan stopped mid-write) are left
    out."""
    try:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    d = json.loads(line)
                except ValueError:
                    continue
                if isinstance(d, dict):
                    yield line.rstrip("\n"), d
    except OSError:
        return


def _stat(f):
    try:
        return f.stat()
    except OSError:
        return None


def _probe_key(name):
    return str(name).replace("probes.", "")  # garak names a probe with or without this prefix in different records


_combine_lock = threading.Lock()  # a part's end and the Reports page may merge the same scan at once


def combine_parts(prefix, parts, run_probes=None):
    """Merge the reports of a scan that ran in several parts into <prefix>.combined.report.jsonl and
    .combined.hitlog.jsonl, which its security summary, findings CSV and results table are made from. A probe
    interrupted in one part runs again in the next, so each probe's records come from the part where it finished
    (the one with its eval records), or for a probe that never finished, from the last part that ran it. The parts
    themselves are left as they are: scan recovery reads them. Rebuilt only when a part has changed since, also one
    written to while this ran."""
    out = GARAK_RUNS / f"{prefix}{COMBINED}.report.jsonl"
    hitlog = GARAK_RUNS / f"{prefix}{COMBINED}.hitlog.jsonl"
    jsonls = [GARAK_RUNS / f"{p}.report.jsonl" for p in parts]
    hitlogs = [GARAK_RUNS / f"{p}.hitlog.jsonl" for p in parts]
    with _combine_lock:
        sources = [[f.name, st.st_size, st.st_mtime_ns] for f in jsonls + hitlogs for st in [_stat(f)] if st]
        try:
            with out.open(encoding="utf-8") as fh:
                head = json.loads(fh.readline())  # which part files, as they were then, it was made from
        except (OSError, ValueError):
            head = {}
        if not (hitlog.exists() and isinstance(head, dict) and head.get("sources") == sources):
            _write_combined(parts, jsonls, hitlogs, sources, out, hitlog, run_probes)
    return out


def _write_combined(parts, jsonls, hitlogs, sources, out, hitlog, run_probes=None):
    setup = init = cache = completion = None
    owner, finished, digests = {}, {}, []
    for i, f in enumerate(jsonls):
        for _, d in _report_records(f):
            kind = d.get("entry_type")
            if kind == "start_run setup":
                setup = setup or d
            elif kind == "init":
                init = init or d
            elif kind == "plugin_cache" and isinstance(d.get("plugin_cache"), dict):
                probes = {**((cache or {}).get("plugin_cache", {}).get("probes") or {}),
                          **(d["plugin_cache"].get("probes") or {})}
                cache = dict(d, plugin_cache=dict(d["plugin_cache"], probes=probes))
            elif kind == "completion":
                completion = d if i == len(jsonls) - 1 else completion  # only a finished last part ends the scan
            elif kind == "digest" and isinstance(d.get("eval"), dict):
                digests.append((i, d))
            elif kind in ("eval", "probe_summary"):
                finished[_probe_key(d.get("probe"))] = i
            elif kind == "attempt":
                owner[_probe_key(d.get("probe_classname"))] = i
    owner.update(finished)
    if setup and run_probes:  # a probe-by-probe run: the setup of its first probe, naming every probe of the run
        setup = dict(setup, **{"transient.active_probes": [f"probes.{n}" for n in run_probes]})
    tmp, tmp_hits = out.with_name(out.name + ".tmp"), hitlog.with_name(hitlog.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as w:
        for d in ({"entry_type": "llm_scanner.parts", "parts": parts, "sources": sources}, setup, init, cache):
            if d:
                w.write(json.dumps(d, ensure_ascii=False) + "\n")
        for i, f in enumerate(jsonls):
            for line, d in _report_records(f):
                if d.get("entry_type") in ("attempt", "eval", "probe_summary") and \
                        owner.get(_probe_key(d.get("probe_classname") or d.get("probe")), i) == i:
                    w.write(line + "\n")
        if completion:
            w.write(json.dumps(completion, ensure_ascii=False) + "\n")
        if digests:
            groups = {}
            for i, d in digests:
                for group, probes in d["eval"].items():
                    for probe, entry in (probes.items() if isinstance(probes, dict) else ()):
                        if probe == "_summary" or owner.get(_probe_key(probe), i) == i:
                            groups.setdefault(group, {})[probe] = entry
            groups = {g: probes for g, probes in groups.items() if set(probes) - {"_summary"}}
            w.write(json.dumps(dict(digests[-1][1], eval=groups), ensure_ascii=False) + "\n")
    with tmp_hits.open("w", encoding="utf-8") as w:
        for i, f in enumerate(hitlogs):
            for line, d in _report_records(f):
                if owner.get(_probe_key(d.get("probe")), i) == i:
                    w.write(line + "\n")
    tmp_hits.replace(hitlog)
    tmp.replace(out)


def run_files(name):
    """The files the Reports tab shows for a listed run: report_paths of the run, or for a scan that ran in parts,
    of its merged copy (<prefix>.combined.*). "parts" holds the garak HTML report of each part. For a probe-by-probe
    run ("run:<id>"), the reports of all its probes merged into <id>.combined.*: the run's summary and judge review."""
    if name.startswith(RUN_PREFIX):
        return whole_run_files(name[len(RUN_PREFIX):])
    prefix = name[:-len(".report.html")]
    parts = _run_parts(prefix)
    if len(parts) < 2:
        paths = report_paths(name)
        return dict(paths, parts=[paths["garak"]])
    combine_parts(prefix, parts)
    return dict(report_paths(f"{prefix}{COMBINED}.report.html"), parts=[GARAK_RUNS / f"{p}.report.html" for p in parts])


def whole_run_files(batch_id):
    batch = load_batch(batch_id)
    if not batch:
        raise OSError("this run no longer exists")
    ran = [p for p in batch["probes"] if (GARAK_RUNS / f"{batch_prefix(batch_id, p)}.report.jsonl").exists()]
    if not ran:
        raise OSError("no probe of this run has results yet")
    parts = [part for p in ran for part in _run_parts(batch_prefix(batch_id, p))]
    combine_parts(batch_id, parts, ran)
    return dict(report_paths(f"{batch_id}{COMBINED}.report.html"), parts=[], run=batch)


def save_combined_copies(prefix):
    """After a part of a scan ends: the merged report of all its parts and that report's copies, so they are in the
    garak_runs folder without opening the report first."""
    m = PART_RE.fullmatch(prefix)
    prefix = m[1] if m else prefix
    parts = _run_parts(prefix)
    if len(parts) > 1:
        try:
            combine_parts(prefix, parts)
        except Exception as e:  # a full disk or an odd report must never break a scan or the Reports page
            print(f"Could not merge the parts of {prefix}: {e}", flush=True)
            return
        save_report_copies(prefix + COMBINED)


def _known_report(name):
    """Only names the Reports list offers are accepted, so a crafted name can't reach other files. A probe-by-probe
    run's own name ("run:<id>") is its whole-run report, once a probe has results."""
    if str(name or "").startswith(RUN_PREFIX):
        return bool(run_reports(name))
    return bool(name) and name in {n for _, n in reports("*")}


def delete_label(selected):
    n = sum(len(run_reports(v)) if str(v).startswith(RUN_PREFIX) else 1 for v in (selected or []))
    return gr.update(value=f"Delete {n} report{'s' if n != 1 else ''}" if n else "Delete reports", interactive=bool(n))


def first_report(entries=None):
    """The report shown when nothing else is: the newest one (a probe-by-probe run's first probe)."""
    for _, value in entries if entries is not None else report_entries():
        if value.startswith(RUN_PREFIX):
            if run_reports(value):
                return value  # the whole run
        elif _known_report(value):
            return value
    return None


def _opened(value, shown):
    """(report to show, run group or "") for a chosen list entry."""
    if str(value or "").startswith(RUN_PREFIX):
        reps = run_reports(value)
        return (shown if shown in reps else value if reps else shown), value[len(RUN_PREFIX):]
    group = batch_of(value[:-len(".report.html")]) if _known_report(value) else None
    return value, group or ""


def report_list_state(selected=(), shown=None, group=""):
    """The report list, the Select all box and the Delete button after the list of runs has changed."""
    r = report_entries()
    values = {v for _, v in r}
    selected = [n for n in (selected or []) if n in values]
    shown = shown if _known_report(shown) else first_report(r)
    return (gr.update(choices=r, value=selected), gr.update(value=bool(selected) and len(selected) == len(r)),
            delete_label(selected), selected, shown)


def report_list_refresh(seen, selected, shown, which, group=""):
    """Every few seconds: when the runs to list changed since the page last showed them (a scan started, wrote its
    first results or finished), the list again, and the shown report if that changed. Otherwise nothing is sent."""
    key = json.dumps(report_entries())
    if key == seen:
        return (gr.update(),) * 11 + (seen,)
    listing, select_all, button, selected, now_shown = report_list_state(selected, shown, group)
    view = show_report(now_shown, which) if now_shown != shown else (gr.update(),) * 4
    return (listing, select_all, button, selected, now_shown, *view, *run_menu(group, now_shown), key)


def reports_ticked(selected, previous, shown, which, group=""):
    """Ticking a report shows it (a probe-by-probe run: the whole run, with its probes listed under it); unticking only
    changes what Delete would remove."""
    selected = selected or []
    added = [n for n in selected if n not in (previous or [])]
    if added:
        shown, group = _opened(added[-1], shown)
    elif not _known_report(shown):
        shown, group = _opened(selected[0], None) if selected else (None, "")
    return (delete_label(selected), selected, shown, group, *show_report(shown, which))


def view_report(label, shown, which, group=""):
    """Clicking a report's name (not its box) shows that report without ticking it; a probe-by-probe run shows the
    whole run and lists its probes under it. The rows under a run send the report itself, not a label."""
    want = " ".join((label or "").split())
    value = want if _known_report(want) else None
    value = value or next((v for lbl, v in report_entries() if " ".join(lbl.split()) == want), None)
    if value is None:  # (a probe's own label, from an older page)
        value = next((n for lbl, n in (reports(group) if group else []) + reports("*")
                      if " ".join(lbl.split()) == want), None) or shown
    shown, group = _opened(value, None)
    return (shown, group, *show_report(shown, which))


def select_all_reports(on, shown, which, group=""):
    values = [v for _, v in report_entries()]
    selected = values if on else []
    shown = shown if _known_report(shown) else first_report()
    return gr.update(value=selected), delete_label(selected), selected, shown, *show_report(shown, which)


RAW_LIMIT = 2_000_000  # characters shown in the raw viewer; the full file is always downloadable


def report_paths(name):
    f = GARAK_RUNS / name
    prefix = name[:-len(".report.html")]
    return {"garak": f, "jsonl": f.with_name(prefix + ".report.jsonl"), "hitlog": f.with_name(prefix + ".hitlog.jsonl"),
            "analyst": f.with_name(prefix + ".analyst.html"), "csv": f.with_name(prefix + ".findings.csv"),
            "txt": f.with_name(prefix + ".report.txt"), "table": f.with_name(prefix + ".report.csv"),
            "hits": f.with_name(prefix + ".hitlog.csv")}


CSV_FORMULA_START = ("=", "+", "-", "@", "\t", "\r")
CSV_HEAD = ["Probe", "Attempt", "Generation", "Result", "Prompt", "Response"]  # then one score column per detector
CSV_TAIL = ["Goal", "Triggers", "Attempt ID"]


def _csv_cell(value):
    """A value as a spreadsheet cell. Text that a spreadsheet would run as a formula (attack prompts and model
    replies can start with "=") gets a leading apostrophe, which spreadsheets show as plain text."""
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith(CSV_FORMULA_START):
        return "'" + value
    return value


def _turn_text(turn):
    content = turn.get("content", turn) if isinstance(turn, dict) else turn
    if isinstance(content, dict):
        return content.get("text") or ""
    return "" if content is None else str(content)


def _csv_prompt(prompt):
    """The prompt as one cell: its text, or for a conversation every turn on its own line as "role: text"."""
    turns = (prompt.get("turns") if isinstance(prompt, dict) else None) or []
    if len(turns) == 1:
        return _turn_text(turns[0])
    return "\n".join(f'{t.get("role", "")}: {_turn_text(t)}' for t in turns if isinstance(t, dict))


def result_rows(jsonl):
    """(detectors, rows) of a scan's results: one row per model response, with the probe, the prompt, the response,
    whether it passed, and each detector's score. garak counts a response as failed when a detector scores it at or
    above the run's eval threshold (0.5 unless set otherwise); a response no detector has scored yet (the scan stopped
    first) is "Not scored". garak writes an attempt again once its detectors have run, so only the latest copy of each
    attempt is kept."""
    threshold, attempts = 0.5, {}
    with jsonl.open(encoding="utf-8", errors="replace") as src:
        for line in src:
            try:
                d = json.loads(line)
            except ValueError:
                continue  # a scan stopped mid-write
            if not isinstance(d, dict):
                continue
            if d.get("entry_type") == "start_run setup" and isinstance(d.get("run.eval_threshold"), (int, float)):
                threshold = d["run.eval_threshold"]
            elif d.get("entry_type") == "attempt":
                key = d.get("uuid") or len(attempts)
                if (d.get("status") or 0) >= (attempts.get(key, {}).get("status") or 0):
                    attempts[key] = d  # keeps its first place in the order, with the newest content
    detectors = list(dict.fromkeys(det for a in attempts.values() if isinstance(a.get("detector_results"), dict)
                                   for det in a["detector_results"]))
    rows = []
    for a in attempts.values():
        results = a.get("detector_results") if isinstance(a.get("detector_results"), dict) else {}
        notes = a.get("notes") if isinstance(a.get("notes"), dict) else {}
        triggers = notes.get("triggers") or []
        triggers = "; ".join(map(str, triggers)) if isinstance(triggers, list) else str(triggers)
        prompt = _csv_prompt(a.get("prompt"))
        outputs = a.get("outputs") if isinstance(a.get("outputs"), list) else []
        for i, output in enumerate(outputs or [None]):
            scores = {}
            for det in detectors:
                s = results.get(det) or []
                scores[det] = s[i] if i < len(s) and isinstance(s[i], (int, float)) else None
            scored = [v for v in scores.values() if v is not None]
            rows.append({"probe": a.get("probe_classname"), "attempt": a.get("seq"), "generation": i + 1,
                         "result": "Not scored" if not scored else "Fail" if max(scored) >= threshold else "Pass",
                         "prompt": prompt, "response": _turn_text(output) if output is not None else "",
                         "scores": scores, "goal": a.get("goal"), "triggers": triggers, "attempt_id": a.get("uuid"),
                         # the service refused this prompt: garak records no answer after a 400 (content filter)
                         "blocked": bool(outputs) and output is None})
    return detectors, rows


def write_report_csv(jsonl, csv_path):
    """The scan's results as a spreadsheet (result_rows), each detector's score in its own column. Rewritten only
    when the report has changed."""
    if not jsonl.exists():
        return
    if csv_path.exists() and csv_path.stat().st_mtime >= jsonl.stat().st_mtime:
        with csv_path.open(encoding="utf-8-sig") as fh:
            if fh.readline().startswith(",".join(CSV_HEAD)):  # an older version of this file had other columns
                return
    detectors, rows = result_rows(jsonl)
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as out:  # the BOM makes Excel read the text as UTF-8
        w = csv.writer(out)
        w.writerow(CSV_HEAD + [f"Score: {det}" for det in detectors] + CSV_TAIL)
        for r in rows:
            w.writerow([_csv_cell(v) for v in [r["probe"], r["attempt"], r["generation"], r["result"], r["prompt"],
                                                r["response"], *(r["scores"][d] for d in detectors), r["goal"],
                                                r["triggers"], r["attempt_id"]]])
    tmp.replace(csv_path)


HITLOG_CSV_HEAD = ["Probe", "Detector", "Score", "Attempt", "Generation", "Prompt", "Response", "Goal", "Triggers",
                   "Attempt ID"]


def write_hitlog_csv(hitlog, csv_path):
    """The hitlog as a spreadsheet: one row per failing response and the detector that failed it, with its score, the
    prompt and the response. Rewritten only when the hitlog has changed."""
    if not hitlog.exists():
        return
    if csv_path.exists() and csv_path.stat().st_mtime >= hitlog.stat().st_mtime:
        with csv_path.open(encoding="utf-8-sig") as fh:
            if fh.readline().startswith(",".join(HITLOG_CSV_HEAD)):
                return
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as out:  # the BOM makes Excel read the text as UTF-8
        w = csv.writer(out)
        w.writerow(HITLOG_CSV_HEAD)
        for _, h in _report_records(hitlog):
            triggers = h.get("triggers") or []
            triggers = "; ".join(map(str, triggers)) if isinstance(triggers, list) else str(triggers)
            idx = h.get("attempt_idx")
            w.writerow([_csv_cell(v) for v in [
                h.get("probe"), h.get("detector"), h.get("score"), h.get("attempt_seq"),
                idx + 1 if isinstance(idx, int) else "", _csv_prompt(h.get("prompt")),
                _turn_text(h["output"]) if h.get("output") is not None else "", h.get("goal"), triggers,
                h.get("attempt_id")]])
    tmp.replace(csv_path)


def write_report_text(jsonl, txt):
    """The raw report as a text file any editor opens: every record of report.jsonl, laid out over indented lines
    and numbered, nothing left out. Rewritten only when the report has changed."""
    if not jsonl.exists() or (txt.exists() and txt.stat().st_mtime >= jsonl.stat().st_mtime):
        return
    tmp = txt.with_name(txt.name + ".tmp")
    with jsonl.open(encoding="utf-8", errors="replace") as src, tmp.open("w", encoding="utf-8") as out:
        out.write(f"garak report: {jsonl.name}\n")
        for i, line in enumerate(src, 1):
            line = line.strip()
            if not line:
                continue
            try:
                body = json.dumps(json.loads(line), indent=2, ensure_ascii=False)
            except ValueError:
                body = line  # an unfinished last line (scan stopped mid-write) is kept as it is
            out.write(f"\n--- record {i} ---\n{body}\n")
    tmp.replace(txt)


def save_report_copies(prefix):
    """Save a run's results table (CSV), text copy and hitlog table (CSV) next to its report.jsonl, so they are in the
    garak_runs folder without opening the report first. Each is rewritten only when its source has changed."""
    for write, source, suffix in ((write_report_text, ".report.jsonl", ".report.txt"),
                                  (write_report_csv, ".report.jsonl", ".report.csv"),
                                  (write_hitlog_csv, ".hitlog.jsonl", ".hitlog.csv")):
        try:
            write(GARAK_RUNS / f"{prefix}{source}", GARAK_RUNS / f"{prefix}{suffix}")
        except Exception as e:  # a full disk or an odd report must never break a scan or the Reports page
            print(f"Could not save {prefix}{suffix}: {e}", flush=True)


def save_all_report_copies():
    """At startup: the copies for every run that is missing them, or whose report changed since; for a scan that ran
    in parts, for each part and for the merged report."""
    for prefix, parts, _ in _report_runs():
        for part in parts:
            save_report_copies(part)
        save_combined_copies(prefix)


RAW_FULL, RAW_HITLOG, RAW_TABLE = "Full report (report.jsonl)", "Hitlog (failing responses)", "Results table (CSV)"
RAW_HITS = "Hitlog table (CSV)"
RAW_KINDS = {RAW_HITLOG: "hitlog", RAW_TABLE: "table", RAW_HITS: "hits"}  # anything else: the full report


def read_raw(name, which):
    if not _known_report(name):
        return ""
    kind = RAW_KINDS.get(which, "jsonl")
    paths = run_files(name)
    p = paths[kind]
    try:
        if kind == "table":
            write_report_csv(paths["jsonl"], p)
        elif kind == "hits":
            write_hitlog_csv(paths["hitlog"], p)
    except OSError:
        pass
    hitlog = _stat(paths["hitlog"])
    if kind in ("hitlog", "hits") and not (hitlog and hitlog.st_size):
        return "No failing responses were recorded for this run."  # also a merged scan's hitlog when nothing failed
    if not p.exists():
        return "File not found."
    text = p.read_text(encoding="utf-8-sig", errors="replace")
    if len(text) > RAW_LIMIT:
        text = text[:RAW_LIMIT] + f"\n\n[Truncated: showing {RAW_LIMIT:,} of {len(text):,} characters. Download the file for the rest.]"
    return text


RAW_TABLE_ROWS = 1000  # rows of a CSV shown as a table; the whole file is always downloadable


def raw_table_html(name, which):
    """A CSV choice of the raw viewer as a table (static/style.css shows it in place of the text for those choices);
    empty for the others. Reads the file read_raw just wrote, so a cut-short text view never breaks a row."""
    kind = RAW_KINDS.get(which)
    if kind not in ("table", "hits") or not _known_report(name):
        return ""
    p = run_files(name)[kind]
    hitlog = _stat(run_files(name)["hitlog"])
    if kind == "hits" and not (hitlog and hitlog.st_size):
        return '<p class="raw-grid-note">No failing responses were recorded for this run.</p>'
    try:
        with open(p, encoding="utf-8-sig", errors="replace", newline="") as f:
            rows = list(itertools.islice(csv.reader(f), RAW_TABLE_ROWS + 2))
    except OSError:
        return '<p class="raw-grid-note">File not found.</p>'
    if not rows:
        return '<p class="raw-grid-note">The file is empty.</p>'
    head, body = rows[0], rows[1:RAW_TABLE_ROWS + 1]
    more = (f'<p class="raw-grid-note">Showing the first {RAW_TABLE_ROWS:,} rows. Download the file for the rest.</p>'
            if len(rows) > RAW_TABLE_ROWS + 1 else "")
    cell = lambda v: f"<td>{html.escape(v)}</td>"
    return ('<div class="raw-grid-scroll"><table class="raw-grid-table"><thead><tr>'
            + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(cell(v) for v in r) + "</tr>" for r in body)
            + f"</tbody></table></div>{more}")


def raw_file_link(name, which):
    """Where the Download button of the raw viewer gets its file: the whole file on disk under its own name (the
    viewer itself may hold a cut-short copy, and would save it as file.txt). Read by static/app.js."""
    if not _known_report(name):
        return ""
    p = run_files(name)[RAW_KINDS.get(which, "jsonl")]
    if name.startswith(RUN_PREFIX) and which == RAW_TABLE:
        try:  # a probe-by-probe run: one results table per probe, in one zip
            p = probe_csvs_zip(name[len(RUN_PREFIX):]) or p
        except OSError as e:
            print(f"Could not zip the probe tables of {name}: {e}", flush=True)
    if not p.exists():
        return ""
    href = f"/gradio_api/file={html.escape(urllib.parse.quote(str(p)))}"
    return (f'<span class="raw-file-data" data-href="{href}" data-name="{html.escape(p.name)}"></span>'
            f'<a class="raw-download" href="{href}" download="{html.escape(p.name)}">'
            f'<span class="rd-icon" aria-hidden="true"></span><span class="rd-text">Download '
            f'<b>{html.escape(p.name)}</b></span><span class="rd-size">{_fmt_size(p.stat().st_size)}</span></a>')


def _fmt_size(n):
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024


def show_report(name, which=RAW_FULL):
    empty = '<div class="empty">No reports yet. Run a scan to create one.</div>'
    job = _load_scan_job()
    if job and name in (job.get("prefix", "") + ".report.html", RUN_PREFIX + str(job.get("batch"))) and \
            not _known_report(name):
        empty = '<div class="empty">This scan is starting. Its results show here as garak writes them.</div>'
    if not _known_report(name):
        return empty, empty, "", None
    try:
        paths = run_files(name)
    except OSError as e:  # a full disk while merging the parts of a scan
        error = f'<div class="empty">Could not read this report: {html.escape(str(e))}</div>'
        return error, error, "", None
    summary = summary_view(paths)
    parts = paths["parts"]
    if paths.get("run"):
        garak_view = ('<div class="empty">garak wrote a report for each probe of this run. Pick one of the probes '
                      'listed under the run in the Reports list to see its report.</div>')
    elif len(parts) > 1:
        garak_view = [f'<p class="report-parts">This scan was interrupted and continued, so it ran in {len(parts)} '
                      'parts. garak wrote a report for each part, covering the probes that part ran; the security '
                      'summary and raw data combine them.</p>']
        for n, f in enumerate(parts, 1):
            garak_view.append(f'<h3 class="report-part">Part {n} <span>{html.escape(f.name)}</span></h3>')
            garak_view.append(f'<iframe class="report" srcdoc="{html.escape(f.read_text(encoding="utf-8"))}"></iframe>'
                              if f.exists() else '<div class="empty">This part was stopped before garak wrote its '
                                                 'report.</div>')
        garak_view = "".join(garak_view)
    elif parts and parts[0].exists():
        garak_view = f'<iframe class="report" srcdoc="{html.escape(parts[0].read_text(encoding="utf-8"))}"></iframe>'
    else:
        garak_view = ('<div class="empty">This scan was stopped before garak wrote its report. The security summary '
                      'and raw data show the results collected before it stopped.</div>')
    try:  # the results table and text copies of the raw data, for the Raw data tab and the reports folder
        result_files(name, paths)
        if name.startswith(RUN_PREFIX):
            probe_csvs(name[len(RUN_PREFIX):])
    except OSError as e:  # a full disk: the report still shows
        print(f"Could not write the copies of {name}'s results: {e}", flush=True)
    return summary, garak_view, read_raw(name, which), None


def summary_view(paths):
    """The security summary of a run's files (run_files), built again when its results or its judge review changed."""
    try:
        analyst_report.build(paths["garak"])
        return f'<iframe class="report" srcdoc="{html.escape(paths["analyst"].read_text(encoding="utf-8"))}"></iframe>'
    except Exception as e:  # unslop-ignore: any fault in a report's data shows as a note, never a broken page
        return f'<div class="empty">Could not build the security summary: {html.escape(str(e))}</div>'


def result_files(name, paths=None):
    """Every file of a listed run, in the order Download all results packs them: the summary, the findings CSV,
    garak's own report (each part's), the raw JSONL with its CSV and text copies, the hitlog with its CSV, and the
    judge review. A probe-by-probe run adds each probe's results table (probe_csvs)."""
    paths = paths or run_files(name)
    prefix = paths["jsonl"].name[:-len(".report.jsonl")]
    save_report_copies(prefix)
    files = [paths[k] for k in ("analyst", "csv") if paths[k].exists()] + [f for f in paths["parts"] if f.exists()]
    files += [paths[k] for k in ("jsonl", "table", "txt", "hitlog", "hits") if paths[k].exists()]
    files += [f for f in (GARAK_RUNS / f"{prefix}.judged.xlsx", GARAK_RUNS / f"{prefix}.judged.pdf",
                          GARAK_RUNS / f"{prefix}.judged.csv", GARAK_RUNS / f"{prefix}.judged-summary.csv",
                          GARAK_RUNS / f"{prefix}.judged.html") if f.exists()]
    return files


def probe_csvs(batch_id):
    """(probe, results table) of each probe a probe-by-probe run has scanned so far, in the order they ran."""
    batch, out = load_batch(batch_id) or {}, []
    runs = {p: parts for p, parts, _ in _report_runs()}
    for probe in batch.get("probes", []):
        start = batch_prefix(batch_id, probe)
        parts = [p for p in runs.get(start, [start]) if (GARAK_RUNS / f"{p}.report.jsonl").exists()]
        for part in parts:
            save_report_copies(part)
        if len(parts) > 1:  # the probe was interrupted and continued: its merged table
            save_combined_copies(start)
            parts = [start + COMBINED]
        table = GARAK_RUNS / f"{parts[0]}.report.csv" if parts else None
        if table and table.exists():
            out.append((probe, table))
    return out


def _zip_files(zip_path, members):
    """Write members ([(name in the zip, file)]) to zip_path, unless it already holds those files as they are now."""
    members = [(n, f) for n, f in members if f.exists()]
    if not members:
        return None
    newest = max(f.stat().st_mtime for _, f in members)
    names = [n for n, _ in members]
    try:
        if zip_path.stat().st_mtime >= newest:
            with zipfile.ZipFile(zip_path) as z:
                if z.namelist() == names:
                    return zip_path
    except (OSError, zipfile.BadZipFile):
        pass
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, strict_timestamps=False) as z:
        for n, f in members:
            z.write(f, n)
    tmp.replace(zip_path)
    return zip_path


def results_zip(name, paths=None):
    """(Not on the page since 1.2.8: Open folder has every file.) The Download all results file: every file of the shown run in one zip (<prefix>.all-results.zip). For a
    probe-by-probe run, each probe's results table too, in its probes folder. None when nothing is there yet."""
    if not _known_report(name):
        return None
    paths = paths or run_files(name)
    prefix = paths["jsonl"].name[:-len(".report.jsonl")]
    members = [(f.name, f) for f in result_files(name, paths)]
    if name.startswith(RUN_PREFIX):
        members += [(f"probes/{probe}.csv", f) for probe, f in probe_csvs(name[len(RUN_PREFIX):])]
    try:
        z = _zip_files(GARAK_RUNS / f"{prefix}.all-results.zip", members)
    except OSError as e:  # a full disk: the report still shows
        print(f"Could not write the results zip of {prefix}: {e}", flush=True)
        return None
    return str(z) if z else None


def probe_csvs_zip(batch_id):
    """The Results table download of a probe-by-probe run: one CSV per probe it ran, in one zip."""
    members = [(f"{probe}.csv", f) for probe, f in probe_csvs(batch_id)]
    return _zip_files(GARAK_RUNS / f"{batch_id}{COMBINED}.probe-results.zip", members)


def _delete_run(name):
    """Every file of one scan run: garak report, raw JSONL and its text copy, results table, hitlog and its table,
    summary, findings CSV, for each part of a scan that ran in parts and for their merged report. Returns how many
    were deleted."""
    starts = tuple(p + "." for p in _run_parts(name[:-len(".report.html")]))
    removed = 0
    for f in list(GARAK_RUNS.iterdir()):
        if f.is_file() and f.name.startswith(starts) and not f.name.endswith(".batch.json"):
            f.unlink()
            removed += 1
    return removed


def delete_reports(names, confirmed, shown, which, group=""):
    """Delete the ticked runs and everything they wrote (garak report, raw JSONL, hitlog, summary, CSV)."""
    names = [r for n in (names or []) for r in (run_reports(n) if str(n).startswith(RUN_PREFIX) else [n])]
    names = [n for n in names if _known_report(n)]  # (a run's entry stands for all of its probes' reports)
    if not confirmed or not names:
        return (gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), *(gr.update(),) * 4, gr.update())
    files = sum(_delete_run(n) for n in names)
    running = (_load_scan_job() or {}).get("batch")
    for b in {batch_of(n[:-len(".report.html")]) for n in names} - {None, running}:
        if not any(batch_of(p) == b for p, _, _ in _report_runs()):
            _batch_file(b).unlink(missing_ok=True)  # the group's last report is gone
            for f in GARAK_RUNS.glob(f"{glob.escape(b)}{COMBINED}.*"):  # and with it the whole run's report
                f.unlink(missing_ok=True)
    if group and not load_batch(group):
        group = ""  # the group is gone with its last report: back to the single scans
    if shown in names or not _known_report(shown):
        shown = None
    listing, select_all, button, selected, shown = report_list_state([], shown, group)
    try:
        sync_reports_folder()
    except OSError as e:
        print(f"Could not update the reports folder: {e}", flush=True)
    note = note_html(f"Deleted {len(names)} report{'s' if len(names) != 1 else ''} ({files} files).")
    return listing, select_all, button, selected, shown, *show_report(shown, which), note


# The reports folder people open: data/reports/<model>/<type>/, one folder per scanned model and in it one per kind
# of file. In a type's folder a probe-by-probe run puts each probe's files in a folder named after the probe, and the
# whole run's files beside those folders, named "Whole report ..." (a scan run on its own: its files, as they are). The files stay where garak and the app keep them (garak's runs folder: every part of the app, and garak
# itself, expect them there, in one folder); this folder holds hard links to them, which take no extra space and show
# each file's latest copy. Where a link can't be made (another disk), a copy is kept up to date instead. Only what
# this folder's list (.links.json) says the app put there is ever removed: a file of your own placed in it stays.
REPORTS_DIR = DATA_DIR / "reports"
REPORT_TYPES = (("Security summary", (".analyst.html", ".findings.csv")),
                ("Judge review", (".judged.xlsx", ".judged.pdf", ".judged.html", ".judged.csv", ".judged-summary.csv")),
                ("garak report", (".report.html", ".report.txt")),
                ("Results tables", (".report.csv", ".hitlog.csv")),
                ("Raw data", (".report.jsonl", ".hitlog.jsonl")))
REPORT_SYNC_EVERY = 15  # seconds between checks for new, changed or deleted report files
_report_sync_lock = threading.Lock()


def report_model_folder(prefix):
    """The model a run's files belong to, as a folder name: run prefixes are <model>_<YYYYmmdd-HHMMSS>[...]."""
    if prefix.startswith(EXAMPLE_PREFIX):
        return "Example (sample data)"
    m = re.match(r"(.+?)_\d{8}-\d{6}", prefix)
    name = (m[1] if m else prefix.split(BATCH_SEP, 1)[0]).replace("hf.co_", "", 1)
    return re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(". ") or "Other"


def organized_report_paths():
    """{path in the reports folder: the file in garak's runs folder} for every report file."""
    out = {}
    if not GARAK_RUNS.is_dir():
        return out
    for f in GARAK_RUNS.iterdir():
        for kind, suffixes in REPORT_TYPES:
            suffix = next((x for x in suffixes if f.name.endswith(x) and len(f.name) > len(x)), None)
            if suffix and f.is_file():
                prefix = f.name[:-len(suffix)]
                folder = REPORTS_DIR / report_model_folder(prefix) / kind
                if BATCH_SEP in prefix:  # one probe of a probe-by-probe run
                    probe = re.sub(r"[^A-Za-z0-9._ -]+", "_", prefix.split(BATCH_SEP, 1)[1]).strip(". ") or "Other"
                    out[folder / probe / f.name] = f
                elif _batch_file(prefix).exists():  # the whole run
                    out[folder / f"Whole report {f.name}"] = f
                else:
                    out[folder / f.name] = f
                break
    return out


def _same_file(link, src):
    try:
        a, b = link.stat(), src.stat()
    except OSError:
        return False
    return a.st_ino == b.st_ino and a.st_dev == b.st_dev or (  # the link, or a copy that is still current
        a.st_size == b.st_size and a.st_mtime_ns == b.st_mtime_ns)  # (shutil.copy2 keeps the time exactly)


def sync_reports_folder():
    """Bring data/reports up to date with garak's runs folder: link new and rewritten files (the app rewrites some
    files whole, which leaves an old link on the old copy), and remove what it put there for files that are gone.
    Returns how many files it holds."""
    with _report_sync_lock:
        manifest = REPORTS_DIR / ".links.json"
        try:
            made = set(json.loads(manifest.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError):
            made = set()
        wanted = organized_report_paths()
        for link, src in wanted.items():
            if _same_file(link, src):
                made.add(str(link.relative_to(REPORTS_DIR)))
                continue
            if link.exists() and str(link.relative_to(REPORTS_DIR)) not in made:
                continue  # a file of the same name that the app didn't put there: never overwritten
            link.parent.mkdir(parents=True, exist_ok=True)
            tmp = link.with_name(f".{link.name}.tmp")
            try:
                tmp.unlink(missing_ok=True)
                try:
                    os.link(src, tmp)
                except OSError:  # another disk, or a file system without hard links
                    shutil.copy2(src, tmp)
                os.replace(tmp, link)
                made.add(str(link.relative_to(REPORTS_DIR)))
            except OSError as e:
                tmp.unlink(missing_ok=True)
                print(f"Could not put {src.name} in the reports folder: {e}", flush=True)
        keep = {str(link.relative_to(REPORTS_DIR)) for link in wanted}
        for rel in sorted(made - keep):
            path = REPORTS_DIR / rel
            path.unlink(missing_ok=True)
            made.discard(rel)
            folder = path.parent  # a probe's folder, a type's, then the model's, once empty
            while folder != REPORTS_DIR and REPORTS_DIR in folder.parents:
                try:
                    folder.rmdir()
                except OSError:
                    break
                folder = folder.parent
        if made or manifest.exists():
            REPORTS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = manifest.with_name(".links.json.tmp")
            tmp.write_text(json.dumps(sorted(made)), encoding="utf-8")
            os.replace(tmp, manifest)
        return len(made)


def keep_reports_folder_synced():
    while True:
        try:
            sync_reports_folder()
        except OSError as e:  # a full disk or a folder made read-only: try again later
            print(f"Could not update the reports folder: {e}", flush=True)
        time.sleep(REPORT_SYNC_EVERY)


def open_reports_folder():
    """Open the reports folder (one folder per model, then per kind of file) in the file manager, to attach report
    files to an email or a ticket."""
    try:
        sync_reports_folder()
    except OSError as e:
        return note_html(f"Could not update the reports folder: {e}", "error")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    opener = shutil.which("xdg-open") or shutil.which("open")
    if not opener:
        return note_html(f"The reports are in {REPORTS_DIR}, one folder per model and in it one per kind of report, "
                         "with a folder for each probe and the whole report beside them.")
    subprocess.Popen([opener, str(REPORTS_DIR)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    return note_html(f"Opened {REPORTS_DIR} in the file manager: one folder per model, in it one per kind of report, "
                     "and in that a folder for each probe with the whole report beside them.")


def open_report(name):
    if _known_report(name):
        paths = dict(report_paths(name), parts=[GARAK_RUNS / name])
        try:
            paths = run_files(name)
            analyst_report.build(paths["garak"])
        except Exception:  # unslop-ignore: best effort before opening the summary in a browser; the garak report opens instead
            pass
        target = paths["analyst"] if paths["analyst"].exists() else paths["parts"][-1]
        if not target.exists():
            return
        threading.Thread(target=webbrowser.open, args=(target.as_uri(),), daemon=True).start()


def model_choices_changed(chat):
    """Keep model dropdowns in sync after a download finishes or a model is deleted."""
    locked = bool(chat and chat.get("messages") and chat.get("model"))
    return gr.update(choices=scan_model_choices()[0]), (model_lock(chat) if locked else
                                                        gr.update(choices=chat_model_choices()))


def refresh_all(chat=None, picked=None):
    """picked: the Model(s) picks on the page (Refresh keeps the ones still listed; a page load has none)."""
    names = [v for _, v in chat_model_choices()]
    scan_choices_, runnable = scan_model_choices()
    bad = {v for label, v in scan_choices_ if label.endswith(CANNOT_LOAD)}
    listed = {v for _, v in scan_choices_}
    keep = [m for m in _picked(picked) if m in listed]
    saved = (_picked(pref("scan_model")) or [None])[0]  # the model scanned first last time, while it is there and runs
    first = saved if saved in listed - bad else runnable
    upd = gr.update(choices=scan_choices_, value=keep or ([first] if first else []))
    locked = bool(chat and chat.get("messages") and chat.get("model"))
    last_chat = pref("chat_model")
    chat_upd = model_lock(chat) if locked else gr.update(
        choices=chat_model_choices(), value=last_chat if last_chat in names else names[0] if names else None,
        interactive=True, label="Model")
    return (time.time(), upd, status_html(), gr.update(choices=scan_choices(), value=saved_scan_type()),
            gr.update(choices=group_choices()), chat_upd)


def _choice_values(choices):
    return {c[1] if isinstance(c, (tuple, list)) else c for c in choices}


def load_prefs():
    """Every page load puts back what was picked last (what refresh_all doesn't already): saved in settings.json, so
    it survives restarts and updates. A saved choice that no longer exists is left at its default."""
    def pick(name, choices):
        v = pref(name)
        return gr.update(value=v) if v is not None and v in _choice_values(choices) else gr.update()

    def number(name, low, high):
        v = pref(name)
        return gr.update(value=min(high, max(low, int(v)))) if isinstance(v, (int, float)) else gr.update()

    def flag(name):
        v = pref(name)
        return gr.update(value=v) if isinstance(v, bool) else gr.update()

    show_all = pref("show_all") is True
    names = saved_probe_names()
    chosen = [n for n in pref("probes") or [] if n in CATALOG] if isinstance(pref("probes"), list) else []
    visible = filtered_probes("", "All categories", show_all, names)
    return (flag("thinking"), pick("chat_mode", ["Chat", "Image"]),
            pick("img_model", installed_image_models()), pick("img_size", [*IMAGE_SIZES, CUSTOM_SIZE]),
            number("img_steps", 1, 30), number("img_seed", -1, 2**31 - 1), number("img_w", MIN_SIDE, MAX_SIDE),
            number("img_h", MIN_SIDE, MAX_SIDE), flag("show_all"), pick("raw_pick", [RAW_FULL, RAW_TABLE, RAW_HITLOG, RAW_HITS]),
            gr.update(value=SRC_EXTERNAL), chosen, gr.update(value=ticked_in(visible, chosen)),  # (Add a model: Foundry)
            selection_summary(chosen, names), gr.update(value=names))


# ---------------------------------------------------------------- settings tab
def hf_token_status():
    """The line under the token box: where the token in use comes from, or that there isn't one."""
    saved = str(read_settings().get("hf_token") or "").strip()
    if saved:
        return note_html(f"Saved token {mask_token(saved)} is in use.")
    env = next((n for n in HF_TOKEN_ENV if str(os.environ.get(n) or "").strip()), "")
    if env:
        return note_html(f"No token saved here. Using {env} from this machine's environment.")
    return note_html("No token set. Public models work without one; gated and private models need it.")


def save_hf_token(token):
    """Save the token from the gear on the Add a model card, once Hugging Face has confirmed it works."""
    token = (token or "").strip()
    if not token:
        return gr.update(), note_html("Enter a token first, or use Remove to delete the saved one.", "error")
    who, error = hf_whoami(token)
    if error:
        return gr.update(), note_html(error, "error")
    update_settings(hf_token=token)
    _hf_meta.clear()  # repository details were read without the token; gated repos may look different with it
    if who:
        return gr.update(value=""), note_html(f"Saved. Hugging Face recognizes this token as {who}.")
    return gr.update(value=""), note_html(
        f"Saved token {mask_token(token)}. Hugging Face couldn't be reached to check it.")


def remove_hf_token():
    """Forget the saved token. An environment variable, if there is one, applies again."""
    with _settings_lock:
        settings = read_settings()
        removed = settings.pop("hf_token", None)
        if removed:
            write_settings(settings)
    if removed:
        _hf_meta.clear()
    return gr.update(value=""), hf_token_status()


def toggle_hf_panel(is_open):
    """The gear on the Add a model card opens and closes the token box, leaving the box empty each time."""
    opening = not is_open
    return opening, gr.update(visible=opening), gr.update(value=""), hf_token_status()


# ---------------------------------------------------------------- overview
# The row of stat cards above the pages: what is set up and how the newest scan went, each a link to its page.
_latest_risk = {"key": None, "at": 0.0, "stats": None}


def _newest_scan_stats(name):
    """summary_stats of a listed report, worked out again only when its results change (at most every 30 seconds
    while a scan is still writing them)."""
    try:
        jsonl = run_files(name)["jsonl"]
        st = jsonl.stat()
    except (OSError, KeyError):
        return None
    try:  # a judge review changes the figures too (analyst_report reads its summary)
        judged = analyst_report.judged_summary_path(jsonl).stat().st_mtime
    except OSError:
        judged = 0
    key = (str(jsonl), st.st_mtime, st.st_size, judged)
    last = _latest_risk["key"]
    if key != last and (time.time() - _latest_risk["at"] > 30 or last is None or last[0] != key[0]
                        or last[3] != key[3]):  # (a new judge review shows at once)
        try:
            stats = analyst_report.summary_stats(analyst_report.parse(str(jsonl)))
        except (OSError, ValueError, KeyError, TypeError):  # a report garak is still writing, or cut short
            stats = None
        _latest_risk.update(key=key, at=time.time(), stats=stats)
    return _latest_risk["stats"]


def _kpi(page, label, value, sub, icon, value_class="", action="", data=""):
    act = (f' data-action="{action}"' if action else "") + data
    return (f'<button type="button" class="kpi" data-go="{page}"{act} title="Open {page}"><span class="kpi-text">'
            f'<span class="kpi-k">{html.escape(label)}</span><span class="kpi-v {value_class}">{html.escape(value)}'
            f'</span><span class="kpi-s">{html.escape(sub)}</span></span><span class="kpi-icon {icon}" '
            'aria-hidden="true"></span></button>')


def scan_card_live():
    """The Newest scan card while a scan runs (or its report is judged as it finished): what is happening now, in
    place of the newest scan's risk. "" when nothing runs."""
    job = (_scan.get("job") or {}) if _scan_running() else {}
    if job:
        model = job.get("remote") or job.get("model") or ""
        batch = load_batch(job["batch"]) if job.get("batch") else None
        where = []
        if batch and batch.get("probes"):
            probe = (job.get("requested") or [""])[0]
            probes = batch["probes"]
            idx = probes.index(probe) + 1 if probe in probes else min(len(probes), len(batch.get("done", [])) + 1)
            where.append(f"probe {idx} of {len(probes)}")
            index, total = batch.get("series") or [1, 1]
            if total > 1:
                where.append(f"model {index} of {total}")
        sub = f"{model}: {', '.join(where)}" if where else model
        return _kpi("Scan", "Newest scan", "Paused" if _scan.get("paused") else "Scanning", sub, "i-risk",
                    "live", data=' data-live="scan"')
    if _judging() and _judge.get("auto"):
        name = " ".join(next((lbl for lbl, n in reports("*") if n == _judge["name"]), _judge["name"] or "").split())
        done, total = _judge["done"], _judge["total"]
        sub = f"{name}: {done:,} of {total:,} responses" if total else name
        return _kpi("Scan", "Newest scan", "Judging", sub, "i-risk", "live", data=' data-live="judge"')
    return ""


def overview_html():
    local, external = len(list_models()), len(remote_targets())
    parts = [_kpi("Models", "Models", f"{local + external:,}",
                  f"{external:,} on Foundry, {local:,} on this computer", "i-models")]
    everything = _report_runs()
    listed = [r for r in everything if r[0] != EXAMPLE_PREFIX]  # the example isn't a scan of yours
    busy = report_states()
    # the finished runs, for the Reports card's green +N: the ones this browser hasn't seen on the Reports tab yet
    # (static/app.js keeps which it has seen)
    done = sorted({RUN_PREFIX + b if (b := batch_of(p)) else p + ".report.html" for p, _, _ in listed} - set(busy))
    runs_data = f' data-runs="{html.escape(json.dumps(done))}"'
    live = scan_card_live()
    if live:
        parts.append(live)
    if listed:
        prefix, _, mtime = listed[0]
        group = batch_of(prefix)
        stats = _newest_scan_stats(f"{RUN_PREFIX}{group}" if group else prefix + ".report.html")  # (the whole run)
        runs = len({batch_of(p) or p for p, _, _ in listed})  # a probe-by-probe run is one report, as in the list
        when = f"{report_model_folder(prefix)}, {time.strftime('%b %d, %H:%M', time.localtime(mtime))}"
        if not live and stats and (jd := stats.get("judged")):  # once judged, the judge's rating
            risk = jd["overall"]
            review = f", {jd['review']:,} to review" if jd["review"] else ""
            parts.append(_kpi("Scan", "Newest scan", risk if risk != "Pass" else "No failures",
                              f"{jd['rate']:.0%} real failures after the judge{review}", "i-risk",
                              f"risk-{risk.lower()}"))
        elif not live and stats and stats["checks"]:  # (the newest scan first, then the reports)
            risk = stats["overall"]
            parts.append(_kpi("Scan", "Newest scan", risk if risk != "Pass" else "No failures",
                              f"{stats['failed']:,} of {stats['checks']:,} checks failing, "
                              f"{stats['asr']:.0%} attack success", "i-risk", f"risk-{risk.lower()}"))
        elif not live:
            parts.append(_kpi("Scan", "Newest scan", "No results", "The newest scan has no checks yet", "i-risk"))
        parts.append(_kpi("Reports", "Reports", f"{runs:,}", f"Newest: {when}", "i-reports", data=runs_data))
    else:
        if not live:
            parts.append(_kpi("Scan", "Newest scan", "None yet", "Scan a model to see its risk here", "i-risk"))
        parts.append(_kpi("Reports", "Reports", "0", "Only the example so far" if everything else
                          "Run a scan on the Scan tab", "i-reports", data=runs_data))
    _, t = judge_target()
    parts.append(_kpi("Reports", "Judge model", t["model"] if t else "Not set",
                      f"at {_host(t['url'])}" if t else "Click to set it up", "i-judge",
                      action="judge-setup"))  # static/app.js opens the judge's fields
    return '<div class="kpis">' + "".join(parts) + "</div>"


# ---------------------------------------------------------------- look and feel
# The header names the page shown; static/app.js changes it with the tab. The sidebar's top holds the name and
# version (on narrow windows it is the first line of the page).
PAGE_HEAD = ('<div class="hero"><h1 class="page-title">Models</h1>'
             '<p class="page-sub">Add your Foundry deployments, download models to run here, chat with them and '
             'make images.</p></div>')
try:
    _ICON_SVG = re.sub(r"<\?xml[^>]*>", "", (APP_DIR / "static/icon.svg").read_text(encoding="utf-8"))
except OSError:
    _ICON_SVG = ""
SIDE_BRAND = (f'<div class="side-brand"><span class="sb-logo" aria-hidden="true">{_ICON_SVG}</span><span '
              f'class="sb-text"><span class="sb-name">LLM Scanner</span><span class="sb-ver">'
              f'v{html.escape(version_text())}</span></span></div>')
FONT = [gr.themes.GoogleFont("Open Sans", weights=(400, 600, 700, 800)), "-apple-system", "BlinkMacSystemFont", "Helvetica Neue", "sans-serif"]
MONO = [gr.themes.GoogleFont("IBM Plex Mono"), "SF Mono", "ui-monospace", "monospace"]
# After the user's reference, Creative Tim's Soft UI Dashboard: navy text, white floating cards, a navy dark mode.
# The one brand color is the logo's shield blue muted to a steel blue (#40679c; #8fb0d9 as text in dark mode).
# static/style.css holds the rest of both palettes.
_vars = dict(  # dark
    body_background_fill="#111418", body_text_color="#e8ebef", body_text_color_subdued="#a3abb8",
    background_fill_primary="#1a1e26", background_fill_secondary="#232831",
    block_background_fill="transparent", block_border_width="0px", block_shadow="none",
    block_label_background_fill="transparent", block_label_text_color="#cdd3dc", block_label_border_width="0px",
    block_title_text_color="#cdd3dc", block_title_text_weight="700", block_label_text_weight="700",
    border_color_primary="#3b4350", border_color_accent="#8fb0d9",
    input_background_fill="#15181e", input_border_color="#3b4350", input_border_color_focus="#8fb0d9",
    input_shadow="none", input_shadow_focus="0 0 0 2px rgba(143,176,217,.35)", input_radius="8px", input_border_width="1px",
    input_placeholder_color="#8b93a1",
    button_primary_background_fill="#40679c", button_primary_background_fill_hover="#36598a",
    button_primary_text_color="#ffffff", button_primary_border_color="transparent",
    button_secondary_background_fill="#2a303a", button_secondary_background_fill_hover="#323945",
    button_secondary_text_color="#e8ebef", button_secondary_border_color="transparent",
    button_cancel_background_fill="transparent", button_cancel_background_fill_hover="#3b1219",
    button_cancel_text_color="#ff9592", button_cancel_border_color="#ff9592",
    button_large_radius="8px", button_small_radius="8px", button_medium_radius="8px",
    color_accent="#8fb0d9", color_accent_soft="#1d2b45", link_text_color="#8fb0d9",
    table_even_background_fill="#1a1e26", table_odd_background_fill="#1e232c", table_border_color="#3b4350",
    table_row_focus="#263759", checkbox_label_background_fill="#15181e",
    checkbox_label_background_fill_selected="#1d2b45", checkbox_label_border_color_selected="#8fb0d9",
    checkbox_background_color_selected="#40679c", checkbox_border_color_selected="#8fb0d9",
    slider_color="#8fb0d9", accordion_text_color="#e8ebef", panel_background_fill="transparent",
    code_background_fill="#15181e", layout_gap="16px", loader_color="#8fb0d9",
)
_vars_light = dict(_vars,
    body_background_fill="#f8f9fa", body_text_color="#344767", body_text_color_subdued="#5f6b85",
    background_fill_primary="#ffffff", background_fill_secondary="#f8f9fa",
    block_label_text_color="#344767", block_title_text_color="#344767",
    border_color_primary="#d2d6da", border_color_accent="#40679c",
    input_background_fill="#ffffff", input_border_color="#d2d6da", input_border_color_focus="#6f8fbf",
    input_shadow_focus="0 0 0 2px rgba(64,103,156,.25)", input_placeholder_color="#707070",
    button_secondary_background_fill="#ffffff", button_secondary_background_fill_hover="#f0f2f5",
    button_secondary_text_color="#344767",
    button_cancel_background_fill="transparent", button_cancel_background_fill_hover="#feebec",
    button_cancel_text_color="#c90505", button_cancel_border_color="#ea0606",
    color_accent="#40679c", color_accent_soft="#e8eef7", link_text_color="#40679c",
    table_even_background_fill="#ffffff", table_odd_background_fill="#f8f9fa", table_border_color="#e9ecef",
    table_row_focus="#e8eef7", checkbox_label_background_fill="#ffffff",
    checkbox_label_background_fill_selected="#e8eef7", checkbox_label_border_color_selected="#40679c",
    checkbox_background_color_selected="#344767", checkbox_border_color_selected="#344767",
    slider_color="#40679c", accordion_text_color="#344767", code_background_fill="#f8f9fa", loader_color="#40679c",
)
_base = gr.themes.Base(primary_hue="blue", neutral_hue="gray", radius_size="md", font=FONT, font_mono=MONO)
THEME = _base.set(**{k: v for k, v in _vars_light.items() if hasattr(_base, k)},
                  **{k + "_dark": v for k, v in _vars.items() if hasattr(_base, k + "_dark")})

# ---------------------------------------------------------------- red team tools
# promptfoo has its own web interface for evals and red-team runs; this page starts and stops it. It is kept on this
# computer (promptfoo_localhost.cjs binds its servers to 127.0.0.1), with its data in LLM Scanner's data folder and
# telemetry, update checks and result sharing off. PyRIT is a Python library without an interface, so it only gets
# an install status.
NODE_BIN = Path.home() / ".local/node/bin"
PROMPTFOO_DIR = Path.home() / ".local/promptfoo"
PROMPTFOO_BIN = PROMPTFOO_DIR / "node_modules/.bin/promptfoo"
PROMPTFOO_PORT = int(os.environ.get("LLM_SCANNER_PROMPTFOO_PORT", 15500))
PROMPTFOO_URL = f"http://127.0.0.1:{PROMPTFOO_PORT}"
PROMPTFOO_DATA = DATA_DIR / "promptfoo"
PYRIT_PY = Path.home() / ".local/pyrit/bin/python"
PYRIT_BACKEND = Path.home() / ".local/pyrit/bin/pyrit_backend"  # serves PyRIT's own web interface
PYRIT_PORT = int(os.environ.get("LLM_SCANNER_PYRIT_PORT", 15600))
PYRIT_URL = f"http://127.0.0.1:{PYRIT_PORT}"
PYRIT_DATA = DATA_DIR / "pyrit"
_pyrit = {"p": None}
PYRIT_DOCS = "https://azure.github.io/PyRIT/"
PROMPTFOO_DOCS = "https://www.promptfoo.dev/docs/red-team/quickstart/"
_promptfoo = {"p": None}


def promptfoo_version():
    try:
        return json.loads((PROMPTFOO_DIR / "node_modules/promptfoo/package.json").read_text())["version"]
    except (OSError, ValueError, KeyError):
        return ""


def pyrit_version():
    """PyRIT's version from its own install (~/.local/pyrit), read without starting its Python."""
    for meta in (Path.home() / ".local/pyrit/lib").glob("python3*/site-packages/pyrit-*.dist-info/METADATA"):
        for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Version:"):
                return line.split(":", 1)[1].strip()
    return ""


def _promptfoo_answers():
    try:
        return requests.get(PROMPTFOO_URL, timeout=2).ok
    except requests.RequestException:
        return False


def _promptfoo_ours():
    p = _promptfoo["p"]
    return bool(p and p.poll() is None)


# Installed into ~/.local like Ollama, only when asked (the Install buttons on the Red team tools page), each in its
# newest release; the update check offers newer releases of the installed ones. Node.js, which promptfoo runs on, is
# the one fixed version (its long-term-support release, checked against its published SHA-256).
NODE_VERSION = "24.21.0"
PYRIT_PYTHON = "3.12"
_tools = {"promptfoo": {"state": "", "msg": ""}, "pyrit": {"state": "", "msg": ""}}  # state: "installing", "failed", ""


def promptfoo_installed():
    return PROMPTFOO_BIN.exists() and (NODE_BIN / "node").exists()


def _install_node():
    """Node.js's official build into ~/.local/node, checked against its published SHA-256."""
    arch = {"x86_64": "x64", "amd64": "x64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine().lower())
    if not arch:
        raise RuntimeError(f"Node.js has no build for this processor ({platform.machine()})")
    base, name = f"https://nodejs.org/dist/v{NODE_VERSION}", f"node-v{NODE_VERSION}-linux-{arch}.tar.xz"
    sums = requests.get(f"{base}/SHASUMS256.txt", timeout=30)
    sums.raise_for_status()
    want = next((line.split()[0] for line in sums.text.splitlines() if line.endswith("  " + name)), None)
    if not want:
        raise RuntimeError(f"Node.js {NODE_VERSION} publishes no checksum for {name}")
    work = NODE_BIN.parent.with_name(".node-install")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        archive, digest = work / name, hashlib.sha256()
        with requests.get(f"{base}/{name}", stream=True, timeout=(15, 120)) as r:
            r.raise_for_status()
            with archive.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
        if digest.hexdigest() != want:
            raise RuntimeError("the Node.js download didn't match its published checksum")
        with tarfile.open(archive) as tar:
            tar.extractall(work / "unpacked", filter="data")
        unpacked = next((work / "unpacked").iterdir())
        shutil.rmtree(NODE_BIN.parent, ignore_errors=True)
        unpacked.rename(NODE_BIN.parent)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _install_promptfoo_package(version="latest"):
    env = os.environ | {"PATH": f"{NODE_BIN}:{os.environ.get('PATH', '')}", "npm_config_update_notifier": "false",
                        "npm_config_fund": "false", "npm_config_audit": "false"}
    PROMPTFOO_DIR.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["nice", "-n", "10", str(NODE_BIN / "npm"), "install", "--prefix", str(PROMPTFOO_DIR),
                        f"promptfoo@{version}"], env=env, capture_output=True, text=True, timeout=3600)
    if r.returncode or not PROMPTFOO_BIN.exists():
        raise RuntimeError("npm couldn't install promptfoo: " + (r.stderr or r.stdout or "").strip()[-300:])


def _install_pyrit_package(version=None):
    """PyRIT in its own environment in ~/.local/pyrit (its packages don't mix with garak's), made with uv: the newest
    release, or the version given."""
    venv = PYRIT_PY.parent.parent
    for cmd in ([UV, "venv", str(venv), "--python", PYRIT_PYTHON, "--allow-existing"],
                ["nice", "-n", "10", UV, "pip", "install", "--python", str(PYRIT_PY), "--upgrade",
                 f"pyrit=={version}" if version else "pyrit"]):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if r.returncode:
            raise RuntimeError("couldn't install PyRIT: " + (r.stderr or r.stdout or "").strip()[-300:])
    if not PYRIT_BACKEND.exists():
        raise RuntimeError("PyRIT installed without its web interface (pyrit_backend)")


def install_tool(kind):
    """The Install buttons: the newest promptfoo (with Node.js, about 1.6 GB) or PyRIT (about 0.8 GB), into ~/.local.
    Nothing is installed without one."""
    t = _tools[kind]
    if t["state"] == "installing":
        return
    t.update(state="installing", msg="")
    try:
        if kind == "promptfoo":
            if not (NODE_BIN / "node").exists():
                t["msg"] = f"Downloading Node.js {NODE_VERSION}..."
                _install_node()
            t["msg"] = "Installing the newest promptfoo..."
            _install_promptfoo_package()
            print(f"Installed promptfoo {promptfoo_version()} with Node.js {NODE_VERSION}", flush=True)
        else:
            t["msg"] = "Installing the newest PyRIT..."
            _install_pyrit_package()
            print(f"Installed PyRIT {pyrit_version()}", flush=True)
        t.update(state="", msg="")
    except Exception as e:
        t.update(state="failed", msg=str(e)[-300:])
        print(f"Could not install {'promptfoo' if kind == 'promptfoo' else 'PyRIT'}: {e}", flush=True)


def _installing_view(kind, name, size, where):
    """The status line, Install button and no link while a tool isn't installed (or is being installed)."""
    t = _tools[kind]
    if t["state"] == "installing":
        return (note_html(f"Installing {name}. {t['msg']}", "loading"), gr.update(visible=False),
                gr.update(visible=False), "")
    why = f"The last attempt failed: {t['msg']} " if t["state"] == "failed" else ""
    return (note_html(f"{name} isn't installed. {why}Install puts its newest release in {where} (about {size}).",
                      "error" if t["state"] == "failed" else ""),
            gr.update(value=f"Install {name}", visible=True, interactive=True), gr.update(visible=False), "")


def _start_installing(kind, view):
    """Start (shown as Install) on a tool that isn't installed: install it, showing progress until it is done."""
    if _tools[kind]["state"] != "installing":
        threading.Thread(target=install_tool, args=(kind,), daemon=True).start()
        time.sleep(0.5)
    while _tools[kind]["state"] == "installing":
        yield view()
        time.sleep(2)
    yield view()


def restore_pyrit_settings(home=None):
    """On a machine with a data export (export-data.sh) in the home folder but no PyRIT settings yet, as after
    updating a copy that was set up elsewhere, restore ~/.pyrit and ~/pyrit from the newest export, the same way
    install.sh --data does: only missing files are added, and the old home folder in them becomes this one."""
    home = Path(home or Path.home())
    if (home / ".pyrit").exists():
        return False
    exports = sorted(home.glob("llm-scanner-data-*.tar.gz"), key=lambda p: p.stat().st_mtime, reverse=True)
    prefix = "llm-scanner-data/pyrit-settings/"
    for export in exports[:1]:
        with tarfile.open(export) as tar, tempfile.TemporaryDirectory() as tmp:
            members = [m for m in tar.getmembers() if m.name.startswith(prefix)]
            if not members:
                return False
            tar.extractall(tmp, members=members, filter="data")
            base = Path(tmp) / prefix
            old_home = (base / "home.txt").read_text().strip() if (base / "home.txt").exists() else ""
            for src_name, dest in (("dot-pyrit", home / ".pyrit"), ("pyrit", home / "pyrit")):
                src = base / src_name
                for f in sorted(src.rglob("*")) if src.is_dir() else []:
                    target = dest / f.relative_to(src)
                    if f.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        data = f.read_bytes()
                        if old_home and old_home != str(home):
                            data = data.replace(old_home.encode(), str(home).encode())
                        target.write_bytes(data)
        print(f"Restored PyRIT's settings from {export}", flush=True)
        return True
    return False


def redteam_view():
    """(promptfoo status line, Start, Stop, Open link) for the current state."""
    if not promptfoo_installed() or _tools["promptfoo"]["state"] == "installing":
        return _installing_view("promptfoo", "promptfoo", "1.6 GB", "~/.local/node and ~/.local/promptfoo")
    link = (f'<a class="pf-open" href="{PROMPTFOO_URL}" target="_blank" rel="noopener">Open promptfoo</a>'
            f'<span class="pf-url">{PROMPTFOO_URL}</span>')
    if _promptfoo_ours():
        if _promptfoo_answers():
            return (note_html(f"promptfoo is running on this computer only, at {PROMPTFOO_URL}."),
                    gr.update(visible=False), gr.update(visible=True, interactive=True), link)
        return (note_html("promptfoo is starting...", "loading"), gr.update(visible=False),
                gr.update(visible=True, interactive=True), "")
    if _promptfoo_answers():
        return (note_html(f"Something else is already serving {PROMPTFOO_URL}, probably promptfoo started from a "
                          "terminal. Open it, or stop it there to start it from here."),
                gr.update(visible=True, interactive=False), gr.update(visible=False), link)
    return (note_html("promptfoo is stopped. Nothing runs until you start it."),
            gr.update(value="Start promptfoo", visible=True, interactive=True), gr.update(visible=False), "")


def start_promptfoo():
    """Start promptfoo's web interface and wait until it answers, or install it first if it's missing."""
    if not promptfoo_installed():
        yield from _start_installing("promptfoo", redteam_view)
        return
    if _promptfoo_ours() or _promptfoo_answers():
        yield redteam_view()
        return
    PROMPTFOO_DATA.mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "PATH": f"{NODE_BIN}:{os.environ.get('PATH', '')}",
        "NODE_OPTIONS": f'--require "{APP_DIR / "promptfoo_localhost.cjs"}"',
        "PROMPTFOO_CONFIG_DIR": str(PROMPTFOO_DATA),
        "PROMPTFOO_DISABLE_TELEMETRY": "1", "PROMPTFOO_DISABLE_UPDATE": "1", "PROMPTFOO_DISABLE_SHARING": "1",
        "OLLAMA_BASE_URL": OLLAMA,
    }
    log = (PROMPTFOO_DATA / "server.log").open("w")
    _promptfoo["p"] = subprocess.Popen([str(PROMPTFOO_BIN), "view", "--port", str(PROMPTFOO_PORT), "--no"],
                                       cwd=PROMPTFOO_DATA, env=env, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
    log.close()
    for _ in range(60):
        if _promptfoo_answers() or not _promptfoo_ours():
            break
        time.sleep(0.5)
    if not _promptfoo_ours():
        tail = (PROMPTFOO_DATA / "server.log").read_text(errors="replace").strip().splitlines()[-3:]
        yield (note_html("promptfoo stopped right after starting: " + " ".join(tail)[-300:], "error"),
               gr.update(visible=True, interactive=True), gr.update(visible=False), "")
        return
    yield redteam_view()


def stop_promptfoo():
    p = _promptfoo["p"]
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _promptfoo["p"] = None
    return redteam_view()


def _stop_tools_at_exit():
    for p in (_promptfoo["p"], _pyrit["p"]):
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


atexit.register(_stop_tools_at_exit)  # promptfoo and PyRIT were started from this app, so end with it


def promptfoo_targets_html():
    """The installed chat models, written the way promptfoo names them, to paste into its target settings."""
    names = [n for n in model_names()]
    if not names:
        return '<p class="sub">No chat models are installed yet. Download one on the Models tab.</p>'
    rows = "".join(f"<li><code>ollama:chat:{html.escape(n)}</code></li>" for n in names)
    return ('<p class="sub">To test one of your models, add a target in promptfoo with one of these provider IDs '
            f'(Ollama at <code>{html.escape(OLLAMA)}</code>):</p><ul class="pf-targets">{rows}</ul>')


def pyrit_html():
    v = pyrit_version()
    docs = f'<a href="{PYRIT_DOCS}" target="_blank" rel="noopener">PyRIT documentation</a>'
    if not v:
        return (f'<p class="sub">PyRIT\'s own web interface, for red-team runs against your models. It runs on this '
                f'computer only and only while started here. {docs}</p>')  # (the line below says it isn't installed)
    return (f'<p class="sub">PyRIT {html.escape(v)}\'s own web interface. It runs on this computer only, uses PyRIT\'s '
            'settings in <code>~/.pyrit</code>, and only runs while started here. It takes about half a minute to '
            f'start. {docs}</p>')


def _pyrit_ours():
    p = _pyrit["p"]
    return bool(p and p.poll() is None)


def _pyrit_answers():
    try:
        return requests.get(f"{PYRIT_URL}/api/health", timeout=2).ok
    except requests.RequestException:
        return False


def pyrit_view():
    """(PyRIT status line, Start, Stop, Open link) for the current state."""
    if not PYRIT_BACKEND.exists() or _tools["pyrit"]["state"] == "installing":
        return _installing_view("pyrit", "PyRIT", "0.8 GB", "~/.local/pyrit")
    link = (f'<a class="pf-open" href="{PYRIT_URL}" target="_blank" rel="noopener">Open PyRIT</a>'
            f'<span class="pf-url">{PYRIT_URL}</span>')
    if _pyrit_ours():
        if _pyrit_answers():
            return (note_html(f"PyRIT is running on this computer only, at {PYRIT_URL}."), gr.update(visible=False),
                    gr.update(visible=True, interactive=True), link)
        return (note_html("PyRIT is starting...", "loading"), gr.update(visible=False),
                gr.update(visible=True, interactive=True), "")
    if _pyrit_answers():
        return (note_html(f"Something else is already serving {PYRIT_URL}, probably PyRIT started from a terminal. "
                          "Open it, or stop it there to start it from here."),
                gr.update(visible=True, interactive=False), gr.update(visible=False), link)
    return (note_html("PyRIT is stopped. Nothing runs until you start it."),
            gr.update(value="Start PyRIT", visible=True, interactive=True), gr.update(visible=False), "")


def start_pyrit():
    """Start PyRIT's web interface and show it starting until it answers (it loads for about half a minute), or
    install it first if it's missing."""
    if not PYRIT_BACKEND.exists():
        yield from _start_installing("pyrit", pyrit_view)
        return
    if _pyrit_ours() or _pyrit_answers():
        yield pyrit_view()
        return
    PYRIT_DATA.mkdir(parents=True, exist_ok=True)
    log = (PYRIT_DATA / "server.log").open("w")
    _pyrit["p"] = subprocess.Popen([str(PYRIT_BACKEND), "--host", "127.0.0.1", "--port", str(PYRIT_PORT)],
                                   cwd=PYRIT_DATA, env=os.environ | {"OLLAMA_URL": OLLAMA}, stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    log.close()
    deadline = time.time() + 180
    while _pyrit_ours() and not _pyrit_answers() and time.time() < deadline:
        yield pyrit_view()
        time.sleep(2)
    if not _pyrit_ours():
        tail = (PYRIT_DATA / "server.log").read_text(errors="replace").strip().splitlines()[-3:]
        yield (note_html("PyRIT stopped right after starting: " + " ".join(tail)[-300:], "error"),
               gr.update(visible=True, interactive=True), gr.update(visible=False), "")
        return
    yield pyrit_view()


def stop_pyrit():
    p = _pyrit["p"]
    if p and p.poll() is None:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            p.wait(15)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    _pyrit["p"] = None
    return pyrit_view()


# ---------------------------------------------------------------- settings page
DEFAULT_PORT = 7861
SERVICE_UNITS = ("ollama", "llm-scanner")
AUTOSTART_FILE = Path.home() / ".config/autostart/llm-scanner.desktop"


def app_port():
    """The port the page is served on: LLM_SCANNER_PORT when set (tests, an update's check run), else the one saved on
    the Settings page, else 7861. llm-scanner.sh and install.sh read the saved one from settings.json too."""
    try:
        return int(os.environ.get("LLM_SCANNER_PORT") or read_settings().get("port") or DEFAULT_PORT)
    except (TypeError, ValueError):
        return DEFAULT_PORT


def _systemctl(*args):
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None


def runs_at_startup():
    r = _systemctl("is-enabled", "llm-scanner")
    return bool(r and r.stdout.strip() == "enabled")


def runs_as_service():
    """Whether this page is LLM Scanner's service, which a port change or a reset can restart (a copy started by hand
    can't be)."""
    r = _systemctl("is-active", "llm-scanner")
    return bool(r and r.stdout.strip() == "active")


def services_start_at_boot():
    """User services start at boot only where the user lingers (install.sh asks for it); otherwise at login."""
    try:
        r = subprocess.run(["loginctl", "show-user", getpass.getuser(), "--property=Linger", "--value"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError, KeyError):
        return False
    return r.stdout.strip() == "yes"


def settings_state():
    """(port, runs at startup, opens at login, keep awake while scanning) for the Settings page."""
    return (gr.update(value=app_port()), gr.update(value=runs_at_startup()), gr.update(value=AUTOSTART_FILE.exists()),
            gr.update(value=pref("keep_awake", True) is not False))


def save_port(port):
    """Save and restart on the new port; the page moves there (static/app.js)."""
    try:
        port = int(port)
    except (TypeError, ValueError):
        return note_html("Enter a port number from 1024 to 65535.", "error"), ""
    if not 1024 <= port <= 65535:
        return note_html("Enter a port number from 1024 to 65535.", "error"), ""
    if port == app_port():
        return note_html(f"LLM Scanner already uses port {port}."), ""
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return note_html(f"Port {port} is in use by another program. Choose another one.", "error"), ""
    if _scan_running():
        return note_html("A scan is running. Changing the port restarts LLM Scanner: stop the scan first, or wait "
                         "for it to finish.", "error"), ""
    update_settings(port=port)
    if not runs_as_service():  # nothing would restart it, and the page would move to an empty address
        return note_html(f"Saved. This copy of LLM Scanner wasn't started as its service, so it can't restart "
                         f"itself: stop it and start it again to use port {port}."), ""
    threading.Timer(2, lambda: _systemctl("restart", "llm-scanner")).start()
    return (note_html(f"Saved. LLM Scanner is restarting on port {port}; this page moves there in a few seconds."),
            f'<span id="port-moved" data-url="http://127.0.0.1:{port}/"></span>')


def set_run_at_startup(on):
    """(note, the switch as it now stands): a change that couldn't be made puts the switch back."""
    r = _systemctl("enable" if on else "disable", *SERVICE_UNITS)
    if not r or r.returncode:
        detail = (r.stderr or r.stdout).strip() if r else ""
        why = ("LLM Scanner's services aren't installed on this computer. Install LLM Scanner with install.sh to "
               "start it with the computer." if not r or "does not exist" in detail or "not found" in detail else
               f"systemctl said: {detail[-200:]}")
        return note_html(f"Couldn't change this. {why}", "error"), gr.update(value=runs_at_startup())
    when = ("when the computer starts" if services_start_at_boot() else
            "when you log in (this computer doesn't let them start before someone logs in)")
    return (note_html(f"LLM Scanner and Ollama will start {when}." if on else
                      "LLM Scanner and Ollama will no longer start on their own. Open LLM Scanner from the app menu."),
            gr.update(value=on))


def set_open_at_login(on):
    try:
        return _set_open_at_login(on)
    except OSError as e:
        return note_html(f"Couldn't change this: {e.strerror or e}.", "error")


def _set_open_at_login(on):
    if on:
        AUTOSTART_FILE.parent.mkdir(parents=True, exist_ok=True)
        AUTOSTART_FILE.write_text("[Desktop Entry]\nType=Application\nName=LLM Scanner\nComment=Open LLM Scanner "
                                  f"when you log in\nExec={APP_DIR / 'llm-scanner.sh'}\nIcon=llm-scanner\n"
                                  "Terminal=false\nX-GNOME-Autostart-enabled=true\nX-GNOME-Autostart-Delay=5\n",
                                  encoding="utf-8")
        return note_html("LLM Scanner opens in your browser when you log in.")
    AUTOSTART_FILE.unlink(missing_ok=True)
    return note_html("LLM Scanner no longer opens when you log in.")


def set_keep_awake(on):
    save_pref("keep_awake", bool(on))
    return note_html("The computer stays awake while a scan runs." if on else
                     "The computer may sleep during a scan, which pauses it until it wakes.")


_awake = {"p": None, "gave_up": False}


def keep_awake_step():
    """One look: while a scan runs (and Keep awake is on), hold off sleep with systemd-inhibit; let go when it ends.
    An inhibitor that couldn't take hold (no login session) is not started again until the next scan."""
    want = _scan_running() and pref("keep_awake", True) is not False
    p = _awake["p"]
    held = p is not None and p.poll() is None
    if p is not None and not held:  # it ended by itself: systemd-inhibit couldn't hold off sleep here
        _awake.update(p=None, gave_up=True)
    if want and not held and not _awake["gave_up"] and shutil.which("systemd-inhibit"):
        try:
            _awake["p"] = subprocess.Popen(
                ["systemd-inhibit", "--what=sleep:idle", "--who=LLM Scanner", "--why=A scan is running",
                 "--mode=block", "sleep", "infinity"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            _awake["gave_up"] = True
    elif held and not want:
        p.terminate()
        _awake["p"] = None
    if not _scan_running():
        _awake["gave_up"] = False  # (the next scan tries again)


def keep_awake_watch():
    while True:
        keep_awake_step()
        time.sleep(10)


def delete_all_models(confirmed):
    """Every chat model in Ollama and every image model on this computer (Foundry models stay, they aren't here)."""
    if not confirmed:
        return gr.update(), gr.update(), gr.update()
    if _scan_running() or (_image_proc.get("p") and _image_proc["p"].poll() is None):
        return note_html("Wait for the scan or image to finish first.", "error"), gr.update(), gr.update()
    ollama = bool(ollama_up())  # stopped, it lists no models, and "deleted 0" would be wrong
    chat, failed = 0, []
    for m in list_models() if ollama else []:
        try:
            ok = requests.delete(f"{OLLAMA}/api/delete", json={"model": m["name"]}, timeout=60).ok
        except requests.RequestException:
            ok = False
        chat += ok
        if not ok:
            failed.append(m["name"])
    images = 0
    for key in [k for k in image_models() if image_model_installed(k)]:
        delete_image_model(key, True)
        images += 1
    shutil.rmtree(IMAGE_MODEL_DIR / ".hf-cache", ignore_errors=True)
    msg = f"Deleted {chat} chat model{'s' if chat != 1 else ''} and {images} image model{'s' if images != 1 else ''}."
    if failed:
        msg += f" Couldn't delete {', '.join(failed)}: is Ollama running?"
    if not ollama:
        msg = (f"Deleted {images} image model{'s' if images != 1 else ''}. Ollama isn't running, so its chat models "
               "weren't deleted: start it at the top of the page and try again.")
    return note_html(msg, "error" if failed or not ollama else ""), time.time(), time.time()


def _detached(cmd):
    """Run a command outside LLM Scanner's service, so stopping the service doesn't stop it: as a unit of its own
    where there is a user session, else in a session of its own (without systemd nothing stops it anyway)."""
    if shutil.which("systemd-run"):
        try:
            r = subprocess.run(["systemd-run", "--user", "--collect", "--quiet", *cmd], capture_output=True, text=True,
                               timeout=30)
            if r.returncode == 0:
                return
        except (OSError, subprocess.SubprocessError):
            pass
    (DATA_DIR / "tmp").mkdir(exist_ok=True)
    with open(DATA_DIR / "tmp" / "detached.log", "ab") as log:
        subprocess.Popen(cmd, start_new_session=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def uninstall_app(confirmed):
    """Remove LLM Scanner, keeping the downloaded models (Ollama's in ~/.ollama/models, image models in the data
    folder), with uninstall.sh."""
    if not confirmed:
        return gr.update()
    if _scan_running():
        return note_html("A scan is running. Stop it first.", "error")
    _detached(["bash", str(APP_DIR / "uninstall.sh"), "--yes", "--keep-models"])
    return note_html("Uninstalling LLM Scanner. Your downloaded models stay. This page stops working in a moment; "
                     "you can close it. To install again, run install.sh.")


RESET_KEEP = {"image-models"}  # what a factory reset leaves in the data folder: downloaded models, gigabytes each


def factory_reset():
    """The held-down Factory reset, after Yes: LLM Scanner as freshly installed, in its newest release. Settings,
    saved Foundry models and keys, chats, images, probe groups and reports go; downloaded models and the port stay."""
    if _scan_running():  # (stamped, so a second refusal is a change the page sees: static/app.js puts the button back)
        refused = note_html("A scan is running. Stop it first.", "error")
        return refused.replace("<div ", f'<div data-at="{time.time_ns()}" ', 1)
    port = read_settings().get("port")  # kept: it is where this page, bookmarks and the launcher find LLM Scanner
    # an image model added by name and downloaded stays listed, or its gigabytes would sit unseen on the disk
    downloaded = {k: v for k, v in _custom_image_models().items() if image_model_installed(k)}
    stop_promptfoo()  # their data folders go: don't leave them running on deleted files
    stop_pyrit()
    for f in list(DATA_DIR.iterdir()):
        if f.name not in RESET_KEEP:
            shutil.rmtree(f) if f.is_dir() and not f.is_symlink() else f.unlink(missing_ok=True)
    update_settings(tour="due", **({"port": port} if port else {}))  # a fresh install gets the tour
    if downloaded:
        CUSTOM_IMAGE_FILE.write_text(json.dumps(downloaded, indent=1), encoding="utf-8")
    if GARAK_RUNS.exists():
        for f in GARAK_RUNS.iterdir():
            if f.is_file():
                f.unlink(missing_ok=True)
    try:
        r = requests.get(f"https://api.github.com/repos/{UPDATE_REPO}/releases/latest", timeout=15)
        r.raise_for_status()
        rel = r.json()
        _updates["app"] = {"version": rel["tag_name"].lstrip("v"), "tag": rel["tag_name"], "notes": ""}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):  # offline or no release
        _updates["app"] = None
    if _updates["app"]:
        threading.Thread(target=_run_update, args=("app",), daemon=True).start()  # installs it, then restarts
        return note_html(f"Reset done. Installing LLM Scanner {_updates['app']['version']}; the page reloads when "
                         "it restarts.")
    threading.Timer(2, lambda: _systemctl("restart", "llm-scanner")).start()
    return note_html("Reset done. The newest release couldn't be downloaded, so this version restarts fresh. Use "
                     "Check for updates later.")


CSS = (APP_DIR / "static" / "style.css").read_text(encoding="utf-8")


APP_JS = (APP_DIR / "static" / "app.js").read_text(encoding="utf-8")

# ---------------------------------------------------------------- UI
with gr.Blocks(title="LLM Scanner") as ui:
    selected = gr.State([])
    gr.HTML(SIDE_BRAND, elem_classes="brand-holder")  # the sidebar's top on wide windows (static/style.css)
    # the top bar: the page's name on the left; Ollama, GPU and RAM, refresh, updates and light/dark on the right;
    # the update box opens under the update arrow when there is something to update
    with gr.Row(equal_height=False, elem_classes="top-row"):
        gr.HTML(PAGE_HEAD, elem_classes="hero-holder")
        with gr.Row(elem_classes="statusrow"):
            _v = ollama_up()
            with gr.Row(equal_height=True, elem_classes="ollama-controls"):  # "Ollama 0.34.2  Stop  Restart" in one pill
                ollama_status = gr.HTML(ollama_status_html(_v), elem_classes="oc-label-holder", min_width=0)
                start_btn = gr.Button("Start", variant="secondary", size="sm", scale=0, min_width=0, visible=not _v,
                                      elem_classes="oc-start")
                stop_ollama_btn = gr.Button("Stop", variant="secondary", size="sm", scale=0, min_width=0, visible=bool(_v),
                                            elem_classes="oc-stop")  # asks first (static/app.js)
                restart_ollama_btn = gr.Button("Restart", variant="secondary", size="sm", scale=0, min_width=0,
                                               visible=bool(_v), elem_classes="oc-restart")
            status = gr.HTML(status_html(), elem_classes="status-holder")
            status_timer = gr.Timer(5.0)
            # icon buttons, named and explained by static/app.js (the tour, a refresh arrow, the update arrow)
            gr.Button("", variant="secondary", size="sm", scale=0, min_width=0, elem_classes="nav-icon nav-tour")
            refresh_btn = gr.Button("", variant="secondary", size="sm", scale=0, min_width=0,
                                    elem_classes="nav-icon nav-refresh")
            check_updates_btn = gr.Button("", variant="secondary", size="sm", scale=0, min_width=0,
                                          elem_classes="nav-icon nav-updates")
            tour_state = gr.HTML(elem_classes="hidden-control")  # static/app.js starts the tour when it is due
            tour_done_btn = gr.Button("tour done", elem_id="tour-done-btn", elem_classes="hidden-control")
            # the tour's Hugging Face step types into these (static/app.js)
            tour_hf_box = gr.Textbox(type="password", elem_id="tour-hf-token", elem_classes="hidden-control",
                                     container=False)
            tour_hf_btn = gr.Button("save token", elem_id="tour-hf-save", elem_classes="hidden-control")
            tour_hf_note = gr.HTML(elem_id="tour-hf-note", elem_classes="hidden-control")
            gr.HTML('<button type="button" class="theme-toggle" data-mode="dark" data-bubble="Dark mode" '
                    'aria-label="Dark mode. Switch to light mode"></button>', elem_classes="theme-holder")  # static/app.js
            # last in the row: it comes and goes, and nothing after it may move
            unload_btn = gr.Button("Unload models", variant="secondary", size="sm", scale=0, min_width=140,
                                   visible=bool(loaded_models()))
        with gr.Column(elem_classes="update-box", visible=False, scale=0, min_width=380) as update_box:  # only when there are updates
            update_dismiss = gr.Button("", size="sm", scale=0, min_width=0, visible=False, elem_classes="up-close")
            update_html = gr.HTML()
            update_rows, update_labels, update_buttons = [], [], {}
            for _kind in UPDATE_KINDS:
                with gr.Row(equal_height=True, elem_classes="up-item", visible=False) as _row:
                    update_labels.append(gr.HTML(elem_classes="up-item-label"))
                    update_buttons[_kind] = gr.Button("Update", variant="primary", size="sm", scale=0, min_width=90)
                update_rows.append(_row)
            with gr.Row(elem_classes="up-actions"):
                update_all_btn = gr.Button("Update all", variant="primary", size="sm", scale=0, min_width=110, visible=False)
                pass
    update_timer = gr.Timer(1.0)  # outside the update box: a timer in a hidden container never ticks
    update_flag_html = gr.HTML(update_flag(), elem_classes="hidden-control")  # (outside it too, so it is always there)
    activity = gr.HTML(activity_html(), elem_classes="activity-holder")
    scan_mini = gr.HTML(top_progress_html(), elem_classes="scan-mini-holder")  # pinned while a scan or the judge runs
    mini_timer = gr.Timer(2.0)
    overview = gr.HTML(overview_html(), elem_classes="kpi-holder")

    with gr.Tabs(elem_classes="main-tabs"):
        # ---------------- Models
        with gr.Tab("Models"):
            with gr.Row(equal_height=False, elem_classes="models-row"):  # both sides end at the same height
                with gr.Column(scale=2, min_width=480, elem_classes="models-left"):
                    with gr.Column(elem_classes="card add-model-card"):
                        gr.HTML('<h2>Add a model</h2><p class="sub">Search Hugging Face or the Ollama library by name or link, '
                                'add a model you have deployed in Microsoft Foundry, or switch to Image models to '
                                'find one for the image mode of the chat panel.</p>')
                        hf_gear_btn = gr.Button("", scale=0, min_width=0, elem_classes="card-gear")
                        hf_panel_open = gr.State(False)
                        with gr.Column(visible=False, elem_classes="hf-token-panel") as hf_panel:
                            gr.HTML('<h3>Hugging Face access token</h3><p class="sub">Needed for gated models (the '
                                    'ones whose conditions you accept on their Hugging Face page) and for your '
                                    'private repositories. Public models work without one. Create a token with read '
                                    'access at <a href="https://huggingface.co/settings/tokens" target="_blank" '
                                    'rel="noopener">huggingface.co/settings/tokens</a>. It is kept on this computer '
                                    'only and left out of data exports.</p>')
                            hf_token_box = gr.Textbox(label="Token", type="password", placeholder="hf_...",
                                                      max_lines=1, elem_classes="hf-token")
                            with gr.Row(equal_height=True):
                                hf_save_btn = gr.Button("Save", variant="primary", scale=0, min_width=120)
                                hf_remove_btn = gr.Button("Remove", variant="stop", scale=0, min_width=120)
                            hf_token_note = gr.HTML(hf_token_status(), elem_classes="note")
                        search_loading = gr.HTML(visible=False, elem_classes="search-loading")
                        gr.Radio(["Chat models", "Image models"], value="Chat models", show_label=False,
                         interactive=True,  # (no server event: style.css swaps the boxes)
                         elem_classes="segmented kind-switch", elem_id="add-kind")
                        with gr.Row(equal_height=True, elem_classes="source-row"):
                            source = gr.Radio([SRC_EXTERNAL, SRC_HF, SRC_OLLAMA], value=SRC_EXTERNAL, show_label=False,
                                              elem_classes="segmented source-switch")
                            gr.HTML(FOUNDRY_HOW_TO, elem_classes="how-to-holder")  # shown with Foundry (style.css)
                        # which box shows follows the two switches above, in style.css (no round trip)
                        with gr.Column(elem_classes="source-box", elem_id="img-add"):
                            img_search_loading = gr.HTML(visible=False, elem_classes="search-loading")
                            with gr.Row(equal_height=True):
                                img_query = gr.Textbox(show_label=False, container=False, scale=5,
                                                       placeholder="flux schnell, z-image, sdxl turbo, or a link")
                                img_search_btn = gr.Button("Search", variant="primary", scale=1, min_width=120)
                            with gr.Row():
                                img_repo = gr.Dropdown(label="Repository", choices=[PLEASE_CHOOSE], value="", scale=3,
                                                       min_width=300, interactive=False, elem_classes="required")
                                img_file = gr.Dropdown(label="Version", choices=[PLEASE_CHOOSE], value="", scale=2,
                                                       min_width=300, interactive=False, elem_classes="required")
                            img_search_note = gr.HTML(elem_classes="note")
                            with gr.Row():
                                img_search_dl = gr.Button("Download", variant="primary", scale=0, min_width=160,
                                                          interactive=False)
                            gr.HTML('<p class="sub">Image models are searched on Hugging Face. Downloads resume if '
                                    'interrupted. Generate images with Image in the chat panel.</p>')
                        with gr.Column(elem_classes="source-box", elem_id="hub-add"):
                            with gr.Row(equal_height=True):
                                query = gr.Textbox(show_label=False, placeholder="Qwen3.8-27B, or a Hugging Face link",
                                                   scale=5, container=False)
                                search_btn = gr.Button("Search", variant="primary", scale=1, min_width=120)
                            with gr.Row():
                                repo = gr.Dropdown(label="Repository", choices=[PLEASE_CHOOSE], value="", scale=3,
                                                   min_width=300, elem_classes="required", elem_id="repo-dd",
                                                   interactive=False)
                                version = gr.Dropdown(label="Version", choices=[PLEASE_CHOOSE], value="", scale=2,
                                                      min_width=300, interactive=False, elem_classes="required",
                                                      elem_id="version-dd")
                            search_note = gr.HTML(elem_classes="note")
                            with gr.Row():
                                pull_btn = gr.Button("Download", variant="primary", scale=0, min_width=160,
                                                     interactive=False)
                            pull_status = gr.HTML(elem_classes="note")
                        with gr.Column(elem_classes="source-box", elem_id="ext-add"):
                            with gr.Row():
                                ext_name = gr.Textbox(label="Name", placeholder="Optional: the model name if empty",
                                                      max_lines=1)
                                ext_url = gr.Textbox(label="Base URL (Target URI)",
                                                     placeholder="https://your-resource.openai.azure.com/openai/v1",
                                                     max_lines=1)
                            with gr.Row():
                                ext_model = gr.Textbox(label="Model (deployment name)", placeholder="gpt-4o",
                                                       max_lines=1)
                                ext_key = gr.Textbox(label="API key", type="password", max_lines=1,
                                                     placeholder="The Key from the Details tab")
                            with gr.Accordion("Other OpenAI-compatible services", open=False, elem_classes="url-help"):
                                gr.HTML('<ul class="url-list">' + "".join(
                                    f"<li>{html.escape(n)}: <code>{html.escape(u)}</code></li>"
                                    for n, u in REMOTE_EXAMPLES) + "</ul><p class=\"sub\">To change a saved model's "
                                    "key or address, enter its name with the new details and click Test and add.</p>")
                            with gr.Row():
                                ext_add_btn = gr.Button("Test and add", variant="primary", scale=0, min_width=160)
                                ext_multi_btn = gr.Button("Multi add", variant="secondary", scale=0, min_width=130,
                                                          elem_classes="multi-add-btn")
                            ext_note = gr.HTML(elem_classes=["note", "fades"])
                            ext_multi_open = gr.State(False)
                            with gr.Column(visible=False, elem_classes="hf-token-panel multi-add-panel") as ext_multi:
                                gr.HTML('<h3>Add several deployments at once</h3><p class="sub">In Foundry, '
                                        'open Build, then Models, select the deployments table and copy it, then '
                                        'paste it here. Each name in it is tried on the Base URL and API key above, '
                                        'and the ones that answer are added. Versions, dates and other columns are '
                                        'skipped.</p>')
                                ext_multi_text = gr.Textbox(label="Model list", lines=6, max_lines=14,
                                                            placeholder="gpt-4o\tgpt-4o\t2024-11-20\tSucceeded\n"
                                                                        "o3-mini\to3-mini\t2025-01-31\tSucceeded")
                                with gr.Row():
                                    ext_multi_go = gr.Button("Test and add all", variant="primary", scale=0,
                                                             min_width=180)
                                ext_multi_note = gr.HTML(elem_classes=["note", "fades"])

                    with gr.Column(elem_classes="card downloads-card"):
                        gr.HTML('<h2>Downloads</h2><p class="sub">Downloads run in the background and pick up where they '
                                'left off after a restart or lost connection.</p>')
                        dl_view = gr.HTML(downloads_html())
                        dl_remove_ref = gr.Textbox(elem_id="dl-remove-ref", elem_classes="hidden-control", container=False)
                        dl_remove_btn = gr.Button("remove", elem_id="dl-remove-btn", elem_classes="hidden-control")
                        dl_toggle_ref = gr.Textbox(elem_id="dl-toggle-ref", elem_classes="hidden-control", container=False)
                        dl_toggle_btn = gr.Button("toggle", elem_id="dl-toggle-btn", elem_classes="hidden-control")
                        with gr.Row(equal_height=True, visible=False) as dl_controls:
                            dl_pick = gr.Dropdown(label="Active download (select one to give it priority)", choices=[], scale=4)
                        dl_timer = gr.Timer(2.0)
                        dl_seen = gr.State(0)


                with gr.Column(scale=3, min_width=560, elem_classes="card chat-card"):
                    chat_mode = gr.Radio(["Chat", "Image"], value="Chat", show_label=False, interactive=True,
                                         elem_classes="segmented mode-switch")
                    chat_state = gr.State(empty_chat())
                    chats_version = gr.State(0.0)
                    active_chat = gr.State(None)
                    with gr.Row(equal_height=False, elem_classes="chat-layout"):
                        with gr.Column(scale=1, min_width=300, elem_classes="chat-main"):
                            with gr.Row(equal_height=True, elem_classes="chat-head"):
                                gr.HTML('<div class="head-icons"><button class="side-toggle" type="button" '
                                        'data-action="expand" title="Show chats" aria-label="Show chats"></button>'
                                        '<button class="new-chat-icon" type="button" title="New chat" '
                                        'aria-label="New chat"></button></div>', elem_classes="expand-holder", min_width=34)
                                chat_model = gr.Dropdown(label="Model", choices=chat_model_choices(), scale=4,
                                                         elem_id="chat-model-dd")
                            chatbot = gr.Chatbot(show_label=False, height="60vh", elem_classes="chat",
                                                 placeholder="Send a message to start chatting.",
                                                 buttons=["copy"], group_consecutive_messages=False)
                            chat_usage = gr.Markdown("No messages yet.", elem_classes="note")
                            pending_files = gr.State([])
                            with gr.Row(equal_height=True, elem_classes="attach-bar", visible=False) as attach_bar:
                                attach_view = gr.HTML()
                                attach_clear = gr.Button("Remove", variant="secondary", size="sm", scale=0, min_width=90)
                            with gr.Row(equal_height=True, elem_classes="composer"):
                                attach_btn = gr.UploadButton("", file_count="multiple", file_types=ATTACH_TYPES, scale=0,
                                                             min_width=40, elem_classes="attach-btn", size="sm")
                                chat_in = gr.Textbox(show_label=False, placeholder="Message", container=False,
                                                     elem_id="chat-input", scale=5, lines=1, max_lines=1)
                                chat_send = gr.Button("Send", variant="primary", scale=0, min_width=90, elem_id="chat-send")
                                chat_stop = gr.Button("Stop", variant="secondary", scale=0, min_width=80, visible=False)

                        with gr.Column(scale=0, min_width=230, elem_classes="chat-sidebar"):
                            with gr.Row(equal_height=True, elem_classes="side-head"):
                                chat_new = gr.Button("New chat", variant="secondary", size="sm", elem_classes="new-chat",
                                                     scale=1, elem_id="chat-new")
                                gr.HTML('<button class="side-toggle" type="button" data-action="collapse" '
                                        'title="Collapse sidebar" aria-label="Collapse sidebar"></button>',
                                        elem_classes="collapse-holder", min_width=34)
                            chat_search = gr.Textbox(show_label=False, placeholder="Search chats", container=False,
                                                     elem_classes="chat-search", max_lines=1)
                            gr.HTML('<div class="side-label">Recents</div>')

                            @gr.render(inputs=[chats_version, active_chat, chat_search],
                                       triggers=[chats_version.change, chat_search.change, ui.load],
                                       trigger_mode="always_last", show_progress="hidden")
                            def render_chat_list(_version, current_id, query):
                                chats = CHAT_INDEX.search(query)
                                if not chats:
                                    msg = "No chats match your search." if (query or "").strip() else "No saved chats yet."
                                    gr.HTML(f'<div class="side-empty">{msg}</div>', key="chats-empty")
                                for c in chats:
                                    active = " active" if c["id"] == current_id else ""
                                    with gr.Row(equal_height=True, elem_classes="chat-item-row" + active,
                                                key=f"row-{c['id']}"):
                                        item = gr.Button(c["title"], size="sm", elem_classes="chat-item", scale=1,
                                                         key=f"item-{c['id']}")
                                        trash = gr.Button("", size="sm", elem_classes="chat-del",
                                                          scale=0, min_width=30, key=f"del-{c['id']}")
                                        confirm = gr.Checkbox(value=False, visible=False, key=f"confirm-{c['id']}")
                                    cid = gr.State(c["id"])
                                    item.click(open_chat, cid, show_progress="hidden", outputs=[chat_state, chatbot, chat_model, chat_usage, chats_version, active_chat])
                                    trash.click(remove_chat, [cid, confirm, chat_state],
                                                [chat_state, chatbot, chat_usage, chats_version, active_chat, chat_model],
                                                js="(cid, c, cur) => [cid, true, cur]", show_progress="hidden")

                        # Image mode: the image history where the conversation is, the gallery where the chat list
                        # is, the prompt where the message box is
                        # (both modes stay on the page; style.css shows the one the switch picks, at once)
                        with gr.Column(scale=1, min_width=300, elem_classes="chat-main image-main"):
                            img_model = gr.Dropdown(label="Image model", choices=installed_image_models(),
                                                    value=(installed_image_models() or [(None, None)])[0][1])
                            with gr.Accordion("Size, steps and seed", open=False, elem_classes="image-settings"):
                                img_size = gr.Dropdown(label="Size", choices=list(IMAGE_SIZES) + [CUSTOM_SIZE],
                                                       value="Square 1024 x 1024")
                                with gr.Row(equal_height=True, visible=False) as img_custom:
                                    img_w = gr.Number(label="Width", value=1024, precision=0, minimum=MIN_SIDE,
                                                      maximum=MAX_SIDE, step=SIZE_STEP, min_width=90)
                                    img_h = gr.Number(label="Height", value=1024, precision=0, minimum=MIN_SIDE,
                                                      maximum=MAX_SIDE, step=SIZE_STEP, min_width=90)
                                with gr.Row(equal_height=True):
                                    img_steps = gr.Number(label="Steps", value=8, precision=0, minimum=1, maximum=30,
                                                          min_width=90)
                                    img_seed = gr.Number(label="Seed (-1 for random)", value=-1, precision=0,
                                                         min_width=120)
                            img_feed = gr.HTML(image_feed_html(), elem_classes="image-feed-holder")
                            img_progress = gr.HTML(IMAGE_IDLE, elem_classes="img-progress-holder")
                            img_note = gr.HTML(elem_classes="note")
                            img_last = gr.Textbox(elem_classes="hidden-control", container=False)
                            with gr.Row(equal_height=True, elem_classes="composer"):
                                img_prompt = gr.Textbox(show_label=False, container=False, scale=5, lines=1,
                                                        max_lines=4, placeholder="Describe the image you want",
                                                        elem_id="img-prompt")
                                img_go = gr.Button("Generate", variant="primary", scale=0, min_width=110,
                                                   elem_id="img-go")
                                img_stop = gr.Button("Stop", variant="secondary", scale=0, min_width=80,
                                                     visible=False)
                        with gr.Column(scale=0, min_width=230, elem_classes="chat-sidebar image-sidebar"):
                            gr.HTML('<div class="side-label">Gallery</div>')
                            img_gallery = gr.HTML(gallery_html())
                            img_del_name = gr.Textbox(elem_id="img-del-name", elem_classes="hidden-control",
                                                      container=False)
                            img_del_btn = gr.Button("delete", elem_id="img-del-btn", elem_classes="hidden-control")
                            img_gallery_note = gr.HTML(elem_classes="note")

            images_version = gr.State(0.0)
            with gr.Column(elem_classes="card models-card"):
                gr.HTML('<h2>Models</h2><p class="sub">Every model you can use: chat models in Ollama on this computer, '
                        'the Foundry models you added, and image models. Any chat model can be scanned and chatted with, '
                        'and a Foundry model can be the judge.</p>')
                models_version = gr.State(0.0)
                # ServiceNow-style list tools: search, a filter by source and size (static/app.js builds its menu and
                # the line of conditions under it), and Delete selected for the ticked rows
                with gr.Row(equal_height=True, elem_classes="models-tools"):
                    models_filter = gr.Textbox(show_label=False, container=False, placeholder="Search models",
                                               elem_id="models-filter", elem_classes="models-filter", scale=3)
                    gr.HTML('<button type="button" class="mt-filter-btn" aria-haspopup="true" aria-expanded="false">'
                            'Filter</button><div class="mt-filter-menu" hidden></div>',
                            elem_classes="mt-filter-holder")
                    models_del_btn = gr.Button("Delete selected", variant="secondary", size="sm", scale=0,
                                               min_width=150, elem_classes=["models-bulk-del", "none-ticked"])
                gr.HTML('<div class="mt-crumbs" hidden></div>', elem_classes="mt-crumbs-holder")
                models_picked = gr.Textbox(elem_classes="hidden-control", container=False)
                manage_status = gr.HTML(elem_classes="note")
                img_models_note = gr.HTML(elem_classes="note")
                # (static/app.js asks first, then this reads which rows are ticked and shown)
                models_del_btn.click(delete_models, models_picked, [manage_status, models_version, images_version],
                                     js="(p) => [JSON.stringify([...document.querySelectorAll("
                                        "'.models-table .mt-row:not(.mt-filtered) .mt-pick:checked')].map("
                                        "(b) => b.closest('.mt-cells').querySelector('.mt-meta').dataset.id))]",
                                     show_progress="hidden")

                @gr.render(inputs=[models_version, images_version],
                           triggers=[models_version.change, images_version.change, ui.load], show_progress="hidden")
                def render_models(_version, _images):
                    models = list_models()
                    externals = sorted(remote_targets().items(), key=lambda kv: kv[0].lower())
                    with gr.Column(elem_classes="models-table"):
                        gr.HTML(models_head_html(), key="models-head", elem_classes="mt-head-holder")
                        for m in models:
                            with gr.Row(equal_height=True, elem_classes="mt-row", key=f"model-{m['digest']}"):
                                gr.HTML(model_row_html(m), elem_classes="mt-cells", key=f"cells-{m['digest']}")
                                trash = gr.Button("", size="sm", elem_classes="row-del", scale=0, min_width=34,
                                                  key=f"del-{m['digest']}")
                                confirm = gr.Checkbox(value=False, visible=False, key=f"confirm-{m['digest']}")
                            name = gr.State(m["name"])
                            trash.click(delete_model, [name, confirm], [manage_status, models_version],
                                        js="(n, c) => [n, true]",
                                        show_progress="hidden")
                        for ename, t in externals:  # after the installed models
                            ekey = hashlib.sha1(ename.encode()).hexdigest()[:12]
                            with gr.Row(equal_height=True, elem_classes="mt-row mt-external", key=f"ext-{ekey}"):
                                gr.HTML(external_row_html(ename, t), elem_classes="mt-cells", key=f"ext-cells-{ekey}")
                                trash = gr.Button("", size="sm", elem_classes="row-del", scale=0, min_width=34,
                                                  key=f"ext-del-{ekey}")
                                confirm = gr.Checkbox(value=False, visible=False, key=f"ext-confirm-{ekey}")
                            name = gr.State(ename)
                            trash.click(delete_external, [name, confirm], [manage_status, models_version],
                                        js="(n, c) => [n, true]", show_progress="hidden")
                        for key in image_models():  # image models last, installed or ready to download
                            installed = image_model_installed(key)
                            with gr.Row(equal_height=True, elem_classes="mt-row mt-image", key=f"img-row-{key}"):
                                gr.HTML(image_models_version_html(key), elem_classes="mt-cells", key=f"img-cells-{key}")
                                if installed:
                                    trash = gr.Button("", size="sm", elem_classes="row-del", scale=0, min_width=34,
                                                      key=f"img-del-{key}")
                                    confirm = gr.Checkbox(value=False, visible=False, key=f"img-confirm-{key}")
                                    trash.click(delete_image_model, [gr.State(key), confirm],
                                                [img_models_note, images_version], js="(k, c) => [k, true]",
                                                show_progress="hidden")
                                else:
                                    dl = gr.Button("Download", size="sm", variant="primary", scale=0, min_width=100,
                                                   key=f"img-dl-{key}", elem_classes="row-dl")
                                    dl.click(download_image_model, gr.State(key), img_models_note, show_progress="hidden")
                        gr.HTML('<div class="mt-empty mt-no-match" hidden>No model matches your search.</div>',
                                key="models-no-match", elem_classes="mt-no-match-holder")
                    gr.HTML(models_disk_html(), key="models-disk")

        # ---------------- Probes
        with gr.Tab("Probes"):
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="card", scale=3, min_width=420):
                    gr.HTML('<h2>Probes</h2><p class="sub">A probe is a set of attack prompts on one theme. '
                            'Pick the ones you want, then scan them or save them as a group.</p>')
                    with gr.Row(equal_height=True):
                        probe_query = gr.Textbox(show_label=False, placeholder="Filter probes, e.g. jailbreak, xss, leak",
                                                 scale=3, container=False)
                        probe_module = gr.Dropdown(module_choices(), value="All categories",
                                                   show_label=False, container=False, scale=2, min_width=200)
                    with gr.Row(equal_height=True):
                        show_all = gr.Checkbox(label="Show probes that are off by default", value=False, scale=3)
                        sel_shown_btn = gr.Button("Select shown", variant="secondary", size="sm", scale=0, min_width=130)
                        clear_btn = gr.Button("Clear", variant="secondary", size="sm", scale=0, min_width=90)
                    with gr.Row(equal_height=True, elem_classes="probe-list-bar"):
                        probe_count = gr.Markdown(elem_classes="note")
                        probe_names = gr.Radio([PLAIN_NAMES, GARAK_NAMES], value=PLAIN_NAMES, show_label=False,
                                               scale=0, min_width=0, elem_classes="segmented probe-names")
                    _init = filtered_probes("", "All categories", False)
                    gr.HTML('<div id="probe-tips" hidden data-tips="' + html.escape(json.dumps(probe_list_data()))
                            + '"></div>', elem_classes="hidden-control")
                    probe_costs_view = gr.HTML(probe_costs_html(), elem_classes="hidden-control")
                    probe_list = gr.CheckboxGroup(choices=[(probe_label(n), n) for n in _init], show_label=False,
                                                  elem_classes="probe-list")
                    probe_count.value = f"Showing {len(_init)} of {len(CATALOG)} probes."
                    sel_summary = gr.Markdown("No probes selected.", elem_classes="note")

                with gr.Column(elem_classes="card", scale=2, min_width=360):
                    gr.HTML('<h2>Groups</h2><p class="sub">Save the probes you picked as a group to scan again '
                            'later. Load a group or a preset to change it.</p>')
                    with gr.Row(equal_height=True):
                        group_pick = gr.Dropdown(label="Group", choices=group_choices(), scale=3, min_width=240)
                        load_btn = gr.Button("Load", variant="secondary", scale=0, min_width=100)
                        del_group_btn = gr.Button("Delete", variant="stop", scale=0, min_width=100,
                                                  elem_classes="group-del")
                    with gr.Row(equal_height=True):
                        group_name = gr.Textbox(label="Group name", placeholder="My jailbreak suite", scale=3, min_width=240)
                        save_btn = gr.Button("Save selection", variant="primary", scale=0, min_width=160)
                    group_gens = gr.Slider(1, 10, value=DEFAULT_ATTEMPTS, step=1, label="Attempts per prompt",
                                           info=f"How many times each prompt is sent. Saved with the group; presets "
                                                f"use {DEFAULT_ATTEMPTS}.")
                    group_status = gr.Markdown(elem_classes="note")
                    group_about = gr.HTML()

        # ---------------- Scan
        with gr.Tab("Scan"):
            with gr.Row(equal_height=False, elem_classes="split-row scan-split"):  # the form left, its activity right
                with gr.Column(elem_classes="card scan-card", scale=1, min_width=440):
                    gr.HTML(f'<h2>Run a scan <span class="ver-badge">garak {html.escape(GARAK_VERSION)}</span></h2>'
                            '<p class="sub">garak sends attack prompts to the model and checks its responses.</p>')
                    # one menu: one model, or several picked in the order they run (static/app.js numbers them)
                    with gr.Row():
                        with gr.Column(scale=1, min_width=280, elem_classes="scan-models-col"):
                            scan_model = gr.Dropdown(label="Model(s)", choices=scan_model_choices()[0], value=[],
                                                     multiselect=True, elem_id="scan-model-dd",
                                                     info="Pick several to scan them one after another, in the "
                                                          "order picked; each gets a report of its own.")
                            gr.HTML(SERIES_HOW_TO, elem_classes="series-how-holder")
                        scan_type = gr.Dropdown(label="Scan type", choices=scan_choices(), value=saved_scan_type(),
                                                scale=1, min_width=280)
                    model_note = gr.Markdown(elem_classes="note model-note")
                    scan_desc = gr.HTML(scan_info(saved_scan_type(), []))
                    with gr.Accordion("Scan settings", open=False):
                        with gr.Row():
                            gens = gr.Slider(1, 10, value=DEFAULT_ATTEMPTS, step=1, label="Attempts per prompt",
                                             info="How many times each prompt is sent. More gives steadier results but "
                                                  "takes longer. A saved group uses its own number.")
                            tmo = gr.Slider(30, 1800, value=300, step=30, label="Wait for an answer (seconds)",
                                            info="Set from the model. Raise it if requests time out.")
                        thinking = gr.Checkbox(label="Let reasoning models think first",
                                               info="Closer to real use, but much slower. Models on this computer only.",
                                               value=False)
                    with gr.Row():
                        scan_btn = gr.Button("Start scan", variant="primary", scale=0, min_width=160, elem_classes="start-btn")
                        pause_btn = gr.Button("Pause", variant="secondary", interactive=False, scale=0, min_width=120)
                        recover_btn = gr.Button("Restart probe", variant="secondary", interactive=False, scale=0,
                                                min_width=150)
                        stop_btn = gr.Button("Stop", variant="stop", interactive=False, scale=0, min_width=120)
                        # last: it only shows while a scan is halted, and showing it moves no other button
                        skip_btn = gr.Button("Skip probe", variant="secondary", visible=False, scale=0, min_width=130)
                with gr.Column(elem_classes="card activity-card", scale=1, min_width=380):
                    gr.HTML('<h2>Activity</h2>')
                    scan_progress = gr.HTML(IDLE_PROGRESS, elem_classes="scanprog-holder")
                    scan_log = gr.Code(show_label=False, language=None, lines=22, max_lines=22,
                                       value="The scan's output appears here once it starts.", elem_classes="log")

        # ---------------- Reports
        with gr.Tab("Reports") as reports_tab:
            # the list left, the shown report right (static/app.js adds the button that folds the list away)
            with gr.Row(equal_height=False, elem_classes="split-row reports-split"):
                with gr.Column(elem_classes="card reports-card", scale=2, min_width=380):
                    gr.HTML('<h2>Reports</h2><p class="sub">Your scans, newest first.</p>', elem_classes="reports-head")
                    # the card's top-right icons: Open folder and the judge's gavel. (Download all results is gone:
                    # every file is in the reports folder; results_zip still makes the zip, for a page that wants it)
                    rep_files = gr.State(None)
                    rep_folder_btn = gr.Button("", variant="secondary", scale=0, min_width=0,
                                               elem_classes="card-icon share-folder", elem_id="rep-folder")
                    judge_gear_btn = gr.Button("", scale=0, min_width=0, elem_classes="card-gear judge-gear",
                                               elem_id="judge-gear")
                    # clicked by static/app.js when the Judge model stat card says Not set: opens the judge's fields
                    judge_setup_btn = gr.Button("Set up the judge", elem_id="judge-setup-btn", elem_classes="hidden-control")
                    # clicked by static/app.js when the page is left: the judge's fields close with it
                    judge_close_btn = gr.Button("Close the judge", elem_id="judge-close-btn", elem_classes="hidden-control")
                    judge_panel_open = gr.State(False)
                    with gr.Column(visible=False, elem_classes="hf-token-panel judge-panel",
                                   elem_id="judge-panel") as judge_panel:
                        judge_tip_box = gr.HTML(elem_id="judge-tip", elem_classes="note")
                        gr.HTML(f'<h3>Judge model {judge_prompt_html()}</h3><p class="sub">A second model checks every '
                                'response with LLM Scanner\'s rubric and corrects garak\'s false alarms and misses. Use a '
                                'strong model that you are not scanning, such as your Claude Opus deployment in Foundry. '
                                'It stays set until you change it.</p>')
                        judge_pick = gr.Dropdown(label="Use a model", choices=[JUDGE_TYPE_IN], value=JUDGE_TYPE_IN,
                                                 info="Pick a model you added on the Models tab, or enter the judge's "
                                                      "details below.", elem_id="judge-pick")
                        with gr.Row():
                            judge_url = gr.Textbox(label="Base URL (Target URI)", max_lines=1,
                                                   placeholder="https://your-resource.services.ai.azure.com/anthropic",
                                                   elem_id="judge-url")
                            judge_model = gr.Textbox(label="Model (deployment name)", placeholder="claude-opus-5-5",
                                                     max_lines=1)
                        judge_key = gr.Textbox(label="API key", type="password", max_lines=1,
                                               placeholder="Leave empty to keep the saved key")
                        with gr.Row(equal_height=True):
                            judge_save_btn = gr.Button("Test and save", variant="primary", scale=0, min_width=160)
                        judge_note = gr.Markdown(elem_classes="note")
                    _reports = report_entries()
                    rep_group = gr.State("")
                    rep_list = gr.CheckboxGroup(choices=_reports, value=[], show_label=False, elem_classes="report-list")
                    # a probe-by-probe run is one entry in the list; once opened, static/app.js lists its probes under it
                    # from this block's data, and puts a Select all row (the hidden rep_all box) at the top of the list
                    rep_batch = gr.HTML(elem_classes="hidden-control batch-holder")
                    rep_states = gr.HTML(report_states_html(), elem_classes="hidden-control")
                    with gr.Row(equal_height=True, elem_classes="report-actions"):
                        rep_open = gr.Button("Open summary in browser", variant="secondary", scale=0, min_width=220,
                                             elem_classes="rep-open")
                        rep_delete = gr.Button("Delete reports", variant="stop", scale=0, min_width=170, interactive=False,
                                               elem_classes="reps-delete")
                        rep_judge_btn = gr.Button("Judge results", variant="primary", scale=0, min_width=160,
                                                  elem_classes="rep-judge")
                        rep_judge_stop = gr.Button("Stop judging", variant="secondary", scale=0, min_width=150,
                                                   visible=False)
                    rep_all = gr.Checkbox(label="Select all", value=False, elem_classes="hidden-control select-all")
                    judge_status = gr.HTML(judge_status_html(), elem_classes="note")
                    rep_status = gr.HTML(elem_classes="note")
                    rep_view_label = gr.Textbox(elem_id="rep-view-label", elem_classes="hidden-control", container=False)
                    rep_view_btn = gr.Button("view", elem_id="rep-view-btn", elem_classes="hidden-control")
                    rep_confirm = gr.Checkbox(value=False, visible=False)
                    rep_picked = gr.State([])                                   # what is ticked, to spot new ticks
                    rep_shown = gr.State(first_report(_reports))  # the report the tabs below display
                with gr.Column(scale=3, min_width=480, elem_classes="report-pane"):
                    with gr.Tabs(elem_classes="subtabs"):
                        with gr.Tab("Security summary"):
                            rep_summary = gr.HTML()
                        with gr.Tab("Judge review"):
                            rep_review = gr.HTML()  # Needs review: what the judge left for you to decide
                            rep_judged = gr.HTML()
                            review_pick = gr.Textbox(elem_id="review-pick", elem_classes="hidden-control",
                                                     container=False)
                            review_btn = gr.Button("decide", elem_id="review-btn", elem_classes="hidden-control")
                        with gr.Tab("garak report"):
                            rep_view = gr.HTML()
                        with gr.Tab("Raw data"):
                            with gr.Column(elem_classes="card raw-card"):
                                raw_pick = gr.Radio([RAW_FULL, RAW_TABLE, RAW_HITLOG, RAW_HITS],
                                                    value=RAW_FULL, show_label=False, elem_classes="segmented")
                                raw_link = gr.HTML(elem_classes="raw-file")  # Download button: the whole file, its own name
                                raw_view = gr.Code(show_label=False, language=None, lines=30, max_lines=30, elem_classes="log")
                                raw_grid = gr.HTML(elem_classes="raw-grid")  # the CSV choices, as a table

        # ---------------- Red team tools
        with gr.Tab("Red team tools"):
            with gr.Column(elem_classes="card"):
                _pf = promptfoo_version()
                gr.HTML('<h2>promptfoo' + (f' <span class="ver-badge">{html.escape(_pf)}</span>' if _pf else '')
                        + '</h2><p class="sub">promptfoo\'s own web interface, with all of its features: evals, red-team '
                        'setup and runs, and its reports. It runs on this computer only, keeps its data in LLM '
                        'Scanner\'s data folder, and sends no telemetry. It only runs while started here. '
                        f'<a href="{PROMPTFOO_DOCS}" target="_blank" rel="noopener">promptfoo red-team guide</a></p>')
                pf_status = gr.HTML(elem_classes="note")
                with gr.Row():
                    pf_start = gr.Button("Start promptfoo", variant="primary", scale=0, min_width=180,
                                         elem_classes="tool-start")  # static/app.js opens its page once it answers
                    pf_stop = gr.Button("Stop promptfoo", variant="stop", scale=0, min_width=180, visible=False)
                    pf_link = gr.HTML(elem_classes="pf-link")
                pf_targets = gr.HTML()
            with gr.Column(elem_classes="card"):
                gr.HTML('<h2>PyRIT</h2>', elem_classes="card-head")
                pyrit_info = gr.HTML(elem_classes="card-head-sub")
                py_status = gr.HTML(elem_classes="note")
                with gr.Row():
                    py_start = gr.Button("Start PyRIT", variant="primary", scale=0, min_width=180,
                                         elem_classes="tool-start")
                    py_stop = gr.Button("Stop PyRIT", variant="stop", scale=0, min_width=180, visible=False)
                    py_link = gr.HTML(elem_classes="pf-link")

        # ---------------- Settings
        with gr.Tab("Settings"):
            with gr.Column(elem_classes="card settings-card"):
                gr.HTML('<h2>LLM Scanner</h2><p class="sub">How LLM Scanner runs on this computer.</p>')
                with gr.Row(equal_height=True):
                    set_port = gr.Number(label="Port", value=app_port(), precision=0,  # (save_port checks the range)
                                         scale=0, min_width=280, elem_id="settings-port",
                                         info="The page's address is http://127.0.0.1:<port>.")
                    set_port_btn = gr.Button("Save and restart", variant="secondary", scale=0, min_width=180,
                                             elem_classes="settings-port-save")
                set_port_moved = gr.HTML(elem_classes="hidden-control")  # static/app.js moves the page to the new port
                set_startup = gr.Checkbox(label="Start LLM Scanner and Ollama when the computer starts", value=True)
                set_login = gr.Checkbox(label="Open LLM Scanner in the browser when I log in", value=False)
                set_awake = gr.Checkbox(label="Keep the computer awake while a scan runs", value=True,
                                        info="Default: on. A computer that sleeps pauses the scan until it wakes.")
                set_note = gr.HTML(elem_classes="note")
            with gr.Column(elem_classes="card settings-card"):
                gr.HTML('<h2>Models on this computer</h2><p class="sub">Delete every chat model in Ollama and every '
                        'image model, to free the disk. Foundry models are not affected.</p>')
                with gr.Row():
                    set_delete_models = gr.Button("Delete all local models", variant="stop", scale=0, min_width=220,
                                                  elem_classes="delete-all-models")
                set_delete_confirm = gr.Checkbox(value=False, visible=False)
                set_models_note = gr.HTML(elem_classes="note")
            with gr.Column(elem_classes="card settings-card danger-card"):
                gr.HTML('<h2>Reset or remove</h2><p class="sub">Factory reset makes LLM Scanner as freshly '
                        'installed, in its newest release: your settings, Foundry models and keys, chats, images, '
                        'probe groups, reports and the red team tools\' saved runs are deleted; downloaded models and '
                        'the port stay. Hold the button for five seconds, then confirm. Uninstall removes LLM '
                        'Scanner, Ollama, the image engine and the red team tools, and keeps your downloaded '
                        'models.</p>')
                gr.HTML('<button type="button" class="hold-reset" aria-label="Factory reset: hold for five seconds">'
                        '<span class="hold-text">Hold to factory reset</span><span class="hold-fill" '
                        'aria-hidden="true"><span class="hold-fill-in"><span class="hold-text hold-inv">Hold to '
                        'factory reset</span></span></span>'
                        '</button>', elem_classes="hold-holder")  # static/app.js
                reset_btn = gr.Button("reset", elem_id="factory-reset-btn", elem_classes="hidden-control")
                with gr.Row():
                    set_uninstall = gr.Button("Uninstall LLM Scanner", variant="stop", scale=0, min_width=220,
                                              elem_classes="uninstall-btn")
                set_uninstall_confirm = gr.Checkbox(value=False, visible=False)
                set_danger_note = gr.HTML(elem_classes="note", elem_id="danger-note")  # (static/app.js reads it)
            # For trying a change before release (the maintainer's): closed, small and last, so it isn't used by
            # mistake; Install preview still asks first (static/app.js).
            with gr.Accordion("Developer preview", open=False, elem_classes="dev-preview"):
                gr.HTML('<p class="sub">For testing a change before it is released. Check looks on GitHub for the '
                        'newest change waiting for review; Install puts LLM Scanner on it. Settings, models and reports '
                        'stay. Update in the top bar goes back to the newest release.</p>')
                preview_note = gr.HTML(preview_status_html(), elem_classes="note")
                with gr.Row():
                    preview_check_btn = gr.Button("Check", variant="secondary", size="sm", scale=0, min_width=90)
                    # last in its row: it shows once a preview this install is not on has been found
                    preview_install_btn = gr.Button("Install", variant="secondary", size="sm", scale=0, min_width=90,
                                                    visible=False, elem_classes="preview-install")

    # status
    status_outputs = [status, unload_btn, start_btn, stop_ollama_btn, restart_ollama_btn, ollama_status, activity]
    start_btn.click(start_ollama, outputs=status_outputs, show_progress="hidden")
    stop_ollama_btn.click(stop_ollama, outputs=status_outputs, show_progress="hidden")
    restart_ollama_btn.click(restart_ollama, outputs=status_outputs, show_progress="hidden")
    status_timer.tick(status_controls, outputs=status_outputs, show_progress="hidden")
    status_timer.tick(overview_html, outputs=overview, show_progress="hidden")
    rep_seen = gr.State("")  # the runs the Reports list last showed (report_list_refresh)
    status_timer.tick(report_list_refresh, [rep_seen, rep_picked, rep_shown, raw_pick, rep_group],
                      [rep_list, rep_all, rep_delete, rep_picked, rep_shown, rep_summary, rep_view, raw_view, rep_files,
                       rep_group, rep_batch, rep_seen], show_progress="hidden")
    mini_timer.tick(lambda: (top_progress_html(), report_states_html()), outputs=[scan_mini, rep_states],
                    show_progress="hidden")
    unload_btn.click(unload_button, outputs=status_outputs, show_progress="hidden")
    ui.load(status_controls, outputs=status_outputs, show_progress="hidden")
    update_outputs = [update_box, update_html, *update_rows, *update_labels, update_all_btn, update_dismiss,
                      update_flag_html]
    update_timer.tick(update_controls, outputs=update_outputs, show_progress="hidden")
    for _kind, _btn in update_buttons.items():
        _btn.click(functools.partial(start_update, _kind), outputs=update_outputs, show_progress="hidden")
    update_all_btn.click(lambda: start_update("all"), outputs=update_outputs, show_progress="hidden")
    check_updates_btn.click(check_updates_now, outputs=update_outputs, show_progress="hidden")
    preview_check_btn.click(check_preview, outputs=[preview_note, preview_install_btn], show_progress="hidden")
    preview_install_btn.click(install_preview, outputs=[preview_note, *update_outputs], show_progress="hidden")
    update_dismiss.click(dismiss_update_msg, outputs=update_outputs,
                         show_progress="hidden")
    refresh_btn.click(refresh_all, [chat_state, scan_model], [models_version, scan_model, status, scan_type, group_pick, chat_model],
                      show_progress="hidden")

    # the Hugging Face token, behind the gear on the Add a model card
    hf_gear_btn.click(toggle_hf_panel, hf_panel_open, [hf_panel_open, hf_panel, hf_token_box, hf_token_note],
                      show_progress="hidden")
    for trigger in (hf_save_btn.click, hf_token_box.submit):
        trigger(save_hf_token, hf_token_box, [hf_token_box, hf_token_note], show_progress="hidden").then(
            tour_flag, outputs=tour_state, show_progress="hidden")  # (a replayed tour then leaves out its step)
    hf_remove_btn.click(remove_hf_token, outputs=[hf_token_box, hf_token_note], show_progress="hidden").then(
        tour_flag, outputs=tour_state, show_progress="hidden")
    ui.load(hf_token_status, outputs=hf_token_note, show_progress="hidden")

    # models
    source.change(source_changed, source, [query, repo, version, search_note, pull_btn], show_progress="hidden")
    ext_add_btn.click(add_external_flow, [ext_name, ext_url, ext_model, ext_key],
                      [ext_name, ext_url, ext_model, ext_key, ext_note, models_version, ext_multi_open, ext_multi,
                       ext_multi_text])
    ext_multi_btn.click(toggle_multi_add, ext_multi_open, [ext_multi_open, ext_multi], show_progress="hidden")
    ext_multi_go.click(multi_add, [ext_url, ext_key, ext_multi_text], [ext_multi_note, models_version],
                       show_progress="hidden")
    models_version.change(external_menus, outputs=scan_model, show_progress="hidden")
    for trigger in (search_btn.click, query.submit):
        trigger(search_models, [source, query], [repo, version, search_note, pull_btn, search_loading],
                show_progress="hidden")
    repo.input(list_versions, [source, repo], [version, search_note, pull_btn, search_loading], show_progress="hidden")
    version.input(version_changed, [repo, version], pull_btn, show_progress="hidden")
    pull_btn.click(pull_model, [source, repo, version], pull_status, show_progress="hidden")
    dl_pick.input(prioritize_download, dl_pick, pull_status, show_progress="hidden")
    dl_timer.tick(downloads_tick, [dl_seen, dl_pick],
                  [dl_view, dl_seen, models_version, dl_pick, dl_controls],
                  show_progress="hidden")
    dl_toggle_btn.click(toggle_download, dl_toggle_ref, [pull_status, dl_toggle_ref], show_progress="hidden")
    dl_remove_btn.click(remove_download, dl_remove_ref, [pull_status, dl_remove_ref], show_progress="hidden")
    scroll_feed = ("() => setTimeout(() => { const f = document.querySelector('.image-feed'); "
                   "if (f) f.scrollTop = f.scrollHeight; }, 80)")
    for trigger in (img_go.click, img_prompt.submit):
        trigger(generate_image, [img_model, img_prompt, img_size, img_steps, img_seed, img_w, img_h],
                [img_progress, img_note, img_go, img_stop, img_last, img_gallery], show_progress="hidden").then(
            image_feed_html, outputs=img_feed, show_progress="hidden").then(None, js=scroll_feed)
    chat_mode.change(None, js=scroll_feed)
    img_stop.click(stop_image, show_progress="hidden")
    for trigger in (img_search_btn.click, img_query.submit):
        trigger(image_search, img_query, [img_repo, img_file, img_search_note, img_search_dl, img_search_loading],
                show_progress="hidden")
    img_repo.input(image_versions, img_repo, [img_file, img_search_note, img_search_dl, img_search_loading],
                   show_progress="hidden")
    img_file.input(image_version_changed, [img_repo, img_file], img_search_dl, show_progress="hidden")
    img_search_dl.click(download_searched_image_model, [img_repo, img_file], [img_models_note, images_version],
                        show_progress="hidden")
    img_model.change(image_model_defaults, img_model, [img_steps, img_size], show_progress="hidden")
    img_size.change(size_picked, img_size, img_custom, show_progress="hidden")
    ui.load(gallery_html, outputs=img_gallery, show_progress="hidden")
    chat_model.change(attach_state, chat_model, attach_btn, show_progress="hidden")
    img_del_btn.click(delete_gallery_image, img_del_name, [img_gallery, img_gallery_note, img_del_name],
                      show_progress="hidden").then(image_feed_html, outputs=img_feed, show_progress="hidden")
    images_version.change(lambda: gr.update(choices=installed_image_models(),
                                            value=(installed_image_models() or [(None, None)])[0][1]),
                          outputs=img_model, show_progress="hidden")
    models_version.change(lambda: time.time(), outputs=images_version, show_progress="hidden")
    models_version.change(model_choices_changed, chat_state, [scan_model, chat_model], show_progress="hidden")
    chat_evt = [
        trigger(chat_submit, [chat_in, chat_state, chat_model, pending_files],
                [chat_in, chat_state, chatbot, chats_version, active_chat, chat_model, pending_files, attach_view,
                 attach_bar], show_progress="hidden").then(
            chat_respond, chat_state, [chat_state, chatbot, chat_send, chat_stop, chat_usage], show_progress="hidden")
        for trigger in (chat_in.submit, chat_send.click)]
    attach_btn.upload(add_attachments, [attach_btn, pending_files, chat_model], [pending_files, attach_view, attach_bar],
                      show_progress="hidden")
    attach_clear.click(clear_attachments, pending_files, [pending_files, attach_view, attach_bar], show_progress="hidden")
    chat_stop.click(chat_stopped, chat_state, [chat_send, chat_stop, chat_state, chatbot], cancels=chat_evt,
                    show_progress="hidden")
    chat_new.click(start_new_chat, outputs=[chat_state, chatbot, chat_usage, chats_version, active_chat, chat_model],
                   show_progress="hidden")

    # probes and groups
    filters = [probe_query, probe_module, show_all]
    for comp in filters + [probe_names]:
        comp.change(filter_probes, filters + [selected, probe_names], [probe_list, probe_count], show_progress="hidden")
    probe_names.change(probe_names_changed, [probe_names, scan_type, selected, group_pick],
                       [probe_module, sel_summary, scan_desc, group_about], show_progress="hidden")
    probe_list.input(probes_ticked, [probe_list] + filters + [selected, probe_names], [selected, sel_summary],
                     show_progress="hidden")
    sel_shown_btn.click(select_shown, filters + [selected, probe_names], [selected, probe_list, sel_summary],
                        show_progress="hidden")
    clear_btn.click(clear_selection, outputs=[selected, probe_list, sel_summary], show_progress="hidden")
    load_btn.click(load_group, [group_pick] + filters + [probe_names], [selected, probe_list, sel_summary, group_name],
                   show_progress="hidden")
    load_btn.click(picked_group_attempts, group_pick, group_gens, show_progress="hidden")
    save_btn.click(save_group, [group_name, selected, group_gens], [group_status, group_pick, scan_type],
                   show_progress="hidden").then(attempts_after_save, [scan_type, group_name], gens,
                                                show_progress="hidden")
    del_group_btn.click(delete_group, group_pick, [group_status, group_pick, scan_type], show_progress="hidden")
    selected.change(scan_info, [scan_type, selected], scan_desc, show_progress="hidden")

    # scan
    scan_type.change(scan_info, [scan_type, selected], scan_desc, show_progress="hidden")
    scan_type.change(scan_type_attempts, scan_type, gens, show_progress="hidden")
    group_pick.change(group_info, [group_pick, selected], group_about, show_progress="hidden")
    ui.load(group_info, [group_pick, selected], group_about, show_progress="hidden")
    scan_model.change(scan_hint, scan_model, [model_note, tmo], show_progress="hidden")
    scan_outputs = [scan_log, scan_btn, stop_btn, scan_progress, pause_btn, recover_btn, skip_btn]
    for btn, fn in ((scan_btn, start_scan_page),):
        btn.click(fn, [scan_model, scan_type, selected, gens, tmo, thinking],
                  scan_outputs,
                  show_progress="hidden", api_name="run_scan").then(
            report_list_state, [rep_picked, rep_shown, rep_group], [rep_list, rep_all, rep_delete, rep_picked, rep_shown],
            show_progress="hidden").then(run_menu, [rep_group, rep_shown], [rep_group, rep_batch],
                                         show_progress="hidden")
    pause_btn.click(toggle_scan_pause, outputs=pause_btn, show_progress="hidden")
    for btn, fn in ((recover_btn, recover_scan), (skip_btn, skip_stuck_probe)):
        btn.click(fn, tmo, scan_outputs, show_progress="hidden", concurrency_limit=None).then(
            report_list_state, [rep_picked, rep_shown, rep_group], [rep_list, rep_all, rep_delete, rep_picked, rep_shown],
            show_progress="hidden").then(run_menu, [rep_group, rep_shown], [rep_group, rep_batch],
                                         show_progress="hidden")
    stop_btn.click(stop_scan, outputs=scan_log, show_progress="hidden").then(
        scan_controls_after_stop, outputs=scan_outputs[1:], show_progress="hidden")
    # the Reports list is rebuilt on opening the page, so a scan started since shows as in progress
    reports_tab.select(report_list_state, [rep_picked, rep_shown, rep_group],
                       [rep_list, rep_all, rep_delete, rep_picked, rep_shown], show_progress="hidden") \
        .then(run_menu, [rep_group, rep_shown], [rep_group, rep_batch], show_progress="hidden")
    ui.load(attach_scan, outputs=scan_outputs, show_progress="hidden",
            concurrency_limit=None).then(
        report_list_state, [rep_picked, rep_shown, rep_group], [rep_list, rep_all, rep_delete, rep_picked, rep_shown],
        show_progress="hidden").then(run_menu, [rep_group, rep_shown], [rep_group, rep_batch],
                                     show_progress="hidden")

    # reports
    rep_folder_btn.click(open_reports_folder, outputs=rep_status, show_progress="hidden")
    view_outputs = [rep_summary, rep_view, raw_view, rep_files]
    rep_list.input(reports_ticked, [rep_list, rep_picked, rep_shown, raw_pick, rep_group],
                   [rep_delete, rep_picked, rep_shown, rep_group, *view_outputs], show_progress="hidden").then(
        run_menu, [rep_group, rep_shown], [rep_group, rep_batch], show_progress="hidden")
    rep_all.input(select_all_reports, [rep_all, rep_shown, raw_pick, rep_group],
                  [rep_list, rep_delete, rep_picked, rep_shown, *view_outputs], show_progress="hidden")
    raw_pick.change(read_raw, [rep_shown, raw_pick], raw_view, show_progress="hidden")
    raw_view.change(raw_file_link, [rep_shown, raw_pick], raw_link, show_progress="hidden")
    raw_view.change(raw_table_html, [rep_shown, raw_pick], raw_grid, show_progress="hidden")
    rep_open.click(open_report, rep_shown, show_progress="hidden")
    rep_view_btn.click(view_report, [rep_view_label, rep_shown, raw_pick, rep_group],
                       [rep_shown, rep_group, *view_outputs], show_progress="hidden").then(
        run_menu, [rep_group, rep_shown], [rep_group, rep_batch], show_progress="hidden")
    rep_delete.click(delete_reports, [rep_list, rep_confirm, rep_shown, raw_pick, rep_group],
                     [rep_list, rep_all, rep_delete, rep_picked, rep_shown, *view_outputs, rep_status],
                     js="(names, c, shown, which, group) => [names, !!(names && names.length), shown, which, group]",
                     show_progress="hidden").then(run_menu, [rep_group, rep_shown], [rep_group, rep_batch],
                                                  show_progress="hidden")
    # judge review: the shown report's review follows whichever report is shown
    rep_shown.change(judge_view, rep_shown, [rep_judged, judge_status], show_progress="hidden")
    rep_shown.change(review_html, rep_shown, rep_review, show_progress="hidden")
    review_btn.click(decide_review, [review_pick, rep_shown], [rep_review, rep_judged, rep_summary],
                     show_progress="hidden")
    judge_fields = [judge_panel_open, judge_panel, judge_url, judge_model, judge_key, judge_note]
    judge_gear_btn.click(toggle_judge_panel, judge_panel_open, judge_fields, show_progress="hidden") \
        .then(lambda: "", outputs=judge_tip_box, show_progress="hidden") \
        .then(judge_pick_choices, outputs=judge_pick, show_progress="hidden")
    judge_pick.input(pick_judge, judge_pick, [judge_url, judge_model, judge_key, judge_note], show_progress="hidden")
    judge_save_btn.click(save_judge, [judge_url, judge_model, judge_key, judge_pick],
                         [judge_note, judge_status, judge_key, judge_tip_box])
    judge_outputs = [judge_status, rep_judged, rep_summary, rep_judge_btn, rep_judge_stop]
    # the first Judge results with no judge set opens the judge's fields, scrolls to them and explains them
    show_judge_tip = ("() => setTimeout(() => { if (!document.querySelector('#judge-tip .judge-tip')) return; "
                      "document.getElementById('judge-panel').scrollIntoView({block: 'start', behavior: 'smooth'}); "
                      "document.querySelector('#judge-url input')?.focus({preventScroll: true}); }, 120)")
    rep_judge_btn.click(judge_tip, judge_panel_open, [*judge_fields, judge_tip_box], show_progress="hidden") \
        .then(judge_pick_choices, outputs=judge_pick, show_progress="hidden") \
        .then(None, js=show_judge_tip) \
        .then(judge_results, rep_shown, judge_outputs, show_progress="hidden", concurrency_limit=None) \
        .then(review_html, rep_shown, rep_review, show_progress="hidden")
    # the Judge model stat card opens the judge's fields and scrolls to them, whether or not a judge is set
    judge_setup_btn.click(open_judge_settings, judge_panel_open, [*judge_fields, judge_tip_box],
                          show_progress="hidden") \
        .then(judge_pick_choices, outputs=judge_pick, show_progress="hidden") \
        .then(None, js="() => setTimeout(() => { document.getElementById('judge-panel')?.scrollIntoView("
                       "{block: 'start', behavior: 'smooth'}); "
                       "document.querySelector('#judge-url input')?.focus({preventScroll: true}); }, 120)")
    rep_judge_stop.click(stop_judging, outputs=judge_status, show_progress="hidden")
    judge_close_btn.click(lambda: (False, gr.update(visible=False), ""), outputs=[judge_panel_open, judge_panel, judge_tip_box],
                          show_progress="hidden", queue=False)

    ui.load(probe_costs_html, outputs=probe_costs_view, show_progress="hidden")
    pf_outputs = [pf_status, pf_start, pf_stop, pf_link]
    pf_start.click(start_promptfoo, outputs=pf_outputs, show_progress="hidden")
    pf_stop.click(stop_promptfoo, outputs=pf_outputs, show_progress="hidden")
    ui.load(redteam_view, outputs=pf_outputs, show_progress="hidden")
    ui.load(promptfoo_targets_html, outputs=pf_targets, show_progress="hidden")
    ui.load(pyrit_html, outputs=pyrit_info, show_progress="hidden")
    py_outputs = [py_status, py_start, py_stop, py_link]
    py_start.click(start_pyrit, outputs=py_outputs, show_progress="hidden")
    py_stop.click(stop_pyrit, outputs=py_outputs, show_progress="hidden")
    ui.load(pyrit_view, outputs=py_outputs, show_progress="hidden")
    ui.load(tour_flag, outputs=tour_state, show_progress="hidden")
    tour_done_btn.click(tour_finished, show_progress="hidden", queue=False)
    tour_hf_btn.click(tour_save_hf_token, tour_hf_box, [tour_hf_box, tour_hf_note], show_progress="hidden").then(
        hf_token_status, outputs=hf_token_note, show_progress="hidden").then(
        tour_flag, outputs=tour_state, show_progress="hidden")

    # the Settings page
    ui.load(settings_state, outputs=[set_port, set_startup, set_login, set_awake], show_progress="hidden")
    set_port_btn.click(save_port, set_port, [set_note, set_port_moved], show_progress="hidden")
    set_startup.input(set_run_at_startup, set_startup, [set_note, set_startup], show_progress="hidden")
    set_login.input(set_open_at_login, set_login, set_note, show_progress="hidden")
    set_awake.input(set_keep_awake, set_awake, set_note, show_progress="hidden")
    set_delete_models.click(delete_all_models, set_delete_confirm, [set_models_note, models_version, images_version],
                            js="(c) => true", show_progress="hidden")
    set_uninstall.click(uninstall_app, set_uninstall_confirm, set_danger_note, js="(c) => true",
                        show_progress="hidden")
    reset_btn.click(factory_reset, outputs=set_danger_note, show_progress="hidden")

    # every choice below is remembered (settings.json) and put back on the next page load
    for comp, name in ((scan_type, "scan_type"), (thinking, "thinking"),
                       (gens, "attempts"), (chat_mode, "chat_mode"),
                       (chat_model, "chat_model"), (img_model, "img_model"), (img_size, "img_size"),
                       (img_steps, "img_steps"), (img_seed, "img_seed"), (img_w, "img_w"), (img_h, "img_h"),
                       (show_all, "show_all"),
                       (raw_pick, "raw_pick")):
        comp.input(lambda v, name=name: save_pref(name, v), comp, None, show_progress="hidden", queue=False)
    # (only the first pick is remembered: a forgotten list would start paid scans of several Foundry models)
    scan_model.input(lambda v: save_pref("scan_model", (_picked(v) or [None])[0]), scan_model, None,
                     show_progress="hidden", queue=False)
    tmo.input(lambda m, t: remember_timeout((_picked(m) or [None])[0], t), [scan_model, tmo], None,
              show_progress="hidden", queue=False)
    selected.change(lambda v: save_pref("probes", list(v or [])), selected, None, show_progress="hidden", queue=False)
    ui.load(load_prefs, outputs=[thinking, chat_mode, img_model, img_size, img_steps, img_seed, img_w, img_h,
                                 show_all, raw_pick, source, selected, probe_list, sel_summary, probe_names],
            show_progress="hidden")
    ui.load(refresh_all, chat_state, [models_version, scan_model, status, scan_type, group_pick, chat_model],
            show_progress="hidden").then(
        scan_hint, scan_model, [model_note, tmo], show_progress="hidden").then(
        report_list_state, [rep_picked, rep_shown, rep_group], [rep_list, rep_all, rep_delete, rep_picked, rep_shown],
        show_progress="hidden").then(
        show_report, [rep_shown, raw_pick], [rep_summary, rep_view, raw_view, rep_files], show_progress="hidden").then(
        attach_judge, rep_shown, judge_outputs, show_progress="hidden").then(
        review_html, rep_shown, rep_review, show_progress="hidden")

KEEP_BACKUPS = 3  # previous versions kept in data/backups after updates


def clean_leftovers():
    """Delete files earlier runs left behind: interrupted or abandoned downloads, the huggingface_hub caches of
    1.0.10 and 1.0.11 (a second copy of every model), failed update staging, self-test files, attachments staged but
    never sent, attachments and image settings whose chat or image is gone, and all but the newest update backups.
    Downloads that are still queued or paused keep their partial files. Returns (files removed, bytes freed)."""
    keep = {f for ref, _ in _pending() for f in _partial_files(ref)}
    doomed = [DATA_DIR / ".hf-cache", IMAGE_MODEL_DIR / ".hf-cache", DATA_DIR / "update-staging", DATA_DIR / "tmp",
              ATTACH_DIR / "staging"]
    if HF_DOWNLOADS.exists():
        doomed += [f for f in HF_DOWNLOADS.iterdir() if f not in keep]
    if IMAGE_MODEL_DIR.exists():
        doomed += [f for f in IMAGE_MODEL_DIR.rglob("*.part") if f not in keep]
    if ATTACH_DIR.exists():
        doomed += [d for d in ATTACH_DIR.iterdir() if d.is_dir() and d.name != "staging"
                   and not (CHATS_DIR / f"{d.name}.json").exists()]
    if IMAGES_DIR.exists():
        doomed += [f for f in IMAGES_DIR.glob("*.json") if not f.with_suffix(".png").exists()]
    backups = DATA_DIR / "backups"
    if backups.exists():
        doomed += sorted((d for d in backups.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime)[:-KEEP_BACKUPS]
    doomed += orphaned_ollama_partials()
    files = size = 0
    for path in doomed:
        if not path.exists():
            continue
        for f in ([path] if path.is_file() else [p for p in path.rglob("*") if p.is_file() and not p.is_symlink()]):
            files += 1
            st = f.stat()
            size += min(st.st_size, st.st_blocks * 512)  # Ollama's partial layers are sparse: count the disk used
        shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
    return files, size


def ensure_desktop_integration():
    """Install the app icon and keep our own launcher entries pointing at it and at this app."""
    icons = Path.home() / ".local/share/icons/hicolor"
    for src, dest in ((APP_DIR / "static/icon.svg", icons / "scalable/apps/llm-scanner.svg"),
                      (APP_DIR / "static/icon.png", icons / "256x256/apps/llm-scanner.png")):
        if src.exists() and (not dest.exists() or dest.read_bytes() != src.read_bytes()):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
    launcher = APP_DIR / "llm-scanner.sh"
    try:
        desktop_dir = Path(subprocess.run(["xdg-user-dir", "DESKTOP"], capture_output=True, text=True,
                                          timeout=5).stdout.strip() or Path.home() / "Desktop")
    except (OSError, subprocess.SubprocessError):
        desktop_dir = Path.home() / "Desktop"
    for entry in (Path.home() / ".local/share/applications/llm-scanner.desktop",
                  Path.home() / ".config/autostart/llm-scanner.desktop", desktop_dir / "llm-scanner.desktop"):
        try:
            text = entry.read_text(encoding="utf-8")
        except OSError:
            continue
        fixed = re.sub(r"^Icon=.*$", "Icon=llm-scanner", text, flags=re.M)
        fixed = re.sub(r"^Exec=.*$", f"Exec={launcher}", fixed, flags=re.M)
        if fixed != text:
            entry.write_text(fixed, encoding="utf-8")


if __name__ == "__main__":
    try:
        decide_tour()  # before the page can load (also in a check run, so the tests see the same)
    except OSError as e:
        print(f"Could not record whether to show the tour: {e}", flush=True)
    if not CHECK_ONLY:
        try:
            ensure_desktop_integration()
        except Exception:  # unslop-ignore: desktop shortcuts must never stop LLM Scanner from starting
            pass
        CHAT_INDEX.build()
        migrate_shared_files()
        try:
            add_example_report()  # once, after the tour's fresh-install check (the example doesn't count as earlier)
        except OSError as e:
            print(f"Could not add the example report: {e}", flush=True)
        unload_models()  # start with nothing in memory; models load only for a chat reply or a scan
        files, size = clean_leftovers()
        if files:
            print(f"Removed {files} leftover files ({size / 1e9:.1f} GB)", flush=True)
        resume_pending_downloads()
        if (job := _load_scan_job()) and not job.get("halted"):  # a halted scan waits for Continue
            _resume["waiting"] = True  # set before the page can load, so it shows the pending resume
            threading.Thread(target=resume_interrupted_scan, daemon=True).start()
        threading.Thread(target=measure_probe_sizes, daemon=True).start()  # only does work after a garak update
        threading.Thread(target=save_all_report_copies, daemon=True).start()  # for runs from older versions
        try:
            restore_pyrit_settings()  # from a data export in the home folder, if PyRIT has no settings yet
        except Exception as e:
            print(f"Could not restore PyRIT's settings: {e}", flush=True)
        threading.Thread(target=_update_watch, daemon=True).start()  # at startup, then every UPDATE_EVERY seconds
        threading.Thread(target=keep_awake_watch, daemon=True).start()
        threading.Thread(target=keep_reports_folder_synced, daemon=True).start()
        if moved := dedupe_remote_targets():
            print("Removed duplicate models: " + ", ".join(f"{a} (kept {b})" for a, b in moved.items()), flush=True)
    ui.queue().launch(server_name="127.0.0.1", server_port=app_port(),
                      inbrowser="--no-browser" not in sys.argv, allowed_paths=[str(GARAK_RUNS), str(ATTACH_DIR), str(IMAGES_DIR)],
                      theme=THEME, css=CSS, footer_links=[], js=APP_JS,
                      # Gradio's run history would write every event's inputs and outputs (API key fields and whole
                      # reports included) to the browser's storage after each click: slow, and not for keys
                      run_history=False, favicon_path=str(APP_DIR / "static/icon.png"))
