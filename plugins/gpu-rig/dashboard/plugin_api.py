"""GPU rig status backend for the gpu-rig desktop plugin.

GET /rig -> {"model": {...}|None, "gpus": [...]|None, "ts": float|None}

- model: which model is actually resident in GPU memory right now —
  probes the local engines' OpenAI-compatible /v1/models endpoints
  (nInfer and Basalt). Basalt's serving engine is identified
  from the live wrapper/engine binary, not inferred from the model alias
  or GPU mode; GPU mode is reported separately.
- gpus: core utilisation + VRAM from nvidia-smi on the host,
  reached over SSH (configured in ~/.ssh/config).

Responses are cached with a short TTL and collected on a background
thread (stale-while-revalidate) so a slow ssh can never block the
caller. Env overrides: GPU_RIG_SSH_HOST, GPU_RIG_NINFER_URL,
GPU_RIG_BASALT_URL, GPU_RIG_BASALT_SSH_HOST.
"""

import json
import os
import subprocess
import threading
import time
import urllib.parse
import urllib.request

from fastapi import APIRouter

router = APIRouter()

SSH_HOST = os.environ.get("GPU_RIG_SSH_HOST", "localhost")
NVIDIA_QUERY = (
    "nvidia-smi --query-gpu=index,utilization.gpu,memory.used "
    "--format=csv,noheader,nounits"
)
BASALT_URL = os.environ.get(
    "GPU_RIG_BASALT_URL", "http://127.0.0.1:8097"
)
ENGINES = (
    {
        "engine": "nInfer",
        "url": os.environ.get("GPU_RIG_NINFER_URL", "http://127.0.0.1:8000"),
    },
    {
        "engine": "basalt",
        "url": BASALT_URL,
    },
)
TTL_S = 3.0
ENGINE_TIMEOUT_S = 2.0
SSH_TIMEOUT_S = 9
BASALT_SSH_HOST = os.environ.get(
    "GPU_RIG_BASALT_SSH_HOST",
    f"root@{urllib.parse.urlparse(BASALT_URL).hostname or '127.0.0.1'}",
)
BASALT_PROCESS_SCRIPT = r"""
import json
import os
import re
import subprocess
import sys

port = sys.argv[1]
listing = subprocess.check_output(["ss", "-tlnp", f"sport = :{port}"], text=True)
match = re.search(r"pid=(\d+)", listing)
if not match:
    raise SystemExit(1)
wrapper_pid = match.group(1)

def read_args(pid):
    with open(f"/proc/{pid}/cmdline", "rb") as handle:
        return [part.decode() for part in handle.read().split(b"\0") if part]

def option(args, name):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return None

wrapper_args = read_args(wrapper_pid)
cwd = os.readlink(f"/proc/{wrapper_pid}/cwd")
engine_bin = option(wrapper_args, "--engine-bin")
if engine_bin and not os.path.isabs(engine_bin):
    engine_bin = os.path.join(cwd, engine_bin)

children = subprocess.run(
    ["pgrep", "-P", wrapper_pid], capture_output=True, text=True
).stdout.split()
result = {
    "wrapper_pid": int(wrapper_pid),
    "cwd": cwd,
    "engine_bin": engine_bin,
}
for child in children:
    try:
        child_args = read_args(child)
        if "--serve" not in child_args:
            continue
        result.update({
            "engine_pid": int(child),
            "engine_exe": os.readlink(f"/proc/{child}/exe"),
            "gpu_mode": option(child_args, "--gpu-mode"),
            "gpu": option(child_args, "--gpu"),
            "model_path": option(child_args, "--model"),
        })
        break
    except OSError:
        continue
print(json.dumps(result))
"""

_state = {"payload": None, "ts": 0.0, "busy": False}
_lock = threading.Lock()


def _probe_engine(spec):
    """One engine's /v1/models, or None when it is not serving."""
    try:
        req = urllib.request.Request(
            spec["url"].rstrip("/") + "/v1/models",
            headers={"Accept": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=ENGINE_TIMEOUT_S) as resp:
            data = json.load(resp)
        items = data.get("data") or []
        if not items:
            return None

        def _status(item):
            val = item.get("status")
            if isinstance(val, dict):
                val = val.get("value")
            return str(val or "").lower()

        statuses = [_status(i) for i in items]
        if any(statuses):
            # Basalt reports a status for EVERY pack it could serve (loaded /
            # unloaded / failed). When the engine is up but nothing is resident,
            # show no model — falling through to `items` listed every possible
            # pack while the GPUs were empty (2026-11-28 fix).
            chosen = [i for i, s in zip(items, statuses) if s == "loaded"]
            if not chosen:
                return None
        else:
            # Single-model engines (nInfer) omit the status field; a /v1/models
            # answer at all means its weights are resident.
            chosen = items
        name = " + ".join(str(i.get("id") or "") for i in chosen)
        max_ctx = 0
        for i in chosen:
            meta = i.get("meta") if isinstance(i.get("meta"), dict) else {}
            max_ctx = int(i.get("max_model_len") or meta.get("n_ctx") or max_ctx)
        return {
            "engine": spec["engine"],
            "url": spec["url"],
            "model": name,
            "max_context": max_ctx,
        }
    except Exception:
        return None


def _engine_label_from_process(process):
    """Identify the serving engine from its binary, never from alias or GPU mode."""
    path = process.get("engine_exe") or process.get("engine_bin") or ""
    path = path.removesuffix(" (deleted)")
    directory = os.path.dirname(path)
    if os.path.basename(directory) == "bin":
        directory = os.path.dirname(directory)
    tree = os.path.basename(directory)
    if tree in {"basalttp", "basalt-tp", "basalt_tp"}:
        return "BasaltTP"
    if tree == "basalt":
        return "Basalt"
    return "Basalt (unknown)"


def _probe_basalt_process():
    """Read the Basalt wrapper and engine cmdlines on the Basalt host over read-only SSH."""
    try:
        port = urllib.parse.urlparse(BASALT_URL).port or 8097
        proc = subprocess.run(
            [
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
                BASALT_SSH_HOST, "python3 -", str(port),
            ],
            input=BASALT_PROCESS_SCRIPT,
            capture_output=True,
            text=True,
            timeout=SSH_TIMEOUT_S,
        )
        if proc.returncode != 0:
            return None
        process = json.loads(proc.stdout)
        if not process.get("engine_bin") and not process.get("engine_exe"):
            return None
        return process
    except Exception:
        return None


def _probe_gpus():
    """Per-GPU utilisation + VRAM from the host, or None."""
    try:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", SSH_HOST, NVIDIA_QUERY],
            capture_output=True, text=True, timeout=SSH_TIMEOUT_S,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    gpus = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3 and parts[0].isdigit() and parts[1].isdigit():
            try:
                gpus.append(
                    {
                        "index": int(parts[0]),
                        "util": int(parts[1]),
                        "mem_mib": int(float(parts[2])),
                    }
                )
            except ValueError:
                continue
    return gpus or None


def _collect():
    loaded = [p for p in (_probe_engine(s) for s in ENGINES) if p]
    basalt_items = [p for p in loaded if p["engine"] == "basalt"]
    if basalt_items:
        process = _probe_basalt_process()
        for item in basalt_items:
            if process:
                item["engine"] = _engine_label_from_process(process)
                item["engine_source"] = "process"
                item["engine_bin"] = process.get("engine_bin")
                item["engine_exe"] = process.get("engine_exe")
                item["gpu_mode"] = process.get("gpu_mode")
            else:
                item["engine"] = "Basalt (unknown)"
                item["engine_source"] = "process probe unavailable"
    if len(loaded) == 1:
        model = loaded[0]
    elif loaded:
        model = {"multi": True, "engines": loaded}
    else:
        model = None
    return {"model": model, "gpus": _probe_gpus(), "ts": time.time()}


def _worker():
    try:
        payload = _collect()
    except Exception:
        payload = {"model": None, "gpus": None, "ts": time.time()}
    with _lock:
        _state["payload"] = payload
        _state["ts"] = payload.get("ts") or time.time()
        _state["busy"] = False


@router.get("/rig")
def rig():
    now = time.time()
    with _lock:
        fresh = _state["payload"] is not None and (now - _state["ts"]) <= TTL_S
        if not fresh and not _state["busy"]:
            _state["busy"] = True
            threading.Thread(target=_worker, daemon=True).start()
        payload = _state["payload"]
    if payload is None:
        payload = {"model": None, "gpus": None, "ts": None}
    return payload
