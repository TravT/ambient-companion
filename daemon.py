#!/usr/bin/env python3
"""
Ambient Multimodal Desktop Companion & Escalation Daemon (PRJ-12 / ADR-40 / ADR-42)
Orchestrates Tier 1 Edge (Galaxy S20 FE) and Tier 2 Homelab Core (Dell Latitude 7390)
with Pluggable Optical Ingestion (Termux Camera, DroidCamX, RTSP, Local Files).

Two-Pass Verification & Escalation Protocol (2P-VEP):
  [Optical Ingestion (Camera/RTSP/Dropzone)]
                  │
                  ▼
  [Pass 0: Intent Filter]  ──(Dense OCR / Fine Reading)──► [Tier 2 Homelab llama-server]
                  │                                                    │
              (General)                                                │
                  ▼                                                    │
  [Pass 1: Edge SmolVLM-256M Triage]                                 │
                  │                                                    │
                  ▼                                                    │
  [Pass 2: Edge Self-Critique]                                       │
                  │                                                    │
           (Confident?) ──Yes──► [Resolved at Edge]                    │
                  │                     │                              │
                 No                     │                              │
                  ▼                     │                              │
        [Spoken Escalation Cue]         │                              │
                  │                     │                              │
                  ▼                     │                              │
        [Tier 2 Escalation] ────────────┼──────────────────────────────┘
                                        │
                                        ▼
                           [Pocket-TTS Voice Synthesis]
                     (Option B 25s User Clone / Rafael PT)
                                        │
                                        ▼
                       [S20 FE Hardware Speaker Playback]
                     (PulseAudio AAudio Sink at AMBIENT_EDGE_VOLUME)
"""

import os
import sys
import time
import json
import array
import io
import wave
import base64
import re
import shlex
import threading
import queue
import argparse
import subprocess
import requests
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

import config
import optical_ingestion
import phone_edge

# --- Cluster Endpoints & Hardware Addresses (see config.py; env-overridable) ---
PHONE_MANAGER_SOCKET = config.PHONE_MANAGER_SOCKET
LLAMA_SERVER_URL = config.LLAMA_SERVER_URL
FALLBACK_LLAMA_SERVER_URL = config.FALLBACK_LLAMA_SERVER_URL
GPU_SERVER_URLS = config.GPU_SERVER_URLS
SATELLITE_LLAMA_SERVER_URL = config.SATELLITE_LLAMA_SERVER_URL
MAX_SAFE_TEMP_C = config.MAX_SAFE_TEMP_C

# --- Edge Paths & Models ---
EDGE_TERMUX_HOME = config.EDGE_TERMUX_HOME
EDGE_MODEL = config.EDGE_MODEL
EDGE_MMPROJ = config.EDGE_MMPROJ

# --- Host Assets & Voice Profiles ---
BENCHMARK_DIR = config.BENCHMARK_DIR
POCKET_TTS_BIN = config.POCKET_TTS_BIN
VOICE_PROFILE_EN = config.VOICE_PROFILE_EN
VOICE_PROFILE_PT = config.VOICE_PROFILE_PT


def safe_remote_name(name: str) -> str:
    """Make a file name safe to embed in an edge shell command."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def get_edge_temperature() -> Optional[float]:
    """Read S20 FE temperature through phone-manager; fail closed when unavailable."""
    try:
        raw = phone_edge.shell_read("thermal", timeout=5).strip()
        if raw and raw.lstrip("-").isdigit():
            val = float(raw)
            if val > 1000:
                return val / 1000.0
            elif val > 100:
                return val / 10.0
            return val
    except Exception:
        pass
    return None


def run_edge_command(cmd: str, timeout: int = 45, as_root: bool = False) -> tuple[str, float]:
    """Runs a shell command inside Termux on the S20 FE.

    `cmd` is quoted as a single argument for `su -c`, so quotes and shell
    metacharacters inside it reach the device shell unchanged.
    """
    t0 = time.time()
    try:
        output = phone_edge.termux_shell(cmd, timeout=timeout, as_root=as_root)
        return output.strip(), time.time() - t0
    except Exception as e:
        return f"ERROR: {e}", time.time() - t0


def push_frame_to_edge(local_path: Path, remote_name: str) -> None:
    """Copy a frame to the S20 FE and make it readable by the Termux user."""
    remote_name = safe_remote_name(remote_name)
    phone_edge.push_tmp(local_path.read_bytes(), remote_name, directory="/sdcard/Download")
    dest = f"{EDGE_TERMUX_HOME}/{remote_name}"
    run_edge_command(
        f"cp /sdcard/Download/{remote_name} {dest} && "
        f"chown {config.EDGE_TERMUX_UID}:{config.EDGE_TERMUX_UID} {dest} && chmod 644 {dest}",
        as_root=True,
    )


def detect_ocr_intent(query: str) -> bool:
    """Pass 0: Evaluates whether query requires fine text recognition (OCR)."""
    patterns = [
        r"\bread\b", r"\btranscribe\b", r"\bocr\b", r"\btext\b", r"\bwords\b",
        r"\bingredient\b", r"\bdosage\b", r"\bbrand\b", r"\blabel\b",
        r"\bleia\b", r"\btranscreva\b", r"\btexto\b", r"\bescrito\b",
        r"\bpalavras\b", r"\brótulo\b", r"\bbula\b", r"\bingredientes\b"
    ]
    q = query.lower()
    return any(re.search(p, q) for p in patterns)


_READ_VERB_RE = re.compile(r"\b(read|transcribe|ocr|leia|transcreva|ler)\b", re.IGNORECASE)
_LOCATE_RE = re.compile(r"\b(where|locate|bounding|bbox|onde|localiz\w*)\b", re.IGNORECASE)
_PRESENCE_RE = re.compile(
    r"^\s*(is|are|was|were|do|does|did|can|could|has|have|any|tem|t[eê]m|h[aá]|existe|existem|est[aá]|voc[eê] v[eê])\b",
    re.IGNORECASE,
)
_HEDGE_RE = re.compile(
    r"\b(not sure|unsure|unclear|uncertain|maybe|might|possibly|cannot|can't|unable|n[aã]o sei|talvez)\b",
    re.IGNORECASE,
)
_YESNO_RE = re.compile(r"\b(yes|no|sim|n[aã]o)\b", re.IGNORECASE)


def classify_query(query: str) -> str:
    """Question shape: ocr | locate | presence (yes/no) | describe. Decides the tier, not a model."""
    if _READ_VERB_RE.search(query):
        return "ocr"
    if _LOCATE_RE.search(query):          # "Where is the Username text input field?" is a locate, not a read
        return "locate"
    if detect_ocr_intent(query):
        return "ocr"
    if _PRESENCE_RE.search(query):
        return "presence"
    return "describe"


def needs_escalation(text: str) -> bool:
    """True when the phone's answer to a yes/no question is empty, hedged or not a yes/no at all."""
    t = (text or "").strip()
    if not t or t.lower() == "no response parsed":
        return True
    if _HEDGE_RE.search(t):
        return True
    return not _YESNO_RE.search(t)


def detect_language(query: str) -> str:
    """Infers whether user query is Portuguese or English."""
    pt_keywords = ["o que", "tem", "mesa", "leia", "você", "xarope", "frasco", "sim", "não", "está", "onde"]
    q = query.lower()
    if any(k in q for k in pt_keywords):
        return "pt"
    return "en"


def build_smolvlm_command(image_remote_name: str, prompt: str, max_tokens: int) -> str:
    """Shell command for llama-mtmd-cli with every user-controlled value quoted."""
    formatted_prompt = (
        f"User:<image>{prompt}<end_of_utterance>\n"
        f"Assistant:"
    )
    argv = [
        "llama-mtmd-cli", "-m", EDGE_MODEL, "--mmproj", EDGE_MMPROJ,
        "--image", safe_remote_name(image_remote_name), "-p", formatted_prompt,
        "-n", str(int(max_tokens)), "-t", "4", "-Cr", "4-7", "--temp", "0.2",
    ]
    return " ".join(shlex.quote(a) for a in argv) + " 2>&1"


def query_edge_smolvlm(image_remote_name: str, prompt: str, max_tokens: int = 30) -> dict:
    """
    Runs on-device SmolVLM-256M inference via llama-mtmd-cli on S20 FE CPU.
    Uses official SmolVLM/Idefics3 prompt template: User:<image>{prompt}<end_of_utterance>\\nAssistant:
    Pins 4 threads strictly to Cortex-A77 Gold & Prime performance cores (-Cr 4-7).
    """
    cmd = build_smolvlm_command(image_remote_name, prompt, max_tokens)
    output, duration = run_edge_command(cmd, timeout=35)
    
    # Isolate generated completion block (occurs after the last vision batch encoding log)
    if "mtmd batch encoding done in" in output:
        raw_completion = output.rsplit("mtmd batch encoding done in", 1)[-1]
        if "\n" in raw_completion:
            raw_completion = raw_completion.split("\n", 1)[1]
    else:
        raw_completion = output
        
    cleaned_text = ""
    for line in raw_completion.split("\n"):
        line_clean = line.strip()
        if not line_clean:
            continue
        if re.match(r"^\d+\.\d+\.\d+\s+[IWE]\s+", line_clean):
            continue
        if any(ign in line_clean.lower() for ign in [
            "llama_", "ggml_", "clip_", "system_info", "sampling:", "main:",
            "load_image:", "encode_image:", "total time =", "prompt eval time =",
            "eval time =", "model_load_time", "smolvlm", "warmup", "mtmd",
            "warn:", "init:", "example:"
        ]):
            continue
        cleaned_text += line_clean + " "
        
    final_text = (
        cleaned_text
        .replace("<end_of_utterance>", "")
        .replace("<|im_end|>", "")
        .replace("<|im_start|>", "")
        .strip()
    )
    return {
        "text": final_text or "No response parsed",
        "duration_sec": round(duration, 2),
        "raw_output": output
    }


_probe_cache: Dict[str, Tuple[float, bool]] = {}


def health_url(chat_url: str) -> str:
    """llama-server health endpoint derived from its chat-completions URL."""
    return chat_url.split("/v1/", 1)[0].rstrip("/") + "/health"


_active_gpu_url: Optional[str] = None


def _health_ok(chat_url: str) -> bool:
    try:
        return requests.get(health_url(chat_url), timeout=(0.6, 1.5)).status_code == 200
    except Exception:
        return False


def active_gpu_url() -> Optional[str]:
    """The GPU desktop endpoint that answered the last probe (Omarchy side first), or None."""
    return _active_gpu_url


def backend_up(name: str) -> bool:
    """True when the optional Tier 2 backend ("gpu" desktop or "satellite") answers /health right now.

    Probe only: the companion never wakes either machine. Results are cached briefly. The "gpu" backend is
    a list of URLs (the two OS sides of the desktop); the first that answers is the active one.
    """
    global _active_gpu_url
    if name == "gpu":
        urls = [u for u in GPU_SERVER_URLS if u and u != LLAMA_SERVER_URL] if config.PREFER_GPU else []
    elif name == "satellite":
        urls = [SATELLITE_LLAMA_SERVER_URL] if SATELLITE_LLAMA_SERVER_URL and SATELLITE_LLAMA_SERVER_URL != LLAMA_SERVER_URL else []
    else:
        return False
    if not urls:
        return False
    now = time.time()
    probed_at, last = _probe_cache.get(name, (0.0, False))
    if now - probed_at < config.GPU_PROBE_TTL_SEC:
        return last
    chosen = next((u for u in urls if _health_ok(u)), None)
    if name == "gpu":
        _active_gpu_url = chosen
    _probe_cache[name] = (now, chosen is not None)
    return chosen is not None


def best_backend() -> str:
    """Fastest Tier 2 backend that is up: gpu, then satellite, else the Dell ("homelab")."""
    for name in ("gpu", "satellite"):
        if backend_up(name):
            return name
    return "homelab"


def tier2_endpoints() -> List[str]:
    """Tier 2 chat endpoints in preference order; the Dell CPU server is always the last resort."""
    urls = []
    if backend_up("gpu"):
        urls.append(_active_gpu_url or FALLBACK_LLAMA_SERVER_URL)
    if backend_up("satellite"):
        urls.append(SATELLITE_LLAMA_SERVER_URL)
    urls.append(LLAMA_SERVER_URL)
    return urls


LOCATE_SUFFIX = " Return ONLY the bounding box as [x1, y1, x2, y2] in pixel coordinates."


def prompt_for(kind: str, query: str) -> str:
    """The text sent to Tier 2. Only locate questions get an instruction (the box format). Reading questions are
    sent as asked: measured 2026-10-09, no wording (plain, English or Portuguese "transcribe exactly, do not
    translate", OCR phrasing) changed what the model read at a given image size, only the size did."""
    if kind == "locate":
        return query + LOCATE_SUFFIX
    return query


def plan_route(query: str, crop_bbox: Optional[List[int]] = None, reuse_last: bool = False) -> dict:
    """Pick the backend and the Tier 2 image budget for this question."""
    kind = classify_query(query)
    best = best_backend()
    if best == "gpu":
        return {"kind": kind, "backend": "gpu", "tier2_backend": "gpu", "tier2_px": 1024}
    if crop_bbox:
        return {"kind": kind, "backend": best, "tier2_backend": best, "tier2_px": 1024}
    if kind == "ocr":
        return {"kind": kind, "backend": best, "tier2_backend": best, "tier2_px": config.READ_PX}
    if kind == "locate":
        return {"kind": kind, "backend": best, "tier2_backend": best, "tier2_px": config.GROUND_PX}
    if kind == "describe":
        return {"kind": kind, "backend": best, "tier2_backend": best, "tier2_px": config.SCENE_PX}
    if reuse_last:    # a follow-up on a frame the Tier 2 server already has cached beats a fresh pass on the phone
        return {"kind": kind, "backend": best, "tier2_backend": best, "tier2_px": config.SCENE_PX}
    return {"kind": kind, "backend": "edge", "tier2_backend": best, "tier2_px": config.SCENE_PX}


def query_tier2_qwen(image_path: Path, prompt: str, max_tokens: int = 150, endpoints: Optional[List[str]] = None) -> dict:
    """
    Queries Tier 2 llama-server hosting Qwen2.5-VL-3B.
    Supports cold-start 503 retry resilience, token usage tracking, and automatic endpoint fallback
    between homelab core (127.0.0.1:8085) and desktop GPU node (100.77.169.15:8085).
    """
    with open(image_path, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode("utf-8")
        
    payload = {
        "model": config.VLM_MODEL,
        "messages": [
            {
                "role": "user",
                # Image BEFORE the text: llama-server reuses its cached image tokens only when the request
                # starts the same way, so a different question about the same frame then costs ~1 s, not ~14 s.
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                    {"type": "text", "text": prompt}
                ]
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.2
    }
    
    endpoints = endpoints or tier2_endpoints()      # explicit list = benchmark one backend, no ladder
        
    last_err = None
    t0 = time.time()
    
    for endpoint in endpoints:
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # 3s connect timeout for fast fallback, 180s read timeout for host CPU prefill
                resp = requests.post(endpoint, json=payload, timeout=(3.0, 180.0))
                dur = time.time() - t0
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"].strip()
                    usage = data.get("usage", {})
                    return {
                        "status": "success",
                        "content": content,
                        "duration_sec": round(dur, 2),
                        "prompt_tokens": usage.get("prompt_tokens", 0),
                        "completion_tokens": usage.get("completion_tokens", 0),
                        "total_tokens": usage.get("total_tokens", 0),
                        "endpoint": endpoint
                    }
                elif resp.status_code == 503:
                    # Model loading or slot busy, exponential backoff
                    time.sleep(1.5 * (attempt + 1))
                    continue
                else:
                    last_err = f"HTTP {resp.status_code}: {resp.text}"
                    break
            except requests.exceptions.RequestException as e:
                last_err = str(e)
                # Network unreachable / connection refused: break to try next endpoint immediately
                break
                
    dur = time.time() - t0
    return {
        "status": "error",
        "error": last_err or "Unknown VLM query error",
        "duration_sec": round(dur, 2),
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0
    }


def synthesize_speech(text: str, language: str, out_wav_path: Path) -> dict:
    """Synthesizes speech using Kyutai Pocket-TTS (`pocket-tts generate`)."""
    if not POCKET_TTS_BIN:
        return {
            "status": "error",
            "error": "TTS unavailable: pocket-tts is not installed (set POCKET_TTS_BIN).",
            "duration_sec": 0.0,
        }
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    if language == "en":
        voice_flag = ["--voice", str(VOICE_PROFILE_EN)]
    else:
        voice_flag = ["--voice", VOICE_PROFILE_PT]

    cmd = [
        str(POCKET_TTS_BIN), "generate", "--quiet",
        "--text", text,
        *voice_flag,
        "--output-path", str(out_wav_path)
    ]
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        dur = time.time() - t0
        if proc.returncode == 0 and out_wav_path.exists():
            return {
                "status": "success",
                "wav_path": str(out_wav_path),
                "duration_sec": round(dur, 2),
                "language": language
            }
        return {"status": "error", "error": proc.stderr.strip() or proc.stdout.strip(), "duration_sec": round(dur, 2)}
    except Exception as e:
        return {"status": "error", "error": str(e), "duration_sec": round(time.time() - t0, 2)}


def set_edge_volume() -> None:
    phone_edge.volume(stream=3, level=config.EDGE_VOLUME)


# --- Spoken audio conditioning (PRJ-12-T002) ---
SPEECH_LEAD_IN_SEC = 0.25
SPEECH_PEAK = 0.7          # about -3 dBFS: audible with headroom left for the phone speaker
SPEECH_MAX_GAIN = 8.0      # about 18 dB; a larger boost would only raise hiss


def condition_wav(wav: bytes, lead_in: bool = False) -> bytes:
    """Normalise a 16-bit PCM WAV to a fixed peak and optionally prepend a lead-in silence.

    The first chunk of an answer gets the lead-in so the AAudio sink is awake before the first word; later
    chunks would only add gaps between words. Anything that is not a 16-bit PCM WAV is returned unchanged,
    so playback still works.
    """
    try:
        with wave.open(io.BytesIO(wav)) as src:
            channels, rate, width = src.getnchannels(), src.getframerate(), src.getsampwidth()
            frames = src.readframes(src.getnframes())
    except (wave.Error, EOFError):
        return wav
    if width != 2 or not frames:
        return wav
    samples = array.array("h", frames)
    if sys.byteorder == "big":
        samples.byteswap()
    peak = max(max(samples), -min(samples))
    if peak:
        gain = min(SPEECH_PEAK * 32767 / peak, SPEECH_MAX_GAIN)
        samples = array.array("h", (max(-32768, min(32767, int(s * gain))) for s in samples))
    if lead_in:
        samples = array.array("h", [0]) * int(rate * SPEECH_LEAD_IN_SEC * channels) + samples
    if sys.byteorder == "big":
        samples.byteswap()
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(2)
        dst.setframerate(rate)
        dst.writeframes(samples.tobytes())
    return out.getvalue()


def play_audio_on_edge(wav_path: Path) -> bool:
    """Pushes audio payload to S20 FE and plays it aloud via PulseAudio AAudio sink."""
    remote_wav = f"/sdcard/Download/{safe_remote_name(wav_path.name)}"
    phone_edge.push_tmp(condition_wav(wav_path.read_bytes(), lead_in=True), safe_remote_name(wav_path.name),
                        directory="/sdcard/Download")
    set_edge_volume()
    if not ensure_edge_audio():
        return False
    ok, _ = play_with_recovery(remote_wav)
    return ok


PHONE_PREFIX = "/data/data/com.termux/files/usr"
_audio_ok_until = 0.0


def edge_audio_ok() -> bool:
    """True when PulseAudio on the phone accepts connections (read-only check)."""
    out, _ = run_edge_command("timeout 4 pactl info >/dev/null 2>&1 && echo AUDIO_OK || echo AUDIO_DOWN", timeout=12)
    return out.strip().endswith("AUDIO_OK")


# Healthy = answers, has the AAudio sink, and is NOT a default.pa daemon. Termux autospawns PulseAudio with
# default.pa on any pactl/paplay call after a crash, and that config loads module-suspend-on-idle (the hang).
PULSE_HEALTHY = (
    "timeout 4 pactl info >/dev/null 2>&1 && "
    "m=$(timeout 4 pactl list modules short 2>/dev/null) && "
    "printf '%s' \"$m\" | grep -q module-aaudio-sink && "
    "! printf '%s' \"$m\" | grep -q module-suspend-on-idle"
)


def ensure_edge_audio(force: bool = False) -> bool:
    """Make sure the phone can play sound; restart a hung PulseAudio (alive but refusing connections) or an
    autospawned default.pa one (see PULSE_HEALTHY).

    A plain `pulseaudio --start` does nothing when the old daemon is hung ("Daemon already running"),
    so recovery is: hard kill, remove the stale pid file, start a minimal daemon (only the unix socket and the
    AAudio sink; the default config also loads module-suspend-on-idle, which closes the AAudio stream when idle
    and was followed by hangs). Cached for 60 s.
    """
    global _audio_ok_until
    if not force and time.time() < _audio_ok_until:
        return True
    check = f"{{ {PULSE_HEALTHY}; }}"                  # a hung daemon answers "Timeout" after a long wait
    recover = (
        "pkill -9 pulseaudio; sleep 1; "
        f"find {PHONE_PREFIX}/tmp -maxdepth 2 -path '*/pulse-*/pid' -delete; "
        "pulseaudio -n --daemonize=yes --exit-idle-time=-1 --load=module-native-protocol-unix "
        "--load=module-aaudio-sink; sleep 2"
    )
    out, _ = run_edge_command(f"{check} || {{ {recover}; }}; {check} && echo AUDIO_OK || echo AUDIO_DOWN", timeout=45)
    ok = out.strip().endswith("AUDIO_OK")
    _audio_ok_until = time.time() + 60 if ok else 0.0
    return ok


def _play_wav_on_edge(remote_wav: str) -> Tuple[bool, str]:
    """Play with paplay and judge by its EXIT CODE (stdout text is not evidence of sound)."""
    out, _ = run_edge_command(f"timeout 20 paplay {shlex.quote(remote_wav)} 2>&1; echo RC=$?", timeout=25)
    lines = out.strip().splitlines()
    ok = bool(lines) and lines[-1].strip() == "RC=0"
    detail = "\n".join(l for l in lines if not l.startswith("RC=")).strip()
    return ok, detail


def play_with_recovery(remote_wav: str) -> Tuple[bool, str]:
    """paplay; on failure force a PulseAudio restart and try once more. A daemon can answer the health check while
    its AAudio sink is stuck (2026-10-14 09:46, after ~8 h idle), so a failed play is the real signal."""
    ok, detail = _play_wav_on_edge(remote_wav)
    if ok:
        return ok, detail
    if ensure_edge_audio(force=True):
        ok, retry_detail = _play_wav_on_edge(remote_wav)
        if ok:
            return ok, retry_detail
        detail = retry_detail or detail
    return False, detail


def tts_available() -> bool:
    """True when the configured voice backend can speak right now."""
    mode = config.TTS_MODE
    if mode == "off":
        return False
    if mode == "host":
        return bool(POCKET_TTS_BIN)
    if mode == "dell" and speech_service_up():
        return True
    out, _ = run_edge_command(f"command -v {shlex.quote(config.EDGE_TTS_BIN)}", timeout=10)
    return out.startswith("/")


def ensure_edge_tts_server() -> bool:
    """Make sure `pocket-tts serve` is answering on the phone, starting it when it is down."""
    port = config.EDGE_TTS_PORT
    health = f"curl -fsS -m 2 http://127.0.0.1:{port}/health >/dev/null 2>&1"
    start = (
        f"HF_HUB_DISABLE_XET=1 nohup {shlex.quote(config.EDGE_TTS_BIN)} serve --host 127.0.0.1 "
        f"--port {port} --default-voice {shlex.quote(config.EDGE_VOICE_EN)} --quantize "
        f"> {shlex.quote(config.EDGE_TTS_LOG)} 2>&1 < /dev/null &"
    )
    cmd = (
        f"{health} || {{ {start} for i in $(seq 1 40); do {health} && break; sleep 1; done; }}; "
        f"{health} && echo UP || echo DOWN"
    )
    out, _ = run_edge_command(cmd, timeout=60)
    lines = out.strip().splitlines()
    return bool(lines) and lines[-1].strip() == "UP"


def _warm_synth_command(text: str, language: str, remote_wav: str) -> str:
    """curl against the resident server. --form-string keeps "@file" / "<file" in text literal."""
    argv = ["curl", "-sS", "-m", "90", "-X", "POST", f"http://127.0.0.1:{config.EDGE_TTS_PORT}/tts",
            "--form-string", f"text={text}"]
    if language != "en":
        argv += ["--form-string", f"voice_url={config.EDGE_VOICE_PT}"]
    quoted = " ".join(shlex.quote(a) for a in argv)
    return f"{quoted} -o {shlex.quote(remote_wav)} && test -s {shlex.quote(remote_wav)} && echo SYNTH_OK"


def speak_on_edge(text: str, language: str) -> dict:
    """Synthesize with pocket-tts on the S20 FE (resident server, CLI as fallback) and play it with paplay."""
    voice = config.EDGE_VOICE_EN if language == "en" else config.EDGE_VOICE_PT
    remote_wav = f"{EDGE_TERMUX_HOME}/tts_{int(time.time() * 1000)}.wav"
    t0 = time.time()
    where = None
    out = ""
    if config.TTS_WARM and ensure_edge_tts_server():
        out, _ = run_edge_command(_warm_synth_command(text, language, remote_wav), timeout=90)
        where = "s20-warm" if "SYNTH_OK" in out else None
    if where is None:
        # HF_HUB_DISABLE_XET: the Rust hf_xet downloader is not built in Termux; plain HTTP works.
        synth = (
            f"HF_HUB_DISABLE_XET=1 {shlex.quote(config.EDGE_TTS_BIN)} generate --quiet --text {shlex.quote(text)} "
            f"--voice {shlex.quote(voice)} --output-path {shlex.quote(remote_wav)} "
            f"&& test -s {shlex.quote(remote_wav)} && echo SYNTH_OK"
        )
        out, _ = run_edge_command(synth, timeout=90)
        if "SYNTH_OK" not in out:
            return {"status": "error", "played": False, "language": language,
                    "duration_sec": round(time.time() - t0, 2),
                    "error": (out or "no output from pocket-tts on the S20")[-300:]}
        where = "s20"
    synth_dur = time.time() - t0

    if not ensure_edge_audio():
        run_edge_command(f"rm -f {shlex.quote(remote_wav)}", timeout=10)
        return {"status": "error", "played": False, "language": language, "duration_sec": round(synth_dur, 2),
                "where": where, "error": "phone audio (PulseAudio) is down and could not be restarted"}
    set_edge_volume()
    played, detail = play_with_recovery(remote_wav)
    run_edge_command(f"rm -f {shlex.quote(remote_wav)}", timeout=10)
    result = {"status": "success" if played else "error", "played": played, "language": language,
              "duration_sec": round(synth_dur, 2), "where": where}
    if not played:
        result["error"] = detail or "paplay failed on the phone"
    return result


def split_for_speech(text: str, first_max: int = 9, rest_max: int = 11) -> List[str]:
    """Short first chunk (audio starts early), then clause-sized chunks; every word is kept in order."""
    chunks: List[str] = []
    cur: List[str] = []
    limit = first_max
    for w in text.split():
        cur.append(w)
        if (w.endswith((",", ".", "!", "?", ";", ":")) and len(cur) >= 4) or len(cur) >= limit:
            chunks.append(" ".join(cur))
            cur, limit = [], rest_max
    if cur:
        if chunks and len(cur) < 3:
            chunks[-1] += " " + " ".join(cur)
        else:
            chunks.append(" ".join(cur))
    return chunks


def _speak_chunked(text: str, language: str, produce, cleanup, where: str) -> dict:
    """Produce chunk N+1 while chunk N plays on the phone, so audio starts after the first chunk only.

    `produce(chunk, i)` returns (remote_wav, ok); `cleanup(remote_wav)` deletes it on the phone. A result without
    "first_audio_sec" and with status "error" and played False means the FIRST chunk never got produced: the caller
    may fall back to another voice path.
    """
    t0 = time.time()
    chunks = split_for_speech(text)
    ready: "queue.Queue" = queue.Queue()

    def producer() -> None:
        try:
            for i, chunk in enumerate(chunks):
                wav, ok = produce(chunk, i)
                ready.put((wav, ok))
                if not ok:
                    break
        finally:
            ready.put(None)         # a raising produce must not leave the consumer blocked on get()

    worker = threading.Thread(target=producer, daemon=True)
    worker.start()
    first_audio = None
    played_any = False
    audio_error = ""
    while True:
        item = ready.get()
        if item is None:
            break
        wav, ok = item
        if not ok:
            break
        if first_audio is None:
            if not ensure_edge_audio():
                audio_error = "phone audio (PulseAudio) is down and could not be restarted"
                cleanup(wav)
                break
            first_audio = time.time() - t0
            set_edge_volume()
        ok, detail = play_with_recovery(wav)
        played_any = played_any or ok
        if not ok and not audio_error:
            audio_error = detail or "paplay failed on the phone"
        cleanup(wav)
    worker.join(timeout=60)
    if audio_error and first_audio is None:
        return {"status": "error", "played": False, "language": language, "error": audio_error,
                "duration_sec": round(time.time() - t0, 2), "where": where}
    if first_audio is None:
        return {"status": "error", "played": False, "language": language, "where": where,
                "duration_sec": round(time.time() - t0, 2), "error": "the first chunk could not be synthesized"}
    result = {"status": "success" if played_any else "error", "played": played_any, "language": language,
              "duration_sec": round(time.time() - t0, 2), "first_audio_sec": round(first_audio, 2), "where": where}
    if not played_any:
        result["error"] = audio_error or "paplay failed on the phone"
    return result


def speak_on_edge_chunked(text: str, language: str) -> dict:
    """Synthesize chunk N+1 on the phone while chunk N is playing (resident pocket-tts on the S20)."""
    if not ensure_edge_tts_server():
        return speak_on_edge(text, language)
    stamp = int(time.time() * 1000)

    def produce(chunk: str, i: int):
        wav = f"{EDGE_TERMUX_HOME}/tts_{stamp}_{i}.wav"
        out, _ = run_edge_command(_warm_synth_command(chunk, language, wav), timeout=90)
        return wav, "SYNTH_OK" in out

    res = _speak_chunked(text, language, produce,
                         lambda wav: run_edge_command(f"rm -f {shlex.quote(wav)}", timeout=10), "s20-warm-chunked")
    if res["status"] == "error" and "first_audio_sec" not in res and "PulseAudio" not in res.get("error", ""):
        return speak_on_edge(text, language)        # the first chunk never synthesized: use the single-shot path
    return res


# ---------------------------------------------------------------- ambient-speech on the Dell (Phases E and F)

def _speech_headers() -> dict:
    return {"Authorization": f"Bearer {config.SPEECH_TOKEN}"} if config.SPEECH_TOKEN else {}


def speech_service_up() -> bool:
    try:
        return requests.get(f"{config.SPEECH_URL}/health", timeout=2).status_code == 200
    except Exception:
        return False


def synthesize_on_dell(text: str, language: str) -> Optional[bytes]:
    """WAV bytes from ambient-speech (built-in default voices), or None."""
    try:
        r = requests.post(f"{config.SPEECH_URL}/tts", json={"text": text, "language": "pt" if language == "pt" else "en"},
                          headers=_speech_headers(), timeout=60)
    except Exception:
        return None
    return r.content if r.status_code == 200 and r.content[:4] == b"RIFF" else None


def prewarm_speech(model: str, wait: bool = False) -> None:
    """Ask ambient-speech to load `model` (tts-en, tts-pt, stt) now, so it is ready when needed. Never raises.

    Nothing is resident on the Dell (each voice costs about 1 GB): the voice loads (~7 s) while the image is being
    analysed, and Whisper while the user is still talking. Voice warm-ups only apply in AMBIENT_TTS_MODE=dell.
    """
    if model.startswith("tts-") and config.TTS_MODE != "dell":
        return                                  # the voice is made elsewhere; Whisper always runs on the Dell

    def _go() -> None:
        try:
            requests.post(f"{config.SPEECH_URL}/warm", json={"model": model}, headers=_speech_headers(), timeout=3)
        except Exception:
            pass

    if wait:
        _go()
    else:
        threading.Thread(target=_go, daemon=True).start()


def transcribe_on_dell(wav: bytes, language: str = "auto") -> dict:
    """Speech to text with Whisper on the Dell. The first call after idle loads the model (a few seconds)."""
    try:
        r = requests.post(f"{config.SPEECH_URL}/stt?language={language}", data=wav,
                          headers={**_speech_headers(), "Content-Type": "audio/wav"}, timeout=120)
        if r.status_code != 200:
            return {"status": "error", "error": f"ambient-speech answered HTTP {r.status_code}"}
        res = r.json()
    except Exception as err:
        return {"status": "error", "error": f"ambient-speech unavailable: {err}"}
    res["status"] = "success"
    return res


def _push_wav_to_edge(wav: bytes, name: str, lead_in: bool = False) -> Optional[str]:
    """Push into /data/local/tmp through phone-manager; deleted after playing."""
    safe_name = safe_remote_name(name)
    try:
        phone_edge.push_tmp(condition_wav(wav, lead_in), safe_name, timeout=30)
    except Exception:
        return None
    return f"/data/local/tmp/{safe_name}"


def _remove_on_edge(remote: str) -> None:
    try:
        phone_edge.remove_tmp(remote, timeout=10)
    except Exception:
        pass


def speak_via_dell(text: str, language: str) -> dict:
    """Synthesize each chunk on the Dell, push it to the phone and play it while the next one is synthesized."""
    stamp = int(time.time() * 1000)

    def produce(chunk: str, i: int):
        wav = synthesize_on_dell(chunk, language)
        remote = _push_wav_to_edge(wav, f"ambient_tts_{stamp}_{i}.wav", lead_in=i == 0) if wav else None
        return remote, remote is not None

    return _speak_chunked(text, language, produce, _remove_on_edge, "dell")


def _speak_edge(text: str, language: str) -> dict:
    if config.TTS_WARM and len(text.split()) > 9:
        return speak_on_edge_chunked(text, language)
    return speak_on_edge(text, language)


def speak(text: str, language: str) -> dict:
    """Speak `text` according to AMBIENT_TTS_MODE (dell | edge | host | off)."""
    mode = config.TTS_MODE
    if mode == "off":
        return {"status": "disabled", "played": False, "language": language}
    if mode == "host":
        wav = BENCHMARK_DIR / f"ambient_speech_{int(time.time() * 1000)}.wav"
        res = synthesize_speech(text, language, wav)
        res["played"] = bool(res.get("status") == "success" and play_audio_on_edge(wav))
        return res
    if mode == "dell":
        if speech_service_up():
            res = speak_via_dell(text, language)
            if "first_audio_sec" in res or "PulseAudio" in res.get("error", ""):
                return res                  # spoke, or the phone cannot play anything: another voice won't help
        res = _speak_edge(text, language)
        res["fallback_from"] = "dell"
        return res
    return _speak_edge(text, language)


def play_listen_cue() -> bool:
    """Short beep on the phone before the mic opens (best effort: a failed cue never blocks /listen)."""
    import listen
    remote = _push_wav_to_edge(listen.cue_wav(), "ambient_listen_cue.wav")
    if not remote:
        return False
    try:
        set_edge_volume()
        if not ensure_edge_audio():
            return False
        ok, _ = play_with_recovery(remote)
        return ok
    except Exception:
        return False
    finally:
        _remove_on_edge(remote)


def listen_and_answer(answer: bool = True, language: str = "auto", source: str = "camera",
                      play_audio: bool = True, max_sec: float = 12.0) -> dict:
    """Push-to-talk: one utterance from the phone mic -> Whisper on the Dell -> (optionally) the ambient answer.

    Half-duplex: the mic is closed before anything is spoken. Audio stays in memory and is never returned.
    """
    import listen

    t0 = time.time()
    prewarm_speech("stt")                     # Whisper loads while the user is talking
    if play_audio:
        play_listen_cue()                    # beep before the mic opens
    cap = listen.capture_utterance(max_sec=max_sec)
    out: dict = {"capture": {k: cap.get(k) for k in ("reason", "speech_sec", "total_sec")}}
    if not cap.get("wav"):
        out["status"] = "no_speech"
        if play_audio:
            speak("Sorry, I did not hear a question." if language != "pt" else "Desculpe, não ouvi a pergunta.",
                  "pt" if language == "pt" else "en")
        return out
    stt = transcribe_on_dell(cap["wav"], language)
    out["transcript"] = stt
    if stt.get("status") != "success" or not str(stt.get("text", "")).strip():
        out["status"] = "error" if stt.get("status") != "success" else "empty_transcript"
        return out
    if answer:
        lang = stt.get("language") if stt.get("language") in ("en", "pt") else None
        out["answer"] = execute_ambient_cycle(query=stt["text"], source=source, lang=lang, play_audio=play_audio,
                                              crop_bbox=None, reuse_last_frame=False)
    out["status"] = "success"
    out["total_sec"] = round(time.time() - t0, 2)
    return out


_last_frame: Optional[Tuple[Path, float]] = None
_last_frame_source: Optional[str] = None


def acquire_frame(source: str, reuse_last: bool = False) -> Path:
    """Capture a frame, or (opt-in) re-use the previous one from the same source for a follow-up question."""
    global _last_frame, _last_frame_source
    if (reuse_last and _last_frame is not None and _last_frame_source == source
            and time.time() - _last_frame[1] <= config.LAST_FRAME_TTL_SEC and _last_frame[0].exists()):
        return _last_frame[0]
    path = optical_ingestion.acquire_image(source)
    _last_frame, _last_frame_source = (path, time.time()), source
    return path


def speech_excerpt(text: str, max_words: int = 28) -> str:
    """What to say aloud: the first sentence (two if it is very short), cut at max_words. Plain text, no markdown."""
    clean = re.sub(r"[\*#_`]", "", text or "").strip()
    if not clean:
        return ""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", clean) if s]
    out = sentences[0]
    if len(out.split()) < 4 and len(sentences) > 1:
        out = f"{out} {sentences[1]}"
    words = out.split()
    return " ".join(words[:max_words]) if len(words) > max_words else out


def execute_ambient_cycle(
    query: str,
    source: str = "camera",
    lang: str = None,
    play_audio: bool = True,
    crop_bbox: Optional[List[int]] = None,
    reuse_last_frame: bool = False
) -> dict:
    """
    Executes an end-to-end ambient companion cycle:
    1. Thermal / reachability check of the S20 FE
    2. Route (no model involved): GPU desktop when awake; otherwise by question shape.
       yes/no questions start on the phone (SmolVLM, one pass); reading, locating and
       open-ended questions go straight to the Dell (768 px scenes, 768 px reading).
    3. Optical ingestion, RoI crop and visual token budgeting
    4. Phone answer, escalated only when it is empty, hedged or not a yes/no
    5. Tier 2 call (the "let me look closer" cue is spoken while it runs)
    6. Voice on the S20 FE
    """
    cycle_start = time.time()
    if lang is None:
        lang = detect_language(query)
    if play_audio:
        prewarm_speech("tts-pt" if lang == "pt" else "tts-en")   # the voice loads while the image is analysed

    print(f"\n=======================================================")
    print(f" Ambient Multimodal Companion Cycle")
    print(f"=======================================================")
    print(f"• Query      : \"{query}\"")
    print(f"• Source     : {source}")
    print(f"• Language   : {lang.upper()}")
    if crop_bbox:
        print(f"• RoI Crop   : {crop_bbox} (Optical Macro Zoom)")

    # Step 0: Check Edge Device Thermal State
    phase: Dict[str, float] = {}
    t_phase = time.time()
    temp_c = get_edge_temperature()
    phase["thermal"] = round(time.time() - t_phase, 2)
    if temp_c is None:
        print("🚨 EDGE UNREACHABLE: cannot read S20 FE temperature over ADB. Aborting (fail closed).")
        return {"status": "aborted_edge_unreachable", "phone_manager": PHONE_MANAGER_SOCKET}
    print(f"• Edge Temp  : {temp_c:.1f}°C (Threshold: {MAX_SAFE_TEMP_C}°C)")
    if temp_c >= MAX_SAFE_TEMP_C:
        print(f"🚨 THERMAL CIRCUIT BREAKER: Edge temperature {temp_c:.1f}°C exceeds threshold! Aborting.")
        return {"status": "aborted_thermal", "temp_c": temp_c}

    plan = plan_route(query, crop_bbox, reuse_last=reuse_last_frame)
    print(f"• Route      : {plan['kind']} -> {plan['backend']} (Tier 2 image {plan['tier2_px']}px)")

    # Step 1: Optical Acquisition
    print(f"\n📷 [Optical Ingestion] Acquiring frame from source: '{source}'...")
    t0_opt = time.time()
    raw_img = acquire_frame(source, reuse_last_frame)
    opt_dur = round(time.time() - t0_opt, 2)
    phase["acquire"] = opt_dur
    print(f"   ✓ Acquired: {raw_img.name} ({opt_dur}s)")

    t_phase = time.time()
    tier2_img_local = BENCHMARK_DIR / f"daemon_tier2_{plan['tier2_px']}px_{raw_img.stem}.jpg"
    _, tier2_meta = optical_ingestion.prepare_budgeted_image(
        raw_img, plan["tier2_px"], tier2_img_local, crop_bbox=crop_bbox)
    phase["prepare"] = round(time.time() - t_phase, 2)

    telemetry = {
        "query": query,
        "language": lang,
        "route": plan,
        "optical_source": source,
        "image_file": str(raw_img),
        "optical_acquisition_sec": opt_dur,
        "temp_start_c": temp_c,
        "crop_applied": tier2_meta.get("crop_applied", False),
        "crop_info": tier2_meta.get("crop_info"),
        "canvas_size": [tier2_meta.get("original_width"), tier2_meta.get("original_height")],
        "grounding_matches": [],
        "steps": [{"step": "Route", "decision": plan}],
        "resolution_tier": "",
        "final_answer": "",
        "total_latency_sec": 0.0
    }

    final_answer = ""
    escalated = False

    if plan["backend"] == "edge":
        # Yes/no question: one SmolVLM pass on the phone. No self-critique call; the answer is
        # checked by needs_escalation() (empty, hedged, or not a yes/no), which costs nothing.
        edge_img_local = BENCHMARK_DIR / f"daemon_edge_384px_{raw_img.stem}.jpg"
        optical_ingestion.prepare_budgeted_image(raw_img, 384, edge_img_local, crop_bbox=crop_bbox)
        edge_remote_name = safe_remote_name(f"edge_frame_{raw_img.stem}.jpg")
        push_frame_to_edge(edge_img_local, edge_remote_name)

        print("\n🔍 [Edge] Running SmolVLM-256M on Snapdragon 865...")
        p1_res = query_edge_smolvlm(edge_remote_name, query, max_tokens=25)
        print(f"   ✓ Edge Output: \"{p1_res['text']}\" ({p1_res['duration_sec']}s)")
        telemetry["steps"].append({"step": "Edge_Answer", "result": p1_res})
        if needs_escalation(p1_res["text"]):
            escalated = True
            print("\n⚠️  [Escalating to Tier 2] Edge answer was empty, hedged or not a yes/no.")
        else:
            print("\n✅ [Resolved at Edge] Zero homelab egress.")
            telemetry["resolution_tier"] = "Tier 1 (Edge On-Device)"
            final_answer = p1_res["text"]

    if not final_answer:
        t2 = plan["tier2_backend"]
        if t2 == "gpu":
            telemetry["resolution_tier"] = "Tier 2 (GPU)"
        elif escalated:
            telemetry["resolution_tier"] = f"Tier 2 (Escalation via {t2.capitalize()})"
        elif t2 == "satellite":
            telemetry["resolution_tier"] = "Tier 2 (Satellite)"
        else:
            telemetry["resolution_tier"] = "Tier 2 (Direct)"

        # A slow Tier 2 (CPU) gets a spoken cue, but only once it has really taken CUE_DELAY_SEC: a fast or
        # cached answer must not wait for a cue to finish playing.
        cue_thread = None
        cue_timer = None
        if play_audio and plan["tier2_backend"] != "gpu":
            cue_text = "Let me look closer." if lang == "en" else "Deixe-me olhar com mais atenção."
            cue_holder: dict = {}

            def start_cue() -> None:
                print(f"   🗣️  [Voice Cue]: \"{cue_text}\"")
                cue_holder["t"] = threading.Thread(target=speak, args=(cue_text, lang), daemon=True)
                cue_holder["t"].start()

            cue_timer = threading.Timer(config.CUE_DELAY_SEC, start_cue)
            cue_timer.daemon = True
            cue_timer.start()

        print(f"   🏠 Querying Tier 2 llama-server ({plan['tier2_px']}px, backend {plan['tier2_backend']})...")
        t_phase = time.time()
        t2_res = query_tier2_qwen(tier2_img_local, prompt_for(plan["kind"], query), max_tokens=150)
        phase["tier2"] = round(time.time() - t_phase, 2)
        if cue_timer is not None:
            cue_timer.cancel()
            cue_thread = cue_holder.get("t")
            if cue_thread is not None:
                cue_thread.join(timeout=30)
        final_answer = t2_res.get("content", "")
        print(f"   ✓ Tier 2 Output: \"{final_answer}\" ({t2_res.get('duration_sec')}s | {t2_res.get('prompt_tokens', 0)} in, {t2_res.get('completion_tokens', 0)} out)")
        telemetry["steps"].append({"step": "Tier_2_Inference", "result": t2_res})

        telemetry["grounding_matches"] = optical_ingestion.parse_grounding_coordinates(
            final_answer,
            orig_w=tier2_meta.get("original_width", 1000),
            orig_h=tier2_meta.get("original_height", 1000),
            crop_info=tier2_meta.get("crop_info"),
            model_size=optical_ingestion.qwen_input_size(
                tier2_meta.get("processed_width", 1000), tier2_meta.get("processed_height", 1000))
        )

    telemetry["final_answer"] = final_answer
    
    # Step 3: Pocket-TTS Audio Synthesis
    if play_audio and final_answer:
        speech_text = speech_excerpt(final_answer, config.SPEAK_MAX_WORDS)
        
        print(f"\n🎵 [Voice] Speaking via Pocket-TTS ({lang.upper()}, mode={config.TTS_MODE})...")
        print(f"   Speech Prompt: \"{speech_text}\"")
        t_phase = time.time()
        speech = speak(speech_text, lang)
        phase["speech"] = round(time.time() - t_phase, 2)
        telemetry["steps"].append({"step": "Speech", "result": speech})
        if speech.get("played"):
            print(f"   ✓ Spoken on the S20 FE at volume {config.EDGE_VOLUME}/15.")

    t_phase = time.time()
    telemetry["temp_end_c"] = get_edge_temperature()
    phase["final_temp"] = round(time.time() - t_phase, 2)
    for key in ("thermal", "acquire", "prepare", "tier2", "speech"):
        phase.setdefault(key, 0.0)              # phases that did not run (no speech, edge answer, ...)
    telemetry["phase_sec"] = phase
    telemetry["total_latency_sec"] = round(time.time() - cycle_start, 2)
    end_temp = f"{telemetry['temp_end_c']:.1f}°C" if telemetry["temp_end_c"] is not None else "n/a"
    print(f"\n🎉 [Cycle Complete] Total Latency: {telemetry['total_latency_sec']}s | End Temp: {end_temp}")
    return telemetry


def main():
    parser = argparse.ArgumentParser(description="Ambient Multimodal Desktop Companion Daemon (PRJ-12 / ADR-42)")
    parser.add_argument("--query", "-q", type=str, default="Describe what is on the desk in 15 words.", help="User question or trigger prompt")
    parser.add_argument("--source", "-s", type=str, default="camera", help="Optical source: 'camera', 'droidcam', 'http://...', 'rtsp://...', or '/path/to/file'")
    parser.add_argument("--lang", "-l", type=str, choices=["en", "pt"], default=None, help="Language override (en or pt)")
    parser.add_argument("--crop-bbox", "--crop", nargs=4, type=int, default=None, metavar=("YMIN", "XMIN", "YMAX", "XMAX"), help="Normalized RoI crop [ymin xmin ymax xmax] (0-1000)")
    parser.add_argument("--no-audio", action="store_true", help="Skip speech synthesis and playback")
    parser.add_argument("--json", action="store_true", help="Output telemetry in JSON format")
    args = parser.parse_args()
    
    res = execute_ambient_cycle(
        query=args.query,
        source=args.source,
        lang=args.lang,
        play_audio=not args.no_audio,
        crop_bbox=args.crop_bbox
    )
    
    if args.json:
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
