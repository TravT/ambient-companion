#!/usr/bin/env python3
"""
Environment-driven settings for the ambient companion (PRJ-12 / ADR-42).

Defaults reproduce the original host behaviour, so the CLI keeps working on the
Dell unchanged. The container overrides them through the Nomad job `env` block.
"""

import os
import shutil
from pathlib import Path
from typing import List, Optional

# --- Data layout (host: /home/tlima/Enterprise_Hub/data, container: /data) ---
DATA_DIR = Path(os.getenv("AMBIENT_DATA_DIR", "/home/tlima/Enterprise_Hub/data"))
BENCHMARK_DIR = Path(os.getenv("AMBIENT_BENCHMARK_DIR", str(DATA_DIR / "media/merged/vision/benchmark")))
VALIDATION_DIR = Path(os.getenv("AMBIENT_VALIDATION_DIR", str(DATA_DIR / "media/merged/vision/validation")))
DROPZONE_DIR = Path(os.getenv("AMBIENT_DROPZONE_DIR", str(DATA_DIR / "dropzone/files")))

# --- Edge device (S20 FE) reached through phone-manager's typed Unix-socket API ---
PHONE_MANAGER_SOCKET = os.getenv("PHONE_MANAGER_SOCKET", "/run/phone-manager/phone.sock")
# Legacy microphone streaming still uses these until it has a streaming phone-manager operation.
ADB_GATEWAY_HOST = os.getenv("ADB_GATEWAY_HOST", "127.0.0.1")
DEVICE_TARGET = os.getenv("S20_DEVICE_TARGET", "100.115.165.41:5555")
EDGE_TERMUX_UID = os.getenv("EDGE_TERMUX_UID", "u0_a356")
EDGE_TERMUX_HOME = "/data/data/com.termux/files/home"
EDGE_MODEL = os.getenv("EDGE_MODEL", "models/SmolVLM-256M-Instruct-Q8_0.gguf")
EDGE_MMPROJ = os.getenv("EDGE_MMPROJ", "models/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf")
MAX_SAFE_TEMP_C = float(os.getenv("MAX_SAFE_TEMP_C", "40.0"))
DROIDCAM_URL = os.getenv("DROIDCAM_URL", "http://100.115.165.41:4747/cam/1/frame.jpg")

# --- Tier 2 (llama-server hosting Qwen2.5-VL) ---
LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8085/v1/chat/completions")
def parse_url_list(raw: str) -> List[str]:
    """Comma separated URLs -> ordered list without blanks or duplicates."""
    seen: List[str] = []
    for part in raw.split(","):
        part = part.strip()
        if part and part not in seen:
            seen.append(part)
    return seen


# The RTX 5070 desktop is one dual-boot rig with two tailnet identities; only one OS side is online at a time.
# Probed in this order: Omarchy (100.102.231.37), then Windows (100.77.169.15). FALLBACK_LLAMA_SERVER_URL is kept
# as the single-URL override from before the Omarchy side existed.
GPU_SERVER_URLS = parse_url_list(
    os.getenv("FALLBACK_LLAMA_SERVER_URLS")
    or os.getenv("FALLBACK_LLAMA_SERVER_URL")
    or "http://100.102.231.37:8085/v1/chat/completions,http://100.77.169.15:8085/v1/chat/completions"
)
FALLBACK_LLAMA_SERVER_URL = GPU_SERVER_URLS[0] if GPU_SERVER_URLS else ""
VLM_MODEL = os.getenv("VLM_MODEL", "qwen3vl:2b")
# The fallback URL is the RTX 5070 desktop. It is used FIRST when it answers /health (it is awake),
# and never woken by the companion (the owner decides when it runs).
PREFER_GPU = os.getenv("AMBIENT_PREFER_GPU", "1") == "1"
# MateBook satellite (omarchy-station): native llama-server on the tailnet (satellite_vlm role), about 2x
# the Dell's speed (512 px in 14 s against 31 s). Used before the Dell when its /health answers; set
# SATELLITE_LLAMA_SERVER_URL="" to disable. It is never woken by the companion.
SATELLITE_LLAMA_SERVER_URL = os.getenv(
    "SATELLITE_LLAMA_SERVER_URL", "http://100.105.6.62:8090/v1/chat/completions"
)
GPU_PROBE_TTL_SEC = float(os.getenv("AMBIENT_GPU_PROBE_TTL", "15"))
# Longest side sent to Tier 2 on the Dell CPU (prefill is ~10 visual tokens/s, so cost ~ pixels):
# scenes 512 px (~30 s), reading 768 px (~55 s), crops up to 1024 px native. The GPU always gets 1024.
SCENE_PX = int(os.getenv("AMBIENT_SCENE_PX", "512"))
# llama-server --image-min-tokens on every Tier 2 backend (Dell job, satellite service): it decides how the
# image is resized before the model sees it, which the grounding coordinates are relative to.
VLM_IMAGE_MIN_TOKENS = int(os.getenv("VLM_IMAGE_MIN_TOKENS", "256"))
READ_PX = int(os.getenv("AMBIENT_READ_PX", "768"))
# Locate questions (boxes, click targets) need the full 1024 px: measured click error on a mock page with known
# positions was 7-60 px at 512, 10-173 px at 768 and 0-6 px at 1024.
GROUND_PX = int(os.getenv("AMBIENT_GROUND_PX", "1024"))

# --- Voice ---
# dell: the ambient-speech service on the Dell synthesizes (default voices), the phone only plays; falls back to
#       edge when the service is down. About 1 GB of Dell RAM per loaded voice.
# edge: pocket-tts runs on the S20 FE (Termux) and plays through paplay (PRJ-12 Phase 10). The live job sets this
#       (owner decision 2026-10-14: the Dell has ~1 GB free; push-to-talk still uses Whisper on the Dell)
# host: synthesize here with POCKET_TTS_BIN, push the WAV to the phone (dev CLI on the Dell)
# off:  never speak
TTS_MODE = os.getenv("AMBIENT_TTS_MODE", "dell").lower()
EDGE_TTS_BIN = os.getenv("EDGE_TTS_BIN", "pocket-tts")
EDGE_VOICE_EN = os.getenv(
    "EDGE_VOICE_EN", f"{EDGE_TERMUX_HOME}/voices/voice_profile_user_optionB_full25s.safetensors"
)
EDGE_VOICE_PT = os.getenv("EDGE_VOICE_PT", "rafael")
# Keep the pocket-tts model resident on the phone (about 0.9 GB RAM): a short phrase takes ~2 s
# instead of ~8 s because torch and the weights are not reloaded on every call.
TTS_WARM = os.getenv("AMBIENT_TTS_WARM", "1") == "1"
EDGE_TTS_PORT = int(os.getenv("EDGE_TTS_PORT", "8765"))
EDGE_TTS_LOG = os.getenv("EDGE_TTS_LOG", f"{EDGE_TERMUX_HOME}/tts-serve.log")
# Media-stream volume on the S20 (Android stream 3, 0-15) for spoken output and the listen cue.
EDGE_VOLUME = max(0, min(15, int(os.getenv("AMBIENT_EDGE_VOLUME", "5"))))
# Host mode only (the slim container image ships without pocket-tts):
POCKET_TTS_BIN: Optional[str] = (
    os.getenv("POCKET_TTS_BIN")
    or shutil.which("pocket-tts")
    or (str(DATA_DIR.parent / ".venv/bin/pocket-tts")
        if (DATA_DIR.parent / ".venv/bin/pocket-tts").exists() else None)
)
VOICE_PROFILE_EN = Path(os.getenv(
    "VOICE_PROFILE_EN", str(BENCHMARK_DIR / "voice_profile_user_optionB_full25s.safetensors")
))
VOICE_PROFILE_PT = os.getenv("VOICE_PROFILE_PT", "rafael")

# --- HTTP service ---
SERVE_HOST = os.getenv("AMBIENT_HOST", "127.0.0.1")
SERVE_PORT = int(os.getenv("AMBIENT_PORT", "8089"))
# Bearer token for POST /mcp. Empty disables auth (loopback-only use).
API_TOKEN = os.getenv("AMBIENT_API_TOKEN", "")
# JSONL audit trail: one record per companion request (MCP request or POST /listen). Empty disables it.
_audit_log = os.getenv("AMBIENT_AUDIT_LOG", "").strip()
AUDIT_LOG: Optional[Path] = Path(_audit_log) if _audit_log else None

# --- ambient-speech (TTS/STT on the Dell, loopback) ---
SPEECH_URL = os.getenv("AMBIENT_SPEECH_URL", "http://127.0.0.1:8091").rstrip("/")
SPEECH_TOKEN = os.getenv("AMBIENT_SPEECH_TOKEN") or API_TOKEN
# Seconds a tool call waits for the camera/ADB before answering "busy".
HARDWARE_LOCK_TIMEOUT_SEC = float(os.getenv("AMBIENT_LOCK_TIMEOUT", "240"))

# --- Follow-ups and spoken answers ---
# The "let me look closer" cue is spoken only if Tier 2 has not answered after this many seconds.
CUE_DELAY_SEC = float(os.getenv("AMBIENT_CUE_DELAY", "3.0"))
# A follow-up on the same frame can skip the capture and re-use the Tier 2 server's image cache.
LAST_FRAME_TTL_SEC = float(os.getenv("AMBIENT_LAST_FRAME_TTL", "60"))
# Spoken answers: the first sentence, cut at this many words (the full answer is still returned as text).
SPEAK_MAX_WORDS = int(os.getenv("AMBIENT_SPEAK_MAX_WORDS", "28"))

# --- Safety and housekeeping ---
RETENTION_DAYS = float(os.getenv("AMBIENT_RETENTION_DAYS", "7"))


def allowed_dirs() -> Optional[List[Path]]:
    """Directories the `file` optical source may read.

    None means unrestricted (host CLI default). The container sets
    AMBIENT_ALLOWED_DIRS (colon separated) so agents cannot read other paths.
    """
    raw = os.getenv("AMBIENT_ALLOWED_DIRS", "").strip()
    if not raw:
        return None
    return [Path(p).expanduser().resolve() for p in raw.split(":") if p.strip()]


def adb_base() -> List[str]:
    """Argument prefix for every adb call against the edge device."""
    return ["adb", "-H", ADB_GATEWAY_HOST, "-s", DEVICE_TARGET]
