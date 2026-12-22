"""Model registry and ports. Everything runs inside ONE GPU container."""

import os

ASR_PORT = 8101
TTS_PORT = 8102  # Kokoro
QWEN_TTS_PORT = 8103
SEARCH_PORT = int(os.environ.get("SEARCH_PORT", "8104"))  # Wikipedia search for the thinker

# Talker models served by vLLM (each in its own process/port on the same GPU).
# gpu_gib = GPU memory budget for that vLLM server (weights + KV cache + overhead).
# Measured: E2B weights 9.2 GiB, E4B 14.5 GiB; ~2 GiB KV is plenty for short voice turns.
# Extra headroom because E2B now loads at the same time as Parakeet/Kokoro.
# The server converts it into --gpu-memory-utilization for whatever GPU we got.
TALKERS: dict[str, dict] = {
    "gemma-4-e2b": {
        "hf_id": "google/gemma-4-E2B-it",
        "label": "Gemma 4 E2B (2B effective)",
        "port": 8201,
        "gpu_gib": float(os.environ.get("E2B_GPU_GIB", "14")),
    },
    "gemma-4-e4b": {
        "hf_id": "google/gemma-4-E4B-it",
        "label": "Gemma 4 E4B (4B effective)",
        "port": 8202,
        "gpu_gib": float(os.environ.get("E4B_GPU_GIB", "19.5")),
    },
    # Google's own 4-bit version: a much smaller download and memory need. The best model in the RAG tests.
    "gemma-4-e4b-4bit": {
        "hf_id": "google/gemma-4-E4B-it-qat-w4a16-ct",
        "label": "Gemma 4 E4B 4-bit",
        "port": 8203,
        "gpu_gib": float(os.environ.get("E4B_4BIT_GPU_GIB", "11")),
    },
}

# Which talkers to load, comma separated. Default: both (needs a 48 GB GPU).
# Set TALKERS=gemma-4-e2b and GPU=L4 to run a single model on a cheaper 24 GB GPU.
ENABLED_TALKERS = [
    t.strip() for t in os.environ.get("TALKERS", "gemma-4-e2b,gemma-4-e4b").split(",") if t.strip()
]

# The model that does the searching. By default the biggest talker we loaded, so nothing extra runs.
THINKER = os.environ.get("THINKER") or next(
    (t for t in ("gemma-4-e4b", "gemma-4-e4b-4bit") if t in ENABLED_TALKERS), ENABLED_TALKERS[0]
)

DEFAULT_VOICE = "af_heart"
VOICES = {"af_heart": "Heart (female, US)", "am_michael": "Michael (male, US)"}

# TTS engines; all speak the same sidecar HTTP contract (see services.SidecarTTS).
TTS_ENGINES: dict[str, dict] = {
    "kokoro": {
        "label": "Kokoro 82M (fast, stable)",
        "port": TTS_PORT,
        "voices": VOICES,
        "default_voice": DEFAULT_VOICE,
    },
    "qwen3-tts": {
        "label": "Qwen3-TTS 1.7B via vLLM-Omni (expressive, streaming)",
        "remote_function": "qwen_tts",  # separate Modal GPU service (see modal_app.qwen_tts)
        "voices": {"ryan": "Ryan (male)", "aiden": "Aiden (male)", "vivian": "Vivian (female)", "serena": "Serena (female)"},
        "default_voice": "ryan",
    },
}
ENABLED_TTS = [t.strip() for t in os.environ.get("TTS_ENGINES", "kokoro").split(",") if t.strip()]

MAX_MODEL_LEN = 8192  # the thinker reads up to ten 140-word passages at once
