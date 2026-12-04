"""Qwen3TTSBackend: manages the Qwen3-TTS VoiceDesign worker subprocess
(same stdin/callback protocol as ZitBackend/CosyVoiceBackend, but on the
unified comfyui conda env — faster-qwen3-tts needs transformers 5, which that
env already ships; weights are local-only via offline env flags)."""
from __future__ import annotations

import os

from .. import config
from .base import BackendCrash
from .subprocess_worker import SubprocessWorkerBackend


class Qwen3TTSBackend(SubprocessWorkerBackend):
    kind = "qwen3tts_subprocess"
    label = "qwen3tts"

    def preflight(self):
        w = config.QWEN3TTS_WEIGHTS_DIR
        need = ["model.safetensors", "config.json", "generation_config.json",
                "tokenizer_config.json", "vocab.json", "merges.txt",
                "preprocessor_config.json",
                "speech_tokenizer/model.safetensors", "speech_tokenizer/config.json",
                "speech_tokenizer/preprocessor_config.json"]
        missing = [n for n in need if not (w / n).is_file()]
        if missing:
            raise BackendCrash(f"Qwen3-TTS VoiceDesign weights missing at {w}: {missing}")
        if not config.QWEN3TTS_PYTHON_BIN or not os.path.exists(config.QWEN3TTS_PYTHON_BIN):
            raise BackendCrash(f"qwen3tts interpreter missing: {config.QWEN3TTS_PYTHON_BIN}")

    def env_vars(self) -> dict[str, str]:
        return {
            "QWEN_TTS_MODEL_DIR": str(config.QWEN3TTS_WEIGHTS_DIR),
            "QWEN_TTS_BASE_MODEL_DIR": str(config.QWEN3TTS_BASE_WEIGHTS_DIR),
            "QWEN_TTS_IDLE_TIMEOUT": str(max(self.profile.idle_unload_s + 300, 1800)),
            # 权重红线：worker 只准读本地盘，任何网络回源都会落到 HF 缓存
            # （/mnt/data/AV 之外）→ 直接离线失败，不静默下载
            "HF_HOME": str(config.HF_HOME_DIR),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
