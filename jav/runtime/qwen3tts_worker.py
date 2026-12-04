#!/usr/bin/env python3
"""Qwen3-TTS worker subprocess: VoiceDesign (描述造音) + Base voice clone (固定音色).

Protocol identical to zit_worker / cosyvoice_worker:
  stdin: one JSON task per line
  HTTP:  POST $JAV_PIPELINE_STATUS  {"status": "loaded"|"unloaded"|"error", ...}
         POST $JAV_CALLBACK         {"job_id":..., "status":..., "path":..., "meta":{...}}

Task modes (from providers/qwen3tts.compile):
  mode="voice_design": text, instruct(音色描述), language, ...
  mode="voice_clone":  text, prompt_wav, ref_text(逐字稿), voice_id,
                       instruct(可选表演指令), language, ...

Two sibling checkpoints share ONE qwen3tts profile: VoiceDesign (design a
timbre from a description) and Base (3-second reference clone = the "pin the
voice you picked" path). Only one is resident at a time — same VRAM budget as
a single model; switching unloads the other first (a few seconds, same cost
class as a cross-family runtime switch).

Inference core: faster-qwen3-tts (CUDA-graph accelerated qwen-tts, the engine
behind hsiang-han/Qwen3-TTS-API) on the unified comfyui conda env
(torch 2.11+cu130, sm_120 verified). Weights are local-only: the backend sets
HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE so a missing file fails closed instead of
silently downloading outside the /mnt/data/AV redline.

Sampling note: upstream generate_* samples (temperature 0.9) with no seed
hook; torch.manual_seed is best-effort only — identical requests are made
stable by the JAV output cache (§7), not by seed reproducibility. The receipt
reports seed_used honestly.
"""
import os

# MUST be set before torch import (same expandable_segments lesson as zit)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
import json
import gc
import time
import errno
import fcntl
import logging
import math
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
import torch

VOICE_DESIGN_DIR = os.getenv(
    "QWEN_TTS_MODEL_DIR", "/mnt/data/AV/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign")
BASE_DIR = os.getenv(
    "QWEN_TTS_BASE_MODEL_DIR", "/mnt/data/AV/models/Qwen3-TTS-12Hz-1.7B-Base")
# mode -> (checkpoint dir, human name)
MODEL_DIRS = {"voice_design": VOICE_DESIGN_DIR, "voice_clone": BASE_DIR}

CALLBACK_URL = os.getenv("JAV_CALLBACK", "http://127.0.0.1:8765/v1/internal/task_complete")
PIPELINE_STATUS_URL = os.getenv(
    "JAV_PIPELINE_STATUS", "http://127.0.0.1:8765/v1/internal/pipeline_status")
CALLBACK_SECRET = os.getenv("JAV_CALLBACK_SECRET", "")
CALLBACK_HEADERS = {"X-JAV-Callback": CALLBACK_SECRET} if CALLBACK_SECRET else {}
IDLE_TIMEOUT = int(os.getenv("QWEN_TTS_IDLE_TIMEOUT", "1800"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] PID:%(process)d %(funcName)s:%(lineno)d - %(message)s")
logger = logging.getLogger("qwen3tts_worker")


def send_callback(result):
    result.setdefault("lane", "gpu")
    try:
        requests.post(CALLBACK_URL, json=result, headers=CALLBACK_HEADERS, timeout=10)
    except Exception as e:
        print(f"callback failed: {e}", file=sys.stderr, flush=True)


def send_status(status, **extra):
    try:
        requests.post(PIPELINE_STATUS_URL,
                      json={"status": status, "lane": "gpu",
                            "timestamp": datetime.now().isoformat(), **extra},
                      headers=CALLBACK_HEADERS, timeout=5)
    except Exception as e:
        logger.warning(f"status notify failed: {e}")


def _cleanup_after_generation():
    for _ in range(3):
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _soft_limit(wav: np.ndarray, knee: float = 0.9, ceiling: float = 0.995):
    """Broadcast-grade safety net (avoid clipping): above the knee the signal
    is tanh-compressed toward `ceiling` so PCM16 never hard-clips. Only
    touches samples already over the knee (same posture as cosyvoice_worker)."""
    a = np.abs(wav)
    peak = float(a.max()) if a.size else 0.0
    if peak <= knee:
        return wav, 0
    over = a > knee
    span = ceiling - knee
    limited = np.sign(wav) * (knee + span * np.tanh((a - knee) / span))
    return np.where(over, limited, wav), int(over.sum())


def _audio_metrics(wav: np.ndarray, sr: int) -> dict:
    """技术验收指标：峰值/响度/削波样本数。"""
    a = np.abs(wav)
    peak = float(a.max()) if a.size else 0.0
    rms = float(np.sqrt(np.mean(wav ** 2))) if wav.size else 0.0
    return {
        "peak_dbfs": round(20 * math.log10(peak), 2) if peak > 0 else -120.0,
        "rms_dbfs": round(20 * math.log10(rms), 2) if rms > 0 else -120.0,
        "clipped_samples": int((a >= 0.999).sum()),
    }


def _to_mono_1d(wav) -> np.ndarray:
    a = np.asarray(wav, dtype=np.float32)
    if a.ndim == 0:
        return a.reshape(1)
    if a.ndim == 2:
        # 声道在哪个轴都行：样本数必然 >= 声道数
        a = a.mean(axis=0) if a.shape[0] <= 2 else a.mean(axis=-1)
    return a.reshape(-1)


def _atempo(wav: np.ndarray, sr: int, speed: float, tmp_dir: Path) -> np.ndarray:
    """ffmpeg atempo 时间伸缩（不变调）。0.5-2.0 单段滤镜足够；
    与 cosyvoice 的 speed 语义一致：>1 加速、<1 减速。"""
    src = tmp_dir / "atempo_in.wav"
    dst = tmp_dir / "atempo_out.wav"
    sf.write(str(src), wav, sr, subtype="FLOAT")
    # atempo 单段合法区间 [0.5, 100]；本 provider 已把 speed 钳在 [0.5, 2.0]
    r = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src),
         "-filter:a", f"atempo={speed}", str(dst)],
        capture_output=True, text=True, timeout=120)
    if r.returncode != 0 or not dst.exists():
        raise RuntimeError(f"atempo failed (speed={speed}): {r.stderr[:200]}")
    out, out_sr = sf.read(str(dst), dtype="float32")
    src.unlink(missing_ok=True)
    dst.unlink(missing_ok=True)
    if out_sr != sr:
        raise RuntimeError(f"atempo changed sample rate {sr} -> {out_sr}")
    return _to_mono_1d(out)


class ModelPool:
    """双 checkpoint 换装：同一时刻只有一个驻留（换装先彻底释放旧模型，
    保证 VRAM 占用与单模型 profile 预算一致）。"""

    def __init__(self):
        self._models: dict[str, object] = {}
        self._active: str | None = None

    def get(self, mode: str):
        if mode not in MODEL_DIRS:
            raise ValueError(f"unknown mode {mode!r}")
        if self._active == mode and mode in self._models:
            return self._models[mode]
        if self._active is not None and self._active != mode:
            logger.info(f"switching checkpoint: {self._active} -> {mode}")
            self._models.clear()
            self._active = None
            _cleanup_after_generation()
        from faster_qwen3_tts import FasterQwen3TTS
        path = MODEL_DIRS[mode]
        if not (Path(path) / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"{mode} weights missing at {path}; run "
                f"tools/download_qwen3tts.py --repo <repo> first")
        t0 = time.time()
        self._models[mode] = FasterQwen3TTS.from_pretrained(
            path, device="cuda", dtype=torch.bfloat16)
        self._active = mode
        logger.info(f"loaded {mode} from {path} in {time.time()-t0:.1f}s")
        return self._models[mode]


class ClonePromptCache:
    """voice_clone 的参考特征缓存：键 = 参考文件 (mtime,size)+逐字稿
    （与 cosyvoice VoiceCache 同思路——注册表 replace 换素材后自动重提，
    不吃进程内陈旧 embedding）。"""

    def __init__(self):
        self._prompts: dict[tuple, object] = {}

    def get(self, model, prompt_wav: str, ref_text: str):
        try:
            st = os.stat(prompt_wav)
            sig = (st.st_mtime_ns, st.st_size, ref_text)
        except OSError:
            raise FileNotFoundError(f"reference audio missing: {prompt_wav!r}")
        hit = self._prompts.get(sig)
        if hit is not None:
            return hit
        # faster-qwen3-tts 不直接暴露 create_voice_clone_prompt，
        # 走底层上游模型对象（官方 README 同款用法）
        prompt = model.model.create_voice_clone_prompt(
            ref_audio=prompt_wav, ref_text=ref_text, x_vector_only_mode=False)
        self._prompts[sig] = prompt
        logger.info(f"clone prompt cached for {Path(prompt_wav).name} "
                    f"({len(ref_text)} chars transcript)")
        return prompt


def run_task(pool: ModelPool, clones: ClonePromptCache, task: dict) -> tuple[str, dict]:
    text = task["text"]
    instruct = task.get("instruct") or None
    language = task.get("language") or "Chinese"
    speed = float(task.get("speed", 1.0))
    temperature = float(task.get("temperature", 0.9))
    max_new_tokens = int(task.get("max_new_tokens", 2048))
    seed = int(task.get("seed", 42))
    out_sr = int(task.get("sample_rate", 48000))
    dur_limit = task.get("duration_limit_s")
    mode = task.get("mode", "voice_design")

    # 尽力而为的确定性（采样在图外推进，见模块 docstring）；-1 = 随机
    if seed >= 0:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    else:
        torch.manual_seed(torch.randint(0, 2**31, (1,)).item())

    model = pool.get(mode)
    if mode == "voice_clone":
        prompt_wav = task["prompt_wav"]
        ref_text = task.get("ref_text", "")
        prompt = clones.get(model, prompt_wav, ref_text)
        wavs, model_sr = model.generate_voice_clone(
            text=text, language=language, voice_clone_prompt=prompt,
            instruct=instruct, temperature=temperature,
            max_new_tokens=max_new_tokens)
        voice_id = task.get("voice_id")
    else:
        wavs, model_sr = model.generate_voice_design(
            text=text, instruct=instruct or "", language=language,
            temperature=temperature, max_new_tokens=max_new_tokens)
        voice_id = None
    if not wavs:
        raise RuntimeError("empty synthesis result")
    wav = _to_mono_1d(wavs[0])
    if wav.size == 0:
        raise RuntimeError("empty synthesis result")
    wav, limited_n = _soft_limit(wav)
    if out_sr != model_sr:
        import torchaudio
        t = torch.from_numpy(wav).unsqueeze(0)
        t = torchaudio.functional.resample(t, model_sr, out_sr)
        wav = t.squeeze(0).numpy()
    stretched = speed != 1.0
    if stretched:
        wav = _atempo(wav, out_sr, speed, Path(task.get("output_dir") or "."))

    out_dir = Path(task.get("output_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task['job_id']}.wav"
    sf.write(str(out_path), wav, out_sr, subtype="PCM_16")
    duration_s = round(wav.shape[0] / out_sr, 3)
    # 溢出只做报告，绝不截断/自动加速（保完整句尾，同 t2a 契约）；
    # 语速伸缩后的时长才是交付时长，溢出判定以它为准
    overflow = bool(dur_limit) and duration_s > float(dur_limit)
    meta = {
        "duration_s": duration_s,
        "sample_rate": out_sr,
        "model_sample_rate": int(model_sr),
        "channels": 1,
        "mode": mode,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "seed_used": seed,
        "speed": speed,
        "instruction": instruct,       # 回执 §3：实际描述/表演参数
        "language": language,
        "temperature": temperature,
        "max_new_tokens": max_new_tokens,
        **_audio_metrics(wav, out_sr),
    }
    if voice_id:
        meta["voice_id"] = voice_id
    if limited_n:
        meta["soft_limited_samples"] = limited_n
    if stretched:
        meta["speed_applied"] = True   # atempo 后处理标记（非模型原生参数）
    if dur_limit:
        meta["duration_limit_s"] = float(dur_limit)
        meta["overflow"] = overflow
    return str(out_path), meta


def main():
    try:
        flags = fcntl.fcntl(sys.stdin.fileno(), fcntl.F_GETFL)
        fcntl.fcntl(sys.stdin.fileno(), fcntl.F_SETFL, flags | os.O_NONBLOCK)
    except Exception:
        pass

    logger.info(f"Qwen3-TTS worker up (design={VOICE_DESIGN_DIR}, base={BASE_DIR})")
    # 启动即加载 VoiceDesign（历史默认族）；clone 任务到来时按需换装
    pool = ModelPool()
    clones = ClonePromptCache()
    try:
        pool.get("voice_design")
        send_status("loaded", sample_rate=24000)
        logger.info("VoiceDesign loaded, CUDA graphs captured")
    except Exception as e:
        logger.fatal(f"model load failed: {e}")
        send_status("error", error=str(e)[:500])
        return

    last_active = datetime.now()
    while True:
        if (datetime.now() - last_active).total_seconds() > IDLE_TIMEOUT:
            logger.info("idle timeout, exiting")
            break
        try:
            line = sys.stdin.readline()
            if not line:
                time.sleep(0.2)
                continue
            task = json.loads(line.strip())
        except (IOError, OSError) as e:
            if getattr(e, "errno", None) in (errno.EAGAIN, errno.EWOULDBLOCK):
                time.sleep(0.2)
                continue
            logger.error(f"stdin error: {e}")
            break
        except json.JSONDecodeError as e:
            logger.error(f"bad json: {e}")
            continue
        except Exception as e:
            logger.error(f"loop error: {e}")
            time.sleep(0.2)
            continue

        job_id = task.get("job_id")
        last_active = datetime.now()
        send_callback({"job_id": job_id, "status": "processing",
                       "mode": task.get("mode", "voice_design")})
        try:
            path, meta = run_task(pool, clones, task)
            send_callback({"job_id": job_id, "status": "success", "path": path,
                           "meta": meta, "completed_at": datetime.now().isoformat()})
            _cleanup_after_generation()
        except torch.cuda.OutOfMemoryError as e:
            _cleanup_after_generation()
            send_callback({"job_id": job_id, "status": "failed",
                           "error": f"vram OOM: {e}", "error_type": "oom_error",
                           "retryable": False})
        except FileNotFoundError as e:
            send_callback({"job_id": job_id, "status": "failed",
                           "error": str(e)[:500], "error_type": "weights_missing",
                           "retryable": False})
        except Exception as e:
            logger.error(f"synthesis failed: {e}")
            send_callback({"job_id": job_id, "status": "failed",
                           "error": str(e)[:500], "error_type": "generation_error",
                           "retryable": False})
        last_active = datetime.now()

    send_status("unloaded")


if __name__ == "__main__":
    main()
