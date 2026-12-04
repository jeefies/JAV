"""JAV configuration: paths, runtime profiles, scheduler knobs.

Single source of truth for absolute paths (all under /mnt/data/AV per user
redline 2026-09-29). profiles.yaml is optional; built-in defaults match
JAV-DESIGN.md section 2.
"""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(os.getenv("JAV_BASE_DIR", "/mnt/data/AV/JAV"))
DATA_DIR = Path(os.getenv("JAV_DATA_DIR", BASE_DIR / "data"))
DB_PATH = DATA_DIR / "jav.db"
ASSETS_DIR = DATA_DIR / "assets"
OUTPUTS_DIR = DATA_DIR / "outputs"
HF_HOME_DIR = DATA_DIR / "hf_home"
LOG_DIR = Path(os.getenv("JAV_LOG_DIR", BASE_DIR / "logs"))

ZIT_WEIGHTS_DIR = Path(os.getenv("ZIT_WEIGHTS_DIR", "/mnt/data/AV/models/Z-Image-Turbo"))
COMFYUI_DIR = Path(os.getenv("JAV_COMFYUI_DIR", "/mnt/data/AV/ComfyUI"))
# CosyVoice3 TTS (配音 t2a): official repo checkout + downloaded model dir,
# worker interpreter is a SEPARATE venv (torch 2.3.1+cu121 pinned by upstream;
# must not pollute the unified comfyui env).
COSYVOICE_REPO_DIR = Path(os.getenv("COSYVOICE_REPO_DIR", "/mnt/data/AV/CosyVoice"))
COSYVOICE_WEIGHTS_DIR = Path(os.getenv("COSYVOICE_WEIGHTS_DIR",
                                      "/mnt/data/AV/models/Fun-CosyVoice3-0.5B"))
COSYVOICE_PYTHON_BIN = os.getenv("COSYVOICE_PYTHON_BIN", "/mnt/data/AV/venvs/cosyvoice/bin/python")
# Model identity surfaced to clients: name + weights source +
# native sampling rate. 0.5B autoregressive TTS runs at 24 kHz internally;
# the worker resamples to the caller's requested sample_rate.
COSYVOICE_MODEL_NAME = "Fun-CosyVoice3-0.5B"
COSYVOICE_MODEL_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512 (modelscope)"
COSYVOICE_NATIVE_SR = 24000
# CPU 兜底通道的 torch 线程上限（20 线程宿主留余量给 GPU runtime 与服务本体）
COSYVOICE_CPU_THREADS = int(os.getenv("JAV_CV_CPU_THREADS", "8"))


def _env_bool(name: str, default: str = "1") -> bool:
    # 布尔环境变量统一解析：只有显式的假值才算关；缺省/无法识别的值按默认走。
    # （"0"/"false"/"no"/"off"/"" 之外的一切——包括拼错的 "disable"——都视为
    #   开：宁可误开不可误关，排障时用显式 "0" 关。）
    return os.getenv(name, default).strip().lower() not in (
        "0", "false", "no", "off", "")


# ---- CosyVoice3 性能旋钮（2026-11-11 耗时定位后新增）----
# 实测 RTF 2.5-2.8（instruct2）/ ~1.1（zero_shot）：85-92% 的墙钟耗在三个模型
# 阶段之外，大头是每分句重提参考音频特征（CPU onnxruntime）与数值格式/同步点。
# 旋钮名称 CV_* 由 worker 读取（契约固定），JAV 侧只把服务级环境变量
# （JAV_CV_*）翻译下去；它们**不是**客户端可传参数（provider 白名单不含它们，
# 客户端传了会被当未知 key 400）。
# TF32：sm_120 上 matmul/conv 默认不开 TF32；开是用显存带宽换吞吐，会改数值。
COSYVOICE_TF32 = _env_bool("JAV_CV_TF32", "1")
# FP16 autocast：可选加速，同样改数值；CPU lane 由 worker 自行 no-op。
COSYVOICE_FP16 = _env_bool("JAV_CV_FP16", "0")
# instruct2 参考音频特征缓存：逐句重提特征（campplus + speech_tokenizer 两次
# CPU onnxruntime）是最大单点开销；缓存逐位一致（bit-identical），不进指纹。
COSYVOICE_INSTRUCT_CACHE = _env_bool("JAV_CV_INSTRUCT_CACHE", "1")
# 每分句 empty_cache() + synchronize 纯属同步开销（同样尺寸的下一句立刻又要
# alloc，什么都释放不了）；节流后仍保留兜底释放能力，逐位一致。
COSYVOICE_EMPTY_CACHE_THROTTLE = _env_bool("JAV_CV_EMPTY_CACHE_THROTTLE", "1")
# 已删除：JAV_CV_TRIL_MASK_FAST / CV_TRIL_MASK_FAST（2026-11-11 实测净回归后
# 移除，勿加回）。tril mask 由**调用方** llm.py:540 每个解码步现造，补丁打在
# callee 上并不减少那次构造；替代方案却每步多分配一次 torch.ones，300 步的
# 句子实测净亏约 1ms/句。CV_TRIL_MASK_FAST 因此在 worker 与 JAV 两侧一并删除。
# 分阶段耗时埋点：默认关。打开后 worker 在回执 meta["perf"] 里给出各阶段耗时
# 与缓存命中数，只观测、**不改数值**（故不进下面的指纹）；默认关是因为埋点
# 自身要花一点时间，纯排障用，平时开着没有收益。
COSYVOICE_PERF_TRACK = _env_bool("JAV_CV_PERF_TRACK", "0")
# 性能指纹：只收录会改生成字节的两个旋钮（TF32 / FP16）。它进 provider 的
# 输出缓存键，翻旋钮即让旧缓存**失效**而不是静默复用——否则会把 fp32 产出的
# 音频当成 fp16 请求的缓存返回（请求与实际执行不一致，且同请求在不同设置下
# 得到同一文件）。另三个旋钮逐位一致，故意排除：它们不该让缓存白白失效。
# CV_PERF_TRACK 同理排除：它只决定回执里有没有 perf 字段，不改生成字节。
COSYVOICE_PERF_FINGERPRINT = f"tf32={int(COSYVOICE_TF32)};fp16={int(COSYVOICE_FP16)}"
# Qwen3-TTS VoiceDesign (音色设计 t2a 姊妹能力): 官方 qwen-tts 的 CUDA-graph
# 加速发行版 faster-qwen3-tts（hsiang-han/Qwen3-TTS-API 的推理引擎）跑在统一
# comfyui env——该 env 自带 transformers 5（qwen-tts-hf 的硬依赖）与
# torch 2.11+cu130（sm_120 实测 graph 捕获正常），无需独立 venv。
QWEN3TTS_WEIGHTS_DIR = Path(os.getenv(
    "QWEN3TTS_WEIGHTS_DIR", "/mnt/data/AV/models/Qwen3-TTS-12Hz-1.7B-VoiceDesign"))
# 同门 Base 变体：3 秒参考音频克隆（"设计→选中→固定"路线的落点）；
# 与 VoiceDesign 共用 qwen3tts profile，worker 按任务 mode 二选一驻留
#（互斥换装，峰值 VRAM 不变）。
QWEN3TTS_BASE_WEIGHTS_DIR = Path(os.getenv(
    "QWEN3TTS_BASE_WEIGHTS_DIR", "/mnt/data/AV/models/Qwen3-TTS-12Hz-1.7B-Base"))
# Model identity surfaced to clients: name + weights source + native sampling
# rate. 12Hz codec -> 24kHz waveform; the worker resamples to the caller's
# requested sample_rate.
QWEN3TTS_MODEL_NAME = "Qwen3-TTS-12Hz-1.7B-VoiceDesign"
QWEN3TTS_BASE_MODEL_NAME = "Qwen3-TTS-12Hz-1.7B-Base"
QWEN3TTS_MODEL_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (huggingface)"
QWEN3TTS_BASE_MODEL_REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-Base (huggingface)"
QWEN3TTS_NATIVE_SR = 24000
QWEN3TTS_LANGUAGES = ("auto", "Chinese", "English", "Japanese", "Korean",
                      "German", "French", "Russian", "Portuguese",
                      "Spanish", "Italian")
# Unified env (2026-09-30): JAV server + ZIT worker + ComfyUI backend all run
# on /home/jeefy/miniconda3/envs/comfyui (py3.11, torch 2.11+cu130,
# diffusers git@50e7158, fastapi stack). Legacy openclaw-home image env retired.
CONDA_IMAGE_PY = os.getenv("JAV_PYTHON_BIN", "/home/jeefy/miniconda3/envs/comfyui/bin/python3")
CONDA_COMFYUI_PY = CONDA_IMAGE_PY
# qwen3tts worker 与 ZIT/ComfyUI 共用统一 env（transformers 5 已在盘）
QWEN3TTS_PYTHON_BIN = os.getenv("QWEN3TTS_PYTHON_BIN", CONDA_IMAGE_PY)

SERVICE_PORT = int(os.getenv("JAV_PORT", "8765"))
COMFY_PORT = int(os.getenv("JAV_COMFY_PORT", "8188"))

# Scheduler knobs (JAV-DESIGN.md section 4.2)
MAX_SAME_RUNTIME_JOBS = int(os.getenv("JAV_MAX_SAME_RUNTIME_JOBS", "3"))
MAX_OTHER_WAIT_S = int(os.getenv("JAV_MAX_OTHER_WAIT_S", "600"))
QUEUE_DEPTH_LIMIT = int(os.getenv("JAV_QUEUE_DEPTH_LIMIT", "500"))
BATCH_MAX_JOBS = 64

# Optional API bearer token (set JAV_API_TOKEN in a systemd drop-in before
# exposing 8765 through a tunnel; empty = auth disabled, local-only posture).
API_TOKEN = os.getenv("JAV_API_TOKEN", "")
# Worker-callback shared secret: per-process random unless pinned via env.
# /v1/internal/* only accepts requests presenting X-JAV-Callback.
CALLBACK_SECRET = os.getenv("JAV_CALLBACK_SECRET") or secrets.token_hex(16)

# OOM protection for co-located workloads (unichess training etc.):
# admission uses live MemAvailable+SwapFree; keep a hard floor so JAV never
# pushes the box into OOM-killer territory.
MEM_FLOOR_MB = int(os.getenv("JAV_MEM_FLOOR_MB", "4096"))
# VRAM floor must cover the EXTERNAL (unmanaged) usage that races admission:
# unichess app.py (~916MiB persistent) + Kit selfplay (~1.16->1.4GiB, GROWS
# after the spawn-time snapshot; measured live 2026-10-01). 256 was too thin
# (real OOM); budgets must equal the honest measured worker peak, floor = the
# external growth allowance on top. With expandable_segments active (pre-torch
# in zit_worker) the ZIT true peak drops ~0.6G; 13312+768 keeps today's
# knife-edge cases queued instead of burning a doomed cold-start + retry.
VRAM_FLOOR_MB = int(os.getenv("JAV_VRAM_FLOOR_MB", "768"))
ADMISSION_BACKOFF_S = (15, 30, 60, 120, 240)


@dataclass
class Profile:
    name: str
    backend: str                      # "zit_subprocess" | "comfyui"
    ram_budget_mb: int
    vram_budget_mb: int
    start_timeout_s: int = 300
    job_timeout_s: int = 1800
    idle_unload_s: int = 1800
    python_bin: str = ""
    script: str = ""
    required_nodes: tuple[str, ...] = ()
    extra_args: tuple[str, ...] = ()
    enabled: bool = True              # operator kill-switch
    gpu: bool = True                  # False = CPU 通道：不受 GPU 互斥锁管辖

    @staticmethod
    def from_dict(d: dict, base: "Profile | None" = None) -> "Profile":
        # Field-level merge: an override in profiles.yaml only replaces the
        # keys it actually names. Without a base, the class defaults apply.
        # (A whole-profile replace would silently blank script/python_bin
        #  and timeouts — a service-killing trap documented 2026-10-01.)
        import dataclasses
        if base is not None:
            vals = dataclasses.asdict(base)
        else:
            vals = dataclasses.asdict(
                Profile(name=d.get("name") or "", backend=d.get("backend") or "",
                        ram_budget_mb=12288, vram_budget_mb=8192))
        for k, v in d.items():
            if k not in vals:
                raise ValueError(f"profiles.yaml: unknown key {k!r} for profile "
                                 f"{d.get('name')!r}")
            vals[k] = v
        for k in ("ram_budget_mb", "vram_budget_mb", "start_timeout_s",
                  "job_timeout_s", "idle_unload_s"):
            vals[k] = int(vals[k])
        for k in ("required_nodes", "extra_args"):
            vals[k] = tuple(vals[k])
        vals["enabled"] = bool(vals["enabled"])
        vals["gpu"] = bool(vals["gpu"])
        if not vals["name"] or not vals["backend"]:
            raise ValueError("profile requires name and backend")
        return Profile(**vals)


def default_profiles() -> dict[str, Profile]:
    return {
        "zit": Profile(
            name="zit", backend="zit_subprocess",
            # observed peak 29.2G RSS during i2i/inpaint fp32->bf16 derived
            # cast (resident bf16 ~20G + temporary fp32 checkpoint copy);
            # 20480 under-budgeted the peak and thrashed against the cgroup cap
            ram_budget_mb=30720, vram_budget_mb=13312,
            start_timeout_s=600, job_timeout_s=900,
            idle_unload_s=int(os.getenv("JAV_ZIT_IDLE_UNLOAD_S", "300")),
            python_bin=os.getenv("ZIT_PYTHON_BIN", CONDA_IMAGE_PY),
            script=str(BASE_DIR / "jav" / "runtime" / "zit_worker.py"),
        ),
        "ltx25": Profile(
            name="ltx25", backend="comfyui",
            ram_budget_mb=24576, vram_budget_mb=12288,
            start_timeout_s=420, job_timeout_s=2400, idle_unload_s=300,
            python_bin=os.getenv("LTX_PYTHON_BIN", CONDA_COMFYUI_PY),
            required_nodes=("LTXVConditioning", "LTXVScheduler", "EmptyLTXVLatentVideo"),
        ),
        "mh3.fl2va": Profile(
            name="mh3.fl2va", backend="comfyui",
            ram_budget_mb=28672, vram_budget_mb=12288,
            start_timeout_s=600, job_timeout_s=3600, idle_unload_s=300,
            python_bin=os.getenv("MH3_PYTHON_BIN", CONDA_COMFYUI_PY),
            required_nodes=("MiniMaxH3ImageToVideo",),
        ),
        "mh3.ref2va": Profile(
            name="mh3.ref2va", backend="comfyui",
            ram_budget_mb=28672, vram_budget_mb=12288,
            start_timeout_s=600, job_timeout_s=3600, idle_unload_s=300,
            python_bin=os.getenv("MH3_PYTHON_BIN", CONDA_COMFYUI_PY),
            required_nodes=("MiniMaxH3ReferenceToVideo",),
        ),
        "cosyvoice": Profile(
            name="cosyvoice", backend="cosyvoice_subprocess",
            # 0.5B LLM + flow + hift (fp32), budgets pending post-smoke
            # calibration (same rule as zit: budget = measured peak, floor =
            # external growth). TTS lines are seconds-cheap; job_timeout kept
            # modest so a hung worker is recycled fast.
            ram_budget_mb=12288, vram_budget_mb=6144,
            start_timeout_s=300, job_timeout_s=600,
            idle_unload_s=int(os.getenv("JAV_TTS_IDLE_UNLOAD_S", "300")),
            python_bin=COSYVOICE_PYTHON_BIN,
            script=str(BASE_DIR / "jav" / "runtime" / "cosyvoice_worker.py"),
        ),
        "cosyvoice-cpu": Profile(
            name="cosyvoice-cpu", backend="cosyvoice_subprocess", gpu=False,
            # CPU 兜底通道：GPU 被其他家族占用时 cosyvoice 任务在此并行出片。
            # 预算=实测（2026-10-06 纯 CPU bench：8 线程峰值 RSS 8.7G，RTF≈2.0，
            # 加载 10s；MH3 并发在跑的最坏窗口仍准入得进）。idle 120s 即拆，
            # 把 RAM 快速还给 GPU 家族的准入。
            ram_budget_mb=10240, vram_budget_mb=0,
            start_timeout_s=180, job_timeout_s=1800,
            idle_unload_s=int(os.getenv("JAV_TTS_CPU_IDLE_UNLOAD_S", "120")),
            python_bin=COSYVOICE_PYTHON_BIN,
            script=str(BASE_DIR / "jav" / "runtime" / "cosyvoice_worker.py"),
        ),
        "qwen3tts": Profile(
            name="qwen3tts", backend="qwen3tts_subprocess",
            # 实测（2026-10-20，RTX 5070 Ti sm_120）：加载 2.5s，权重 alloc 3.9G；
            # CUDA graph 捕获后 VoiceDesign 峰值 reserved 4.4G、Base clone 驻留
            # 实测 4.8G → 预算 6144（官方表亦标 1.7B ~6G）；RTF 0.27–0.42。
            # 双 checkpoint（design/clone）同 profile 内互斥换装，同时刻一个
            # 驻留；峰值 RSS 2.9G。GPU-only（1.7B 在 CPU 上无实用价值，
            # faster-qwen3-tts 的 torch 后端依赖 CUDA graph，不开 CPU 兜底槽）。
            ram_budget_mb=8192, vram_budget_mb=6144,
            start_timeout_s=300, job_timeout_s=900,
            idle_unload_s=int(os.getenv("JAV_TTS_IDLE_UNLOAD_S", "300")),
            python_bin=QWEN3TTS_PYTHON_BIN,
            script=str(BASE_DIR / "jav" / "runtime" / "qwen3tts_worker.py"),
        ),
    }


def load_profiles() -> dict[str, Profile]:
    # NOT memoized: callers may rebase config.BASE_DIR at runtime (tests), and
    # default_profiles() embeds BASE_DIR paths. The per-submit YAML cost is now
    # absorbed by the capabilities() result cache instead.
    profiles = default_profiles()
    cfg = BASE_DIR / "config" / "profiles.yaml"
    if cfg.exists():
        try:
            import yaml  # not guaranteed installed; yaml section is optional
            for d in yaml.safe_load(cfg.read_text()) or []:
                p = Profile.from_dict(d, base=profiles.get(d.get("name")))
                profiles[p.name] = p
        except ImportError:
            pass
    return profiles


def ensure_dirs() -> None:
    for d in (DATA_DIR, ASSETS_DIR, OUTPUTS_DIR, HF_HOME_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
