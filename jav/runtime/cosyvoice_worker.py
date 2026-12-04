#!/usr/bin/env python3
"""CosyVoice3 TTS worker subprocess (配音/对白干声).

Protocol identical to zit_worker:
  stdin: one JSON task per line
  HTTP:  POST $JAV_PIPELINE_STATUS  {"status": "loaded"|"unloaded"|"error", ...}
         POST $JAV_CALLBACK         {"job_id":..., "status":..., "path":..., "meta":{...}}

Task (from providers/cosyvoice.compile):
  mode="t2a", text, instruct_text|None, voice_id, prompt_text, prompt_wav,
  speed, seed, sample_rate, output_dir

Behavior notes (verified against upstream 074ca6d):
  - 有 instruction 时走 inference_instruct2 且**必须**逐句传 prompt_wav：
    zero_shot_spk_id 路径会把 instruct 文本丢弃（frontend_instruct2 复用
    frontend_zero_shot 的 spk2info 分支），所以"固定音色 + 表演指令"不能
    用注册 spk 捷径。
  - 无 instruction 时用 add_zero_shot_spk 注册过的快速路径，参考音频特征
    只现算一次。

性能旋钮（2026-11-11 接入；契约见 jav/runtime/cosyvoice.py 的 CV_* 下发）：
  实测基线（Fun-CosyVoice3-0.5B / RTX 5070 Ti）：instruct2 短句 3.08s 音频
  耗时 8.17s（RTF 2.81）、长句 9.96s 音频耗时 24.7s（RTF 2.50），而同文本同
  音色的 zero_shot 只要 9.5s（RTF 1.14）；llm+flow+hift 三阶段合计仅 1.2-1.9s，
  即 **85-92% 的墙钟消耗在三个模型阶段之外**。最大单点是
  frontend_zero_shot 每分句重跑 _extract_speech_feat / _extract_speech_token /
  _extract_spk_embedding（campplus.onnx 27MB + speech_tokenizer_v3.onnx 925MB
  两个 CPU onnxruntime 模型）：150 字台词约 8 分句 → 7 次纯冗余提取。
  因此本文件的优化全部是"消重复劳动"，**不改变控制流**：instruct2 依旧逐句传
  prompt_wav（frontend_instruct2 的 spk2info 陷阱见上），是
  InstructPromptCache 让这个必然的重复提取变廉价。
    CV_TF32                  默认开。sm_120 上 matmul/cudnn 默认不开 TF32；
                             **会改数值**，故进 provider 缓存指纹并打 INFO。
    CV_FP16                  默认关。autocast（权重仍 fp32）；**会改数值**，
                             CPU lane 强制 no-op。
    CV_INSTRUCT_CACHE        默认开。参考音频特征缓存，命中逐位一致。
    CV_EMPTY_CACHE_THROTTLE  默认开。上游每分句的 empty_cache()+synchronize
                             变 no-op（expandable_segments 已防碎片），逐位
                             一致；真回收只在 _cleanup_after_generation。
    CV_PERF_TRACK            默认关。分阶段耗时埋点（只观测、不改数值），
                             打开才在 meta["perf"] 出回执。
   已移除（实测净回归，勿加回）：CV_TRIL_MASK_FAST。tril 由**调用方**
                             llm.py:540 每个解码步现造，补丁却打在 callee
                             （Qwen2Encoder.forward_one_step）上，并不减少那次
                             构造；且第 1 步之后 lm_input 坍缩成单个 token，300
                             步里 299 步的 mask 本就是 (1,1,1)、近乎零成本；替代
                             方案却每步新分配一个 torch.ones(1,1,L)，比省下的更
                             贵（300 步句子实测净亏约 1ms/句）。
  每 job 的分阶段耗时与缓存命中数回执在 meta["perf"]。
"""
import os

# MUST be set before torch import (same expandable_segments lesson as zit)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _flag(name: str, default: bool = False) -> bool:
    """环境开关：1/true/yes/on（大小写不敏感）为真，其余（含拼错、漏配）一律
    False——fail-closed，不会因为拼错而悄悄打开一条改数值的路径。
    JAV 侧只下发 "1"/"0"，这里仍宽容接受常见真值拼写。"""
    return os.getenv(name, "1" if default else "0").strip().lower() in (
        "1", "true", "yes", "on")


# ---- 性能旋钮（必须在 import torch 之前读定，TF32 要赶在 kernel 选择前）----
TF32 = _flag("CV_TF32", True)                       # 改数值
FP16 = _flag("CV_FP16", False)                      # 改数值
INSTRUCT_CACHE = _flag("CV_INSTRUCT_CACHE", True)   # 参考音频特征缓存（主收益）
EMPTY_CACHE_THROTTLE = _flag("CV_EMPTY_CACHE_THROTTLE", True)
PERF_TRACK = _flag("CV_PERF_TRACK", False)              # 埋点回执，默认关

import sys
import json
import gc
import time
import errno
import fcntl
import logging
from datetime import datetime
from pathlib import Path

import requests
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] PID:%(process)d %(funcName)s:%(lineno)d - %(message)s")
logger = logging.getLogger("cosyvoice_worker")

# TF32：用显存带宽换 matmul/conv 吞吐。**会改数值**，除了 provider 侧缓存指纹，
# 这里也打一条 INFO 留证（当前生效值，而不是"我以为配了什么"）。
if TF32 and torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
logger.info(
    f"perf: tf32={TF32} (cuda={torch.cuda.is_available()}, "
    f"matmul_tf32={getattr(torch.backends.cuda.matmul, 'allow_tf32', None)}, "
    f"cudnn_tf32={getattr(torch.backends.cudnn, 'allow_tf32', None)}), "
    f"fp16={FP16}, instruct_cache={INSTRUCT_CACHE}, "
    f"empty_cache_throttle={EMPTY_CACHE_THROTTLE}, "
    f"perf_track={PERF_TRACK}")

REPO_DIR = os.getenv("CV_REPO_DIR", "/mnt/data/AV/CosyVoice")
MODEL_DIR = os.getenv("CV_MODEL_DIR", "/mnt/data/AV/models/Fun-CosyVoice3-0.5B")
sys.path.insert(0, REPO_DIR)
sys.path.insert(0, os.path.join(REPO_DIR, "third_party", "Matcha-TTS"))

import torchaudio  # noqa: E402
from cosyvoice.cli.cosyvoice import AutoModel  # noqa: E402
from cosyvoice.utils.common import set_all_random_seed  # noqa: E402

CALLBACK_URL = os.getenv("JAV_CALLBACK", "http://127.0.0.1:8765/v1/internal/task_complete")
PIPELINE_STATUS_URL = os.getenv(
    "JAV_PIPELINE_STATUS", "http://127.0.0.1:8765/v1/internal/pipeline_status")
CALLBACK_SECRET = os.getenv("JAV_CALLBACK_SECRET", "")
CALLBACK_HEADERS = {"X-JAV-Callback": CALLBACK_SECRET} if CALLBACK_SECRET else {}
IDLE_TIMEOUT = int(os.getenv("CV_WORKER_IDLE_TIMEOUT", "1800"))
# 执行通道标签：supervisor 用它把回调路由回正确的 lane worker（GPU 通道不设此变量）
LANE = os.getenv("CV_LANE", "gpu")

INSTRUCT_SYSTEM = "You are a helpful assistant.<|endofprompt|>"


def send_callback(result):
    result.setdefault("lane", LANE)
    try:
        requests.post(CALLBACK_URL, json=result, headers=CALLBACK_HEADERS, timeout=10)
    except Exception as e:
        print(f"callback failed: {e}", file=sys.stderr, flush=True)


def send_status(status, **extra):
    try:
        requests.post(PIPELINE_STATUS_URL,
                      json={"status": status, "lane": LANE,
                            "timestamp": datetime.now().isoformat(), **extra},
                      headers=CALLBACK_HEADERS, timeout=5)
    except Exception as e:
        logger.warning(f"status notify failed: {e}")


def _fp16_effective() -> bool:
    """fp16 只在 GPU lane 生效。CPU 兜底通道正是 GPU 被其他家族占用时的退路，
    CV_FP16=1 绝不能外溢到它（上游 CosyVoice3.__init__ 无 CUDA 时也会自行关掉，
    这里显式再挡一次，双保险）。"""
    return bool(FP16 and LANE != "cpu" and torch.cuda.is_available())


# ---- empty_cache 节流：推理期 no-op，真回收只发生在 allow 窗口 ----
# 真实函数在模块导入时存档；torch.cuda.empty_cache 被换成"仅 allow 窗口内转发"的
# 壳。上游 CosyVoice2Model.tts（cli/model.py:392-394）每分句收尾都调一次
# empty_cache()+current_stream().synchronize()，而同尺寸下一句立刻重新 alloc，
# 纯同步开销。
_REAL_EMPTY_CACHE = torch.cuda.empty_cache
_EMPTY_CACHE_ALLOWED = False


def _make_throttled_empty_cache(real):
    """生成节流版 empty_cache。闭包只读模块级 _EMPTY_CACHE_ALLOWED，因此测试
    可以直接翻该开关验证两种行为，不必真碰 GPU。"""
    def throttled_empty_cache():
        if _EMPTY_CACHE_ALLOWED:
            real()
    return throttled_empty_cache


def _install_empty_cache_throttle() -> bool:
    """把 torch.cuda.empty_cache 换成节流版。仅在旋钮打开**且**有 CUDA 时安装
    （CPU lane 上上游自己就有 is_available 守卫，无需节流）。
    安全性依据：PYTORCH_ALLOC_CONF=expandable_segments:True 在 import torch
    前已设置（模块顶部），缓存块可整体归还/扩张，跳过 empty_cache 不会碎片螺旋。"""
    if not (EMPTY_CACHE_THROTTLE and torch.cuda.is_available()):
        return False
    torch.cuda.empty_cache = _make_throttled_empty_cache(_REAL_EMPTY_CACHE)
    return True


_EMPTY_CACHE_THROTTLED = _install_empty_cache_throttle()


def _cleanup_after_generation():
    global _EMPTY_CACHE_ALLOWED
    for _ in range(3):
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        # allow 窗口：只有这里（成功与 OOM 异常两条路径都走本函数）的
        # empty_cache 是真调用，其余一律被节流壳吃掉。
        _EMPTY_CACHE_ALLOWED = True
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        finally:
            _EMPTY_CACHE_ALLOWED = False


class VoiceCache:
    """add_zero_shot_spk 结果只在进程内注册（不写 spk2info.pt：模型目录
    是只读快照，音色真相在 voices.yaml，重启后按需重建）。

    缓存键含参考文件的 (mtime,size) 与逐字稿：注册表里同名音色被 replace
    后，签名变化 → 重新提特征，不再吃进程内的陈旧 embedding。"""

    def __init__(self, cosy):
        self.cosy = cosy
        self.registered: dict[str, tuple] = {}

    @staticmethod
    def _sig(prompt_wav: str, prompt_text: str) -> tuple:
        try:
            st = os.stat(prompt_wav)
            return (st.st_mtime_ns, st.st_size, prompt_text)
        except OSError:
            return (0, 0, prompt_text)

    def ensure(self, voice_id: str, prompt_text: str, prompt_wav: str):
        sig = self._sig(prompt_wav, prompt_text)
        if self.registered.get(voice_id) == sig:
            return
        full_text = f"{INSTRUCT_SYSTEM}{prompt_text}"
        if not self.cosy.add_zero_shot_spk(full_text, prompt_wav, voice_id):
            raise RuntimeError(f"add_zero_shot_spk failed for {voice_id}")
        self.registered[voice_id] = sig
        logger.info(f"voice registered: {voice_id}")


class InstructPromptCache:
    """instruct2 逐句重复提取参考音频特征的缓存（本文件的主收益）。

    上游 frontend_zero_shot（cli/frontend.py:168-189）每分句都会重跑三个
    "只依赖 prompt_wav" 的提取：_extract_speech_feat / _extract_speech_token /
    _extract_spk_embedding。它们跑两个 CPU onnxruntime 模型（campplus.onnx
    27MB、speech_tokenizer_v3.onnx 925MB），150 字台词约 8 分句 → 7 次纯冗余。

    键 = 参考音频签名 (mtime_ns, size)，沿用 VoiceCache._sig 的写法，**不含
    文本/text_frontend**（这三项与文本无关）——这正是跨分句复用的前提。
    音色被 replace（素材文件变化）后签名变化 → 自动重新提取，与 VoiceCache
    的失效语义一致。

    命中一律返回 clone，入库则存原件（不 clone）：frontend.py:177 唯一的就地
    改写是 speech_feat_len[:] = ... / speech_token_len[:] = ...，那两次写落在
    **返回给调用方的对象**上（命中时已经是 clone），缓存里的原件不被触碰。
    另外三个对象（speech_feat / speech_token / embedding）只被 rebind、不被
    就地改：cli/model.py:110/118 从 shape[1] 重建 token len，
    cli/model.py:142/299/432 从 shape[1] 重建 feat len。所以入库 clone 是纯
    浪费，命中 clone 才是必需的那一个（frontend_instruct2 还会 del model_input
    的键）。命中与重新提取逐位一致。

    条目上限 MAX_ENTRIES（FIFO 逐出）：长命 worker 换音色不涨内存。"""

    METHODS = ("_extract_speech_feat", "_extract_speech_token",
               "_extract_spk_embedding")
    MAX_ENTRIES = 8

    def __init__(self, cosy):
        self.cosy = cosy
        self._entries: dict[tuple, dict] = {}   # 插入序即 FIFO 逐出序
        self.hits = 0
        self.misses = 0
        self.saved_extractions = 0
        self.install()

    # ---- 安装：把三个绑定方法换成记忆化壳 ----
    def install(self):
        frontend = getattr(self.cosy, "frontend", None)
        if frontend is None:
            return False
        armed = 0
        for name in self.METHODS:
            orig = getattr(frontend, name, None)
            if not callable(orig):
                continue
            # 故意绕开 nn.Module.__setattr__ 的 parameter/module 路由，避免
            # 上游将来新增同名子模块/参数时把包装器截走或写坏
            object.__setattr__(frontend, name, self._wrap(name, orig))
            armed += 1
        if armed != len(self.METHODS):
            logger.warning(f"prompt feat cache: only {armed}/{len(self.METHODS)} "
                           "extractors armed (upstream signature change?)")
        return armed > 0

    def _wrap(self, name, orig):
        def wrapper(prompt_wav, *args, **kwargs):
            sig = self._sig(prompt_wav)
            if sig is not None:
                entry = self._entries.get(sig)
                if entry is not None and name in entry:
                    self.hits += 1
                    self.saved_extractions += 1
                    return self._clone(entry[name])
            result = orig(prompt_wav, *args, **kwargs)
            if sig is not None:
                entry = self._entries.get(sig)
                if entry is None:
                    while len(self._entries) >= self.MAX_ENTRIES:
                        self._entries.pop(next(iter(self._entries)))
                    entry = self._entries[sig] = {}
                # 存原件（不再 clone）：唯一的就地改写是 frontend.py:177 的
                # speech_feat_len[:] / speech_token_len[:]，落点已是命中时
                # clone 出去的返回值，缓存里的原件不受影响；其余三个对象只被
                # rebind 不被就地写（见类 docstring）
                entry[name] = result
                self.misses += 1
            return result
        return wrapper

    @staticmethod
    def _sig(prompt_wav: str):
        try:
            st = os.stat(prompt_wav)
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    @staticmethod
    def _clone(value):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, tuple):
            return tuple(InstructPromptCache._clone(v) for v in value)
        if isinstance(value, list):
            return [InstructPromptCache._clone(v) for v in value]
        if isinstance(value, dict):
            return {k: InstructPromptCache._clone(v) for k, v in value.items()}
        return value

    def snapshot(self) -> dict:
        """累计计数快照：run_task 用前后差值得到"本 job"的命中数。"""
        return {"hits": self.hits, "misses": self.misses,
                "saved_extractions": self.saved_extractions}

    def stats(self) -> dict:
        out = self.snapshot()
        out["entries"] = len(self._entries)
        out["max_entries"] = self.MAX_ENTRIES
        return out


class PerfTracker:
    """分阶段计时（只包不改，逐位一致）。

    flow/hift 直接包 cosy.model.{flow,hift}.inference；LLM 跑在上游
    cli/model.py:188 的后台线程里，主线程拿不到诚实墙钟，所以只包
    llm.inference_wrapper 统计"生成 token 数 + 整个 generator 排空的墙钟"
    （含后台线程 join 前的等待，是上限而非精确值，回执里如实给）。"""

    def __init__(self, cosy, prompt_cache=None):
        self.flow_s = 0.0
        self.hift_s = 0.0
        self.llm_s = 0.0
        self.llm_tokens = 0
        self.installed = False
        self.prompt_cache = prompt_cache
        # 尚未完成的 CUDA event 测量（field, start, end）
        self._pending: list = []
        # 每 job 的缓存增量基线，由 reset()（每个 job 开头）刷新
        self._cache_baseline = (self.prompt_cache.snapshot()
                                if self.prompt_cache is not None
                                else {"hits": 0, "misses": 0,
                                      "saved_extractions": 0})
        self.install(cosy)

    def install(self, cosy) -> bool:
        model = getattr(cosy, "model", None)
        if model is None:
            return False
        armed = 0
        for attr, field in (("flow", "flow_s"), ("hift", "hift_s")):
            mod = getattr(model, attr, None)
            fn = getattr(mod, "inference", None)
            if not callable(fn):
                continue
            # 故意绕开 nn.Module.__setattr__ 的 parameter/module 路由，避免
            # 上游将来新增同名子模块/参数时把包装器截走或写坏
            object.__setattr__(mod, "inference", self._wrap_stage(fn, field))
            armed += 1
        llm = getattr(model, "llm", None)
        fn = getattr(llm, "inference_wrapper", None)
        if callable(fn):
            # 同上：绕开 nn.Module.__setattr__ 路由
            object.__setattr__(llm, "inference_wrapper", self._wrap_llm(fn))
            armed += 1
        self.installed = armed > 0
        return self.installed

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _drain_events(self):
        """把已完成的 CUDA event 计时累加进字段。elapsed_time 要求 end 事件
        已排完，否则抛 "device not ready"；所以只收 query()==True 的（已完成）
        测量，未完成的留在 pending 里等下次 drain——**不**为计时 synchronize
        主线程（这正是本类不用 barrier 的原因）。"""
        still = []
        for field, start, end in self._pending:
            if end.query():
                # elapsed_time 单位是毫秒
                self._add(field, start.elapsed_time(end) / 1000.0)
            else:
                still.append((field, start, end))
        self._pending = still

    def _wrap_stage(self, fn, field):
        """flow/hift 计时：CUDA 上记一对 event（每次调用新建，事件不能在还有
        未决测量时复用），由 perf_meta() 统一 drain，主线程全程零 barrier；
        没有 CUDA 时退回 perf_counter。"""
        def wrapper(*args, **kwargs):
            if torch.cuda.is_available():
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                try:
                    return fn(*args, **kwargs)
                finally:
                    end.record()
                    self._pending.append((field, start, end))
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                self._add(field, time.perf_counter() - t0)
        return wrapper

    def _add(self, field: str, seconds: float):
        setattr(self, field, getattr(self, field) + seconds)

    def _wrap_llm(self, fn):
        def wrapper(*args, **kwargs):
            t0 = time.perf_counter()
            n = 0
            try:
                for out in fn(*args, **kwargs):
                    n += 1
                    yield out
            finally:
                self._sync()
                self.llm_tokens += n
                self.llm_s += time.perf_counter() - t0
        return wrapper

    def reset(self):
        """每个 job 开始时清零：回执里的分阶段耗时只覆盖本 job。"""
        self.flow_s = 0.0
        self.hift_s = 0.0
        self.llm_s = 0.0
        self.llm_tokens = 0
        self._pending = []
        # 缓存增量基线跟着 job 走，perf_meta() 里算"本 job"命中数
        self._cache_baseline = (self.prompt_cache.snapshot()
                                if self.prompt_cache is not None
                                else {"hits": 0, "misses": 0,
                                      "saved_extractions": 0})

    def perf_meta(self, e2e_s: float) -> dict:
        # 先把已完成的 CUDA event 收干净，stage_seconds 才是本 job 的完整值
        self._drain_events()
        tps = round(self.llm_tokens / self.llm_s, 2) if self.llm_s > 0 else None
        # 缓存增量：没装 prompt_cache 时三个键给 0（真实可达，不再是死代码）
        now = (self.prompt_cache.snapshot() if self.prompt_cache is not None
               else self._cache_baseline)
        delta = {k: now[k] - self._cache_baseline[k] for k in self._cache_baseline}
        return {
            "tf32": bool(TF32),
            "fp16": _fp16_effective(),
            "instruct_cache_hits": delta["hits"],
            "instruct_cache_misses": delta["misses"],
            "instruct_cache_saved_extractions": delta["saved_extractions"],
            "empty_cache_throttled": bool(_EMPTY_CACHE_THROTTLED),
            # 半武装（只装上一两个阶段）时这里为 False，回执不会拿 0.0 冒充
            "instrumented": bool(self.installed),
            "stage_seconds": {
                "flow": round(self.flow_s, 3),
                "hift": round(self.hift_s, 3),
                "e2e": round(e2e_s, 3),
            },
            "llm_tokens": self.llm_tokens,
            "llm_tokens_per_s": tps,
        }


def _soft_limit(wav: torch.Tensor, knee: float = 0.9, ceiling: float = 0.995):
    """Broadcast-grade safety net (avoid clipping): above the knee the
    signal is tanh-compressed toward `ceiling` so PCM16 never hard-clips.
    Only touches samples already over the knee — inaudible for clean takes."""
    a = wav.abs()
    if float(a.max()) <= knee:
        return wav, 0
    over = a > knee
    span = ceiling - knee
    limited = torch.sign(wav) * (knee + span * torch.tanh((a - knee) / span))
    return torch.where(over, limited, wav), int(over.sum())


def _audio_metrics(wav: torch.Tensor, sr: int) -> dict:
    """技术验收指标：峰值/响度/削波样本数。"""
    import math
    a = wav.abs()
    peak = float(a.max()) if a.numel() else 0.0
    rms = float(wav.pow(2).mean().sqrt()) if wav.numel() else 0.0
    return {
        "peak_dbfs": round(20 * math.log10(peak), 2) if peak > 0 else -120.0,
        "rms_dbfs": round(20 * math.log10(rms), 2) if rms > 0 else -120.0,
        "clipped_samples": int((a >= 0.999).sum()),
    }


def run_task(cosy: AutoModel, voices: VoiceCache, task: dict,
             prompt_cache: "InstructPromptCache | None" = None,
             perf_tracker: "PerfTracker | None" = None) -> tuple[str, dict]:
    t_start = time.perf_counter()
    if perf_tracker is not None:
        perf_tracker.reset()
    text = task["text"]
    speed = float(task.get("speed", 1.0))
    seed = int(task.get("seed", 42))
    out_sr = int(task.get("sample_rate", 48000))
    dur_limit = task.get("duration_limit_s")
    prompt_wav = task["prompt_wav"]
    if not prompt_wav or not os.path.exists(prompt_wav):
        raise ValueError(f"reference audio missing: {prompt_wav!r}")
    if seed >= 0:
        set_all_random_seed(seed)
    else:
        set_all_random_seed(torch.randint(0, 2**31, (1,)).item())

    instruct = task.get("instruct_text")
    voice_id = task["voice_id"]
    tfe = bool(task.get("text_frontend", True))
    chunks = []
    if instruct:
        gen = cosy.inference_instruct2(text, instruct, prompt_wav, stream=False,
                                       speed=speed, text_frontend=tfe)
    else:
        voices.ensure(voice_id, task["prompt_text"], prompt_wav)
        gen = cosy.inference_zero_shot(text, "", "", zero_shot_spk_id=voice_id,
                                       stream=False, speed=speed, text_frontend=tfe)
    for out in gen:
        chunks.append(out["tts_speech"])
    if not chunks:
        raise RuntimeError("empty synthesis result")
    wav = torch.cat(chunks, dim=1).float()
    # 干声必须是单声道（可直接进剪辑轨道）；模型偶发多声道时坍缩到均值
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    wav, limited_n = _soft_limit(wav)
    model_sr = cosy.sample_rate
    if out_sr != model_sr:
        wav = torchaudio.functional.resample(wav, model_sr, out_sr)

    out_dir = Path(task.get("output_dir") or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{task['job_id']}.wav"
    torchaudio.save(str(out_path), wav, out_sr, encoding="PCM_S", bits_per_sample=16)
    duration_s = round(wav.shape[1] / out_sr, 3)
    # 溢出只做报告，绝不截断/自动加速（保完整句尾）
    overflow = bool(dur_limit) and duration_s > float(dur_limit)
    e2e_s = time.perf_counter() - t_start
    meta = {
        "duration_s": duration_s,
        "sample_rate": out_sr,
        "model_sample_rate": model_sr,
        "channels": int(wav.shape[0]),
        "voice_id": voice_id,
        "mode": "instruct2" if instruct else "zero_shot",
        "device": "cpu" if LANE == "cpu" else "cuda",
        "seed_used": seed,
        "instruction": task.get("instruction") or None,
        "speed": speed,
        "text_frontend": tfe,
        **_audio_metrics(wav, out_sr),
    }
    if limited_n:
        meta["soft_limited_samples"] = limited_n
    if dur_limit:
        meta["duration_limit_s"] = float(dur_limit)
        meta["overflow"] = overflow
    # 每 job 一条 INFO（不逐句打）：缓存命中/逐出对运维可见，与埋点开关无关
    if prompt_cache is not None:
        st = prompt_cache.stats()
        logger.info(
            f"prompt feat cache: entries={st['entries']}/{st['max_entries']} "
            f"total misses={st['misses']} hits={st['hits']} "
            f"saved={st['saved_extractions']}")
    # 性能回执：装了 tracker 就一定出（带诚实的 0/半武装标记），不因旋钮组合省略
    if perf_tracker is not None:
        meta["perf"] = perf_tracker.perf_meta(e2e_s)
    return str(out_path), meta


def main():
    try:
        flags = fcntl.fcntl(sys.stdin.fileno(), fcntl.F_GETFL)
        fcntl.fcntl(sys.stdin.fileno(), fcntl.F_SETFL, flags | os.O_NONBLOCK)
    except Exception:
        pass

    logger.info(f"loading CosyVoice3 from {MODEL_DIR} (repo {REPO_DIR}) lane={LANE}")
    try:
        cosy = AutoModel(model_dir=MODEL_DIR, fp16=_fp16_effective())
        voices = VoiceCache(cosy)
        send_status("loaded", sample_rate=cosy.sample_rate)
        logger.info(f"model loaded, sr={cosy.sample_rate} "
                    f"fp16={_fp16_effective()} lane={LANE}")
    except Exception as e:
        logger.fatal(f"model load failed: {e}")
        send_status("error", error=str(e)[:500])
        return

    # ---- 启动期补丁（都在 AutoModel 成功之后，逐个可独立关掉）----
    prompt_cache = InstructPromptCache(cosy) if INSTRUCT_CACHE else None
    if prompt_cache is not None:
        logger.info(f"prompt feat cache armed (max {InstructPromptCache.MAX_ENTRIES} "
                    "signatures, per-sentence extractions reused)")
    perf_tracker = PerfTracker(cosy, prompt_cache) if PERF_TRACK else None
    if perf_tracker is not None:
        logger.info(
            f"perf tracker armed (installed={perf_tracker.installed}, "
            f"prompt_cache={'yes' if prompt_cache is not None else 'no'})")
    if _EMPTY_CACHE_THROTTLED:
        logger.info("empty_cache throttled: no-op during inference, real reclaim only "
                    "in _cleanup_after_generation")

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
                       "mode": task.get("mode", "t2a")})
        try:
            path, meta = run_task(cosy, voices, task, prompt_cache=prompt_cache,
                                  perf_tracker=perf_tracker)
            send_callback({"job_id": job_id, "status": "success", "path": path,
                           "meta": meta, "completed_at": datetime.now().isoformat()})
            _cleanup_after_generation()
        except torch.cuda.OutOfMemoryError as e:
            _cleanup_after_generation()
            send_callback({"job_id": job_id, "status": "failed",
                           "error": f"vram OOM: {e}", "error_type": "oom_error",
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
