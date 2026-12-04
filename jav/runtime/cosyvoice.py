"""CosyVoiceBackend: manages the CosyVoice3 TTS worker subprocess
(same stdin/callback protocol as ZitBackend, separate interpreter + repo)."""
from __future__ import annotations

from .. import config
from .base import BackendCrash
from .subprocess_worker import SubprocessWorkerBackend


class CosyVoiceBackend(SubprocessWorkerBackend):
    kind = "cosyvoice_subprocess"
    label = "cosyvoice"

    def preflight(self):
        if not (config.COSYVOICE_REPO_DIR / "cosyvoice").is_dir():
            raise BackendCrash(f"CosyVoice repo missing at {config.COSYVOICE_REPO_DIR}")
        if not (config.COSYVOICE_WEIGHTS_DIR / "cosyvoice3.yaml").is_file():
            raise BackendCrash(f"CosyVoice3 weights missing at {config.COSYVOICE_WEIGHTS_DIR}")
        if not config.COSYVOICE_PYTHON_BIN or not __import__("pathlib").Path(
                config.COSYVOICE_PYTHON_BIN).exists():
            raise BackendCrash(f"cosyvoice interpreter missing: {config.COSYVOICE_PYTHON_BIN}")

    def env_vars(self) -> dict[str, str]:
        """Worker 进程环境：GPU lane 与 CPU lane 共享同一组性能旋钮。

        旋钮名（CV_*）由 worker 侧契约固定，此处只做 JAV_CV_* -> CV_* 的翻译：
          CV_TF32                  JAV_CV_TF32                  默认开。sm_120 上
                                  matmul/conv 默认不开 TF32，开是用显存带宽换
                                  吞吐；**会改数值**，故进缓存键指纹。
          CV_FP16                  JAV_CV_FP16                  默认关。可选 fp16
                                  autocast；同样**改数值**，也进指纹。CPU lane
                                  下 worker 自行 no-op（无需在此分流）。
          CV_INSTRUCT_CACHE        JAV_CV_INSTRUCT_CACHE        默认开。缓存 instruct2
                                  参考音频特征（campplus + speech_tokenizer），
                                  省掉每分句两次 CPU onnxruntime——这是 instruct2
                                  RTF 2.5-2.8 的最大单点开销。逐位一致。
          CV_EMPTY_CACHE_THROTTLE  JAV_CV_EMPTY_CACHE_THROTTLE  默认开。不再每分句
                                  empty_cache()+synchronize（同尺寸下一句立刻
                                  重新 alloc，纯同步开销）。逐位一致。
          CV_PERF_TRACK            JAV_CV_PERF_TRACK            默认关。分阶段耗时埋点，
                                  回执 meta["perf"] 才出各阶段耗时/缓存命中数；
                                  只观测、不改数值，纯排障用（埋点自身有开销）。

        注意：三个"逐位一致"的旋钮与 CV_PERF_TRACK **故意不**进 provider
        缓存键（见 config.COSYVOICE_PERF_FINGERPRINT），开着它们不会让旧缓存失效
        ——它们要么逐位一致，要么只影响回执字段，都不改生成字节。
          CV_TRIL_MASK_FAST 已删除（2026-11-11 实测净回归，勿加回）：tril mask
        由调用方 llm.py:540 每个解码步现造，补丁打在 callee 上省不掉那次构造，
        替代方案却每步多分配一次，净亏约 1ms/句。
        """
        env = {
            "CV_REPO_DIR": str(config.COSYVOICE_REPO_DIR),
            "CV_MODEL_DIR": str(config.COSYVOICE_WEIGHTS_DIR),
            "CV_WORKER_IDLE_TIMEOUT": str(max(self.profile.idle_unload_s + 300, 1800)),
            "CV_TF32": "1" if config.COSYVOICE_TF32 else "0",
            "CV_FP16": "1" if config.COSYVOICE_FP16 else "0",
            "CV_INSTRUCT_CACHE": "1" if config.COSYVOICE_INSTRUCT_CACHE else "0",
            "CV_EMPTY_CACHE_THROTTLE":
                "1" if config.COSYVOICE_EMPTY_CACHE_THROTTLE else "0",
            # 埋点开关：fail-closed 默认关（config 侧同默认），只影响回执
            # 字段，不进缓存键指纹。
            "CV_PERF_TRACK": "1" if config.COSYVOICE_PERF_TRACK else "0",
        }
        if not self.profile.gpu:
            # CPU 兜底通道：torch 必须看不到 CUDA（worker 在 import torch 前生效），
            # 线程数显式限死，避免和 GPU runtime 的宿主侧负载抢全部核心。
            # 性能旋钮不在这里分流：CPU lane 同样需要特征缓存（RTF≈2.0，收益
            # 比例一样大），而 fp16/tf32 由 worker 在 CPU 上自行 no-op。
            env.update({
                "CV_LANE": "cpu",
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": str(config.COSYVOICE_CPU_THREADS),
                "MKL_NUM_THREADS": str(config.COSYVOICE_CPU_THREADS),
            })
        return env
