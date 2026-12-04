"""Dynamic capability discovery (JAV-DESIGN 5): weights present + manifest
exists + hardware validated. Interface existing != hardware validated.

验证状态的真相源（2026-12-04 起）：
  1. jobs 表里该 provider.workflow 有过 completed 记录 → 已验证（只增不删，
     任务表无清理逻辑，不会再像 11-15 那样因一个 json 文件丢失而全线回退）；
  2. capability_flags.json 只做运维**覆盖**：`true` = 预放行（首次验证 smoke
     用），`false` = 吊销（优先级最高）；文件缺失/被删 = 无覆盖，不再等于
     "全部未验证"。
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

from . import config
from . import voices
from .models import PROVIDER_WORKFLOWS

# Workflows whose provider templates are implemented in code.
IMPLEMENTED = {"zit.t2i", "zit.i2i", "zit.inpaint",
               "ltx25.t2v", "ltx25.i2v", "ltx25.flf2v", "ltx25.a2v", "ltx25.ia2v", "ltx25.bbox_control",
               "ltx25.union_control", "ltx25.motion_control", "ltx25.inpaint",
               "ltx25.outpaint", "ltx25.ic_lora",
                "mh3.t2v", "mh3.i2v", "mh3.fl2v", "mh3.ref2v", "mh3.fun_control",
                "mh3.multiframe", "cosyvoice.t2a", "qwen3tts.voice_design",
                "qwen3tts.voice_clone"}

# Operator overrides on top of the jobs-table record (see module docstring).
FLAGS_FILE = Path(config.DATA_DIR) / "capability_flags.json"
_LAST_GOOD_FLAGS: dict | None = None


def _load_flags() -> dict:
    global _LAST_GOOD_FLAGS
    if FLAGS_FILE.exists():
        try:
            flags = json.loads(FLAGS_FILE.read_text())
            _LAST_GOOD_FLAGS = flags
            return flags
        except Exception:
            if _LAST_GOOD_FLAGS is not None:
                return _LAST_GOOD_FLAGS  # torn/corrupt write: keep last good
            return {}
    return {}


def _template_files(provider: str, workflows: list[str] | None = None) -> set[str]:
    """Every .safetensors referenced by the provider's workflow templates
    (any *_name loader key of any node: unet/vae/clip/lora/model_name/name),
    so the weight gate can never green-light a workflow whose loader target
    was purged. workflows=None sweeps ALL *.api.json in the provider dir —
    variant templates (upscale/v2v) gate exactly like base ones."""
    keys = ("vae_name", "unet_name", "clip_name", "lora_name", "model_name", "name")
    names: set[str] = set()
    root = config.BASE_DIR / "jav" / "workflows" / provider
    tpls = (sorted(root.glob("*.api.json")) if workflows is None
            else [root / f"{wf}.api.json" for wf in workflows])
    for tpl in tpls:
        if not tpl.exists():
            continue
        try:
            graph = json.loads(tpl.read_text())
        except Exception:
            continue
        stack = [graph]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, str) and k in keys and v.endswith(".safetensors"):
                        names.add(v)
                    elif isinstance(v, (dict, list)):
                        stack.append(v)
            elif isinstance(node, list):
                stack.extend(n for n in node if isinstance(n, (dict, list)))
    return names


_MH3_MODEL_SUBDIRS = ("diffusion_models", "text_encoders", "vae", "loras",
                      "checkpoints", "model_patches", "latent_upscale_models")


def _weights_for(profile: str, workflow: str | None = None) -> tuple[bool, str]:
    """Return (present, detail) for the profile's big weights on disk.
    workflow 区分同一 profile 内的多 checkpoint（qwen3tts: design/clone）。"""
    if profile == "zit":
        ok = config.ZIT_WEIGHTS_DIR.is_dir() and any(
            (config.ZIT_WEIGHTS_DIR / p).exists()
            for p in ("model_index.json", "transformer"))
        return ok, "Z-Image-Turbo diffusers snapshot"
    if profile == "ltx25":
        m = config.COMFYUI_DIR / "models"
        need = _template_files("ltx25")  # full sweep incl. .upscale/.v2v variants:
        # ic_lora_v2v (cinemagraph lora) and the upscale models are loader targets
        # of shipped graphs and must gate the provider too (fail-closed over-gating
        # is the safe direction for a per-profile gate).
        missing = [n for n in sorted(need)
                   if not any((m / sub / n).exists() for sub in _MH3_MODEL_SUBDIRS)]
        return not missing, f"LTX 2.5 weights missing {missing}"
    if profile.startswith("mh3"):
        kind = "ref2va" if profile.endswith("ref2va") else "fl2va"
        m = config.COMFYUI_DIR / "models"
        wfs = [w for w, p in PROVIDER_WORKFLOWS["mh3"].items() if p == profile]
        need = _template_files("mh3", wfs)
        need |= {f"minimax_h3_{kind}_pruned_int8_convrot.safetensors",
                 "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                 "minimax_h3_audio_vae_fp32.safetensors"}
        from .providers.mh3 import TURBO_LORA  # code-injected loras, not in templates
        need |= set(TURBO_LORA.values())
        missing = [n for n in sorted(need)
                   if not any((m / sub / n).exists() for sub in _MH3_MODEL_SUBDIRS)]
        return not missing, f"MiniMax H3 {kind} weights missing {missing}"
    if profile == "cosyvoice":
        m = config.COSYVOICE_WEIGHTS_DIR
        r = config.COSYVOICE_REPO_DIR
        need = ["cosyvoice3.yaml", "llm.pt", "flow.pt", "hift.pt",
                "campplus.onnx", "speech_tokenizer_v3.onnx"]
        missing = [n for n in need if not (m / n).exists()]
        if not (m / "CosyVoice-BlankEN").is_dir():
            missing.append("CosyVoice-BlankEN/")
        if not (r / "cosyvoice").is_dir():
            missing.append("repo:cosyvoice/")
        if not (r / "third_party" / "Matcha-TTS").is_dir():
            missing.append("repo:third_party/Matcha-TTS/")
        return not missing, f"CosyVoice3 files missing {missing}"
    if profile == "qwen3tts":
        # 两个 workflow 各查各的 checkpoint：design 缺 VD 不影响 clone 可用，反之亦然
        if workflow == "voice_clone":
            m = config.QWEN3TTS_BASE_WEIGHTS_DIR
        else:
            m = config.QWEN3TTS_WEIGHTS_DIR
        need = ["model.safetensors", "config.json", "generation_config.json",
                "preprocessor_config.json", "tokenizer_config.json",
                "vocab.json", "merges.txt",
                "speech_tokenizer/model.safetensors",
                "speech_tokenizer/config.json",
                "speech_tokenizer/preprocessor_config.json"]
        missing = [n for n in need if not (m / n).is_file()]
        return not missing, f"Qwen3-TTS {m.name} files missing {missing}"
    return False, "unknown profile"


_CAPS_TTL_S = 5.0
_CAPS_CACHE: tuple[object, float, dict] | None = None


def capabilities() -> dict:
    # Cached (flags-mtime + short TTL): POST /v1/jobs calls is_available per
    # job (batch = 64x) and a full disk re-scan on the event loop is waste.
    # Invalidation on FLAGS_FILE mtime keeps operator/test writes immediate.
    global _CAPS_CACHE
    now = time.monotonic()
    fkey = FLAGS_FILE.stat().st_mtime_ns if FLAGS_FILE.exists() else None
    if (_CAPS_CACHE is not None and _CAPS_CACHE[0] == fkey
            and now - _CAPS_CACHE[1] < _CAPS_TTL_S):
        return _CAPS_CACHE[2]
    out = _capabilities_compute()
    _CAPS_CACHE = (fkey, now, out)
    return out


def _validated_from_jobs() -> set[str]:
    """{"provider.workflow"} that have ever completed on this box. Read-only
    connection per call (cached by capabilities() TTL); any DB error → empty
    set, i.e. falls back to flags/defaults — never raises into the API."""
    try:
        con = sqlite3.connect(f"file:{config.DB_PATH}?mode=ro", uri=True, timeout=2)
        try:
            rows = con.execute("SELECT DISTINCT provider, workflow FROM jobs "
                               "WHERE status='completed'").fetchall()
        finally:
            con.close()
        return {f"{p}.{w}" for p, w in rows}
    except Exception:
        return set()


# 计入 degraded 的不可用原因前缀：这些都意味着"本该能用却用不了"。
# 运维显式关闭（disabled/revoked）与模板未实现属于预期状态，不算降级。
_DEGRADED_REASONS = ("weights missing", "not validated")


def degraded() -> list[dict]:
    """Workflows that are implemented + enabled but currently unavailable.
    /v1/health 据此报告 status=degraded——11-15 flags 丢失后视频全线 415 三周
    无人察觉，因为 health 一直是 healthy。"""
    out = []
    for provider, v in capabilities().items():
        for wf, e in v["workflows"].items():
            if not e["available"] and e.get("reason", "").startswith(_DEGRADED_REASONS):
                out.append({"workflow": f"{provider}.{wf}", "reason": e["reason"]})
    return out


def _capabilities_compute() -> dict:
    flags = _load_flags()
    done = _validated_from_jobs()
    profiles = config.load_profiles()
    out: dict = {}
    for provider, wfmap in PROVIDER_WORKFLOWS.items():
        out[provider] = {"workflows": {}}
        for wf, profile in sorted(wfmap.items()):
            key = f"{provider}.{wf}"
            entry: dict = {"available": False, "runtime": profile}
            if key not in IMPLEMENTED:
                entry["reason"] = "template not implemented yet"
            elif not profiles[profile].enabled:
                entry["reason"] = "runtime disabled by operator"
            else:
                present, detail = _weights_for(profile, wf)
                if not present:
                    entry["reason"] = f"weights missing: {detail}"
                elif flags.get(key) is False:
                    entry["reason"] = "revoked by operator"
                elif not (flags.get(key) or key in done or provider == "zit"):
                    entry["reason"] = "not validated on this hardware"
                else:
                    entry["available"] = True
            out[provider]["workflows"][wf] = entry
    if "cosyvoice" in out:
        out["cosyvoice"]["model"] = _cosyvoice_model_info()
    if "qwen3tts" in out:
        out["qwen3tts"]["model"] = _qwen3tts_model_info()
    return out


def _cosyvoice_weights_fingerprint() -> str | None:
    """llm.pt sha from the registered weights manifest (audit_weights output)."""
    try:
        data = json.loads((Path(config.DATA_DIR) / "weights.json").read_text())
        key = str(config.COSYVOICE_WEIGHTS_DIR / "llm.pt")
        return (data.get(key) or {}).get("sha256", "")[:12] or None
    except Exception:
        return None


def _cosyvoice_model_info() -> dict:
    import subprocess
    try:
        code_rev = subprocess.run(
            ["git", "-C", str(config.COSYVOICE_REPO_DIR), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        code_rev = None
    return {
        "name": config.COSYVOICE_MODEL_NAME,
        "weights": config.COSYVOICE_MODEL_REPO,
        "weights_fingerprint": _cosyvoice_weights_fingerprint(),
        "code_revision": code_rev,
        "native_sample_rate": config.COSYVOICE_NATIVE_SR,
        "voice_cloning": "zero-shot (10-15 s reference take + verbatim transcript)",
        "features": {
            "instruction": True,       # inference_instruct2, per-sentence delivery control
            "pinyin_hotfix": True,     # [j][ǐ] inline polyphone marks pass through verbatim
            "text_frontend": True,     # wetext normalizes numbers/abbreviations
            "mono_lossless_wav": True,
        },
        # 音色 kind 枚举以 voices 注册表为单一事实源（voices._KINDS 已含
        # "designed"=qwen3tts 音色设计产物登记的固定音色）；此处直接引用，
        # 避免"能力清单说三种、注册表收四种"的漂移把客户端挡在门外。
        "voice_kinds": list(voices._KINDS),
    }


def _qwen3tts_weights_fingerprint(data, which: str = "design") -> str | None:
    """model.safetensors sha from the registered weights manifest.

    data 是调用方已经读好的 manifest 解析结果（dict）：weights.json 体积不小，
    而 capabilities() 在 TTL 缓存窗口内会被 POST /v1/jobs（batch = 64x）反复
    触发，每个 model info 都重读重解析整份文件是纯浪费。行为与原来一致：
    同样的 sha 前 12 位、同样的 None-on-failure。"""
    try:
        root = (config.QWEN3TTS_BASE_WEIGHTS_DIR if which == "base"
                else config.QWEN3TTS_WEIGHTS_DIR)
        key = str(root / "model.safetensors")
        return (data.get(key) or {}).get("sha256", "")[:12] or None
    except Exception:
        return None


# faster_qwen3_tts 的引擎版本号：import 一次就够（它会把 qwen-tts-hf 全家桶
# 拉进解释器），缓存成模块级字面量，后续 recompute 直接复用；装不上则缓存
# "not installed" 提示串，不再每次 try/except 重试。
_ENGINE_STR: str | None = None
_ENGINE_LOCK = threading.Lock()


def _qwen3tts_engine_str() -> str:
    global _ENGINE_STR
    if _ENGINE_STR is not None:
        return _ENGINE_STR
    with _ENGINE_LOCK:
        if _ENGINE_STR is None:
            try:
                import faster_qwen3_tts
                _ENGINE_STR = (f"faster-qwen3-tts "
                               f"{getattr(faster_qwen3_tts, '__version__', '?')}")
            except Exception:
                _ENGINE_STR = "faster-qwen3-tts (not installed in service env)"
    return _ENGINE_STR


def _qwen3tts_model_info() -> dict:
    # weights.json 每次调用只读一次（两个指纹共用同一份解析结果）；
    # 引擎版本号走模块级缓存（见 _qwen3tts_engine_str）。
    try:
        manifest = json.loads((Path(config.DATA_DIR) / "weights.json").read_text())
    except Exception:
        manifest = {}
    return {
        "name": config.QWEN3TTS_MODEL_NAME,
        "weights": config.QWEN3TTS_MODEL_REPO,
        "weights_fingerprint": _qwen3tts_weights_fingerprint(manifest, "design"),
        "engine": _qwen3tts_engine_str(),
        "native_sample_rate": config.QWEN3TTS_NATIVE_SR,
        "languages": list(config.QWEN3TTS_LANGUAGES),
        "workflows": {
            "voice_design": {
                "checkpoint": config.QWEN3TTS_MODEL_NAME,
                "input": "text + natural-language timbre description (instruct)",
                "pinning": "none — every call re-samples a fresh timbre",
            },
            "voice_clone": {
                "checkpoint": config.QWEN3TTS_BASE_MODEL_NAME,
                "weights_fingerprint": _qwen3tts_weights_fingerprint(manifest, "base"),
                "input": "text + 3s reference take + verbatim transcript "
                         "(GET /v1/voices registry, or inline reference_audio+reference_text)",
                "pinning": "register the reference once via POST /v1/voices, "
                           "then reuse the voice_id across lines",
            },
        },
        "features": {
            "voice_design": True,       # instruct 自然语言音色描述（中文开箱）
            "instruction_control": True,  # 描述/指令随文本自适应
            "voice_clone": True,        # Base：3 秒参考克隆（固定音色路线）
            "speed_control": True,      # ffmpeg atempo 后处理 0.5-2.0（不变调）
            "cuda_graph_accel": True,   # faster-qwen3-tts 静态 KV + graph 重放
            "mono_lossless_wav": True,
            "cpu_fallback": False,      # GPU-only（1.7B CPU 无实用价值）
        },
    }


def is_available(provider: str, workflow: str) -> tuple[bool, str]:
    caps = capabilities()
    entry = caps.get(provider, {}).get("workflows", {}).get(workflow)
    if entry is None:
        return False, f"unsupported workflow {provider}.{workflow}"
    return entry["available"], entry.get("reason", "")


_FLAGS_LOCK = threading.Lock()


def mark_validated(provider: str, workflow: str):
    """Called after a successful real smoke test of a workflow."""
    global _LAST_GOOD_FLAGS
    key = f"{provider}.{workflow}"
    with _FLAGS_LOCK:  # serialize read-modify-write (no lost updates in-proc)
        flags = _load_flags()
        if flags.get(key):
            return  # already validated: skip the per-completion no-op rewrite
        flags[key] = True
        FLAGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        # 2026-12-04 复盘：11-15 flags 文件被抹成仅剩一条（全部视频/qwen3tts
        # 掉回 "not validated"），且无副本可恢复。写入前保留上一版到 .prev：
        # 文件被删后的首次写入不会覆盖 .prev，人工可据此恢复；文件损坏且无
        # last-good 时先把坏文件挪走留证，不再静默覆盖。
        if FLAGS_FILE.exists():
            prev = FLAGS_FILE.with_name(FLAGS_FILE.name + ".prev")
            try:
                raw = FLAGS_FILE.read_bytes()
                json.loads(raw)
                prev.write_bytes(raw)
            except Exception:
                if _LAST_GOOD_FLAGS is None:
                    FLAGS_FILE.replace(FLAGS_FILE.with_name(
                        f"{FLAGS_FILE.name}.corrupt-{int(time.time())}"))
        tmp = FLAGS_FILE.with_name(f".flags.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(flags, indent=1))
        os.replace(tmp, FLAGS_FILE)  # atomic: readers never see a torn file
        _LAST_GOOD_FLAGS = flags
