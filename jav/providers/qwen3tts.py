"""Qwen3-TTS provider: VoiceDesign (描述造音) + Base voice clone (固定音色).

与 cosyvoice.t2a 同一契约姿态：台词逐字朗读、参数白名单（未知键 400）、
duration_limit_s 只报告不截斩、确定性 seed 走 §7 缓存。差异点：
- voice_design：音色由 instruct 自然语言描述直接设计（中文描述开箱支持），
  无需参考音频；每次生成都是重新采样，音色会漂移——要固定音色见 voice_clone。
- voice_clone：3 秒参考干声 + 逐字稿克隆音色（voice_id 注册表或内联
  reference_audio+reference_text），跨句跨场景音色稳定；instruct 可叠加
  表演指令（Base 模型的实验性能力）。
- speed：上游两个 generate_* 都没有语速参数，由 worker 用 ffmpeg atempo
  在输出侧做时间伸缩（不变调），范围/语义与 cosyvoice.t2a 的 speed 一致。
  模型原生 24k，输出重采样到请求的 sample_rate。
"""
from __future__ import annotations

from .. import voices
from ..store import cache_hash

DEFAULTS = {
    "speed": 1.0,            # atempo 后处理（0.5-2.0）；1.0 = 直出
    "temperature": 0.9,      # 上游默认；A/B 时可调，越低调委越保守
    "max_new_tokens": 2048,  # 上游默认（≈170s 音频上限，远超配音单句）
    "seed": 42,              # 见模块 docstring：采样随机，缓存保证重放一致
    "sample_rate": 48000,
}
# 不支持的参数必须明确报错，不能接受后忽略——输入/生成字段都按 workflow 走白名单。
KNOWN_INPUTS = {
    "voice_design": {"text", "instruct", "language", "duration_limit_s"},
    "voice_clone": {"text", "instruct", "language", "voice_id",
                    "reference_audio", "reference_text", "duration_limit_s"},
}
SAMPLE_RATES = (16000, 22050, 24000, 32000, 44100, 48000)
# 官方支持集（README: generate_voice_design）；auto = 按文本自适应语言
LANGUAGES = ("auto", "chinese", "english", "japanese", "korean", "german",
             "french", "russian", "portuguese", "spanish", "italian")
INSTRUCT_MAX = 1000
TEXT_MAX = 5000


def _resolve_voice(inputs: dict) -> tuple[str, str, str, dict[str, str]]:
    """音色来源二选一：注册表 voice_id，或内联 reference_audio+reference_text
    （选声试听用，同 t2a 语义）。-> (voice_id, ref_text, prompt_path, assets)"""
    ref_asset = inputs.get("reference_audio")
    ref_text = str(inputs.get("reference_text", "")).strip()
    assets: dict[str, str] = {}
    if ref_asset and ref_text:
        # 内联试听参考：不持久化注册，逐次现提特征（worker 侧按签名缓存）
        return f"inline:{ref_asset}", ref_text, "", {"reference_audio": str(ref_asset)}
    if ref_asset or ref_text:
        raise ValueError("qwen3tts.voice_clone: 'reference_audio' requires "
                         "'reference_text' (and vice versa)")
    voice_id = str(inputs.get("voice_id", "")).strip()
    if not voice_id:
        raise ValueError("qwen3tts.voice_clone: 'voice_id' is required "
                         "(or inline reference_audio + reference_text; GET /v1/voices)")
    v = voices.get_voice(voice_id)
    if v is None:
        raise ValueError(f"qwen3tts.voice_clone: unknown voice_id {voice_id!r}; "
                         "see GET /v1/voices")
    if v["asset"]:
        assets["reference_audio"] = v["asset"]
        return voice_id, v["prompt_text"], "", assets
    return voice_id, v["prompt_text"], v["path"], assets


def normalize(workflow: str, inputs: dict, generation: dict) -> dict:
    if workflow not in ("voice_design", "voice_clone"):
        raise ValueError(f"qwen3tts: unknown workflow {workflow}")
    unknown_in = set(inputs) - KNOWN_INPUTS[workflow]
    if unknown_in:
        raise ValueError(f"qwen3tts.{workflow}: unsupported input(s) "
                         f"{sorted(unknown_in)}; allowed: {sorted(KNOWN_INPUTS[workflow])}")
    unknown_gen = set(generation) - set(DEFAULTS)
    if unknown_gen:
        raise ValueError(f"qwen3tts.{workflow}: unsupported generation key(s) "
                         f"{sorted(unknown_gen)}; allowed: {sorted(DEFAULTS)}")

    text = str(inputs.get("text", "")).strip()
    if not text:
        raise ValueError(f"qwen3tts.{workflow}: 'text' is required")
    if len(text) > TEXT_MAX:
        raise ValueError(f"qwen3tts.{workflow}: 'text' too long (>{TEXT_MAX} chars); split it")

    # instruct：voice_design 里是音色描述（必填）；voice_clone 里是可选表演指令
    instruct = str(inputs.get("instruct", "")).strip()
    if workflow == "voice_design" and not instruct:
        raise ValueError("qwen3tts.voice_design: 'instruct' is required "
                         "(natural-language voice description, e.g. 成年青年男声，克制、稍疲惫)")
    if len(instruct) > INSTRUCT_MAX:
        raise ValueError(f"qwen3tts.{workflow}: 'instruct' too long "
                         f"(>{INSTRUCT_MAX} chars); keep it a compact timbre/style description")

    language = str(inputs.get("language", "Chinese")).strip()
    if language.lower() not in LANGUAGES:
        raise ValueError(f"qwen3tts.{workflow}: language must be one of "
                         f"{sorted(LANGUAGES)} (got {language!r})")

    gen = {**DEFAULTS, **generation}
    gen["speed"] = float(gen["speed"])
    if not 0.5 <= gen["speed"] <= 2.0:
        raise ValueError(f"qwen3tts.{workflow}: speed must be in [0.5, 2.0]")
    gen["temperature"] = float(gen["temperature"])
    if not 0.1 <= gen["temperature"] <= 1.5:
        raise ValueError(f"qwen3tts.{workflow}: temperature must be in [0.1, 1.5]")
    gen["max_new_tokens"] = int(gen["max_new_tokens"])
    if not 256 <= gen["max_new_tokens"] <= 8192:
        raise ValueError(f"qwen3tts.{workflow}: max_new_tokens must be in [256, 8192]")
    gen["seed"] = int(gen["seed"])
    gen["sample_rate"] = int(gen["sample_rate"])
    if gen["sample_rate"] not in SAMPLE_RATES:
        raise ValueError(f"qwen3tts.{workflow}: sample_rate must be one of {SAMPLE_RATES}")

    dls = inputs.get("duration_limit_s")
    if dls is not None:
        dls = float(dls)
        if dls <= 0:
            raise ValueError(f"qwen3tts.{workflow}: duration_limit_s must be > 0 seconds")

    payload = {
        "provider": "qwen3tts", "workflow": workflow,
        "text": text, "instruct": instruct, "language": language,
        "duration_limit_s": dls,
        "generation": gen, "assets": {},
    }
    if workflow == "voice_clone":
        voice_id, ref_text, prompt_path, assets = _resolve_voice(inputs)
        payload.update({"voice_id": voice_id, "ref_text": ref_text,
                        "prompt_path": prompt_path, "assets": assets})
    return payload


def cache_key(payload: dict) -> str | None:
    """Deterministic requests only (seed >= 0), same posture as zit/cosyvoice.
    注意：模型采样随机，同 seed 不保证逐样本复现；缓存命中让重复请求稳定
    返回首次结果（§7）。"""
    gen = payload["generation"]
    if int(gen.get("seed", -1)) < 0:
        return None
    key = {
        "provider": "qwen3tts", "workflow": payload["workflow"],
        "text": payload["text"], "instruct": payload["instruct"],
        "language": payload["language"], "speed": gen["speed"],
        "temperature": gen["temperature"], "max_new_tokens": gen["max_new_tokens"],
        "sample_rate": gen["sample_rate"], "seed": gen["seed"],
    }
    if payload["workflow"] == "voice_clone":
        key.update({"voice_id": payload["voice_id"],
                    "ref_text": payload["ref_text"],
                    "assets": payload["assets"]})
    return cache_hash(key)


def asset_slots(payload: dict) -> dict[str, str]:
    return dict(payload["assets"])


def compile(payload: dict, asset_paths: dict[str, str], output_dir, base_dir=None) -> dict:
    gen = payload["generation"]
    task = {
        "job_id": payload["job_id"],
        "mode": payload["workflow"],
        "text": payload["text"],
        "instruct": payload["instruct"],
        "language": payload["language"],
        "speed": gen["speed"],
        "temperature": gen["temperature"],
        "max_new_tokens": gen["max_new_tokens"],
        "seed": int(gen["seed"]),
        "sample_rate": gen["sample_rate"],
        "duration_limit_s": payload.get("duration_limit_s"),
        "output_dir": str(output_dir),
    }
    if payload["workflow"] == "voice_clone":
        prompt_wav = asset_paths.get("reference_audio") or payload["prompt_path"]
        if not prompt_wav:
            raise ValueError("qwen3tts.voice_clone: reference audio could not be resolved")
        task.update({"voice_id": payload["voice_id"],
                     "ref_text": payload["ref_text"],
                     "prompt_wav": prompt_wav})
    return task
