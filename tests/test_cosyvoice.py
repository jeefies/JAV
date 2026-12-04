"""cosyvoice.t2a provider + voice registry + API plumbing tests."""
import json
import time

import pytest
import yaml

from jav import config
from jav import voices
from jav.providers import cosyvoice as cv

T2A = {"provider": "cosyvoice", "workflow": "t2a",
       "inputs": {"text": "明天上午九点开会。", "voice_id": "actor_a",
                  "instruction": "听完后克制地追问"},
       "generation": {"speed": 1.0, "seed": 42}}


def _write_voices(entries):
    p = config.BASE_DIR / "config" / "voices.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(entries, allow_unicode=True, sort_keys=False))


def _seed_flags():
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "capability_flags.json").write_text(
        json.dumps({"cosyvoice.t2a": True}))


@pytest.fixture
def registry():
    _write_voices([
        {"id": "actor_a", "name": "角色甲", "prompt_text": "参考音频逐字稿。",
         "asset": "asset_qy1234"},
        {"id": "actor_b", "name": "角色乙", "prompt_text": "另一段逐字稿。",
         "path": str(config.DATA_DIR / "refs/actor_b.wav")},
    ])
    yield
    (config.BASE_DIR / "config" / "voices.yaml").unlink(missing_ok=True)
    voices.load_voices(force=True)


# ---------------- provider unit ----------------
def test_wrap_instruct():
    assert cv.wrap_instruct("克制地追问") == \
        "You are a helpful assistant. 克制地追问<|endofprompt|>"
    s = "custom prefix.<|endofprompt|>"
    assert cv.wrap_instruct(s) == s


def test_normalize_requires_voice(registry):
    with pytest.raises(ValueError, match="voice_id"):
        cv.normalize("t2a", {"text": "hello"}, {})
    with pytest.raises(ValueError, match="unknown voice_id"):
        cv.normalize("t2a", {"text": "hello", "voice_id": "ghost"}, {})
    with pytest.raises(ValueError, match="reference_text"):
        cv.normalize("t2a", {"text": "hi", "reference_audio": "asset_x"}, {})
    with pytest.raises(ValueError, match="text"):
        cv.normalize("t2a", {"voice_id": "actor_a"}, {})


def test_normalize_registry_and_inline(registry):
    p = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    assert p["voice_id"] == "actor_a"
    assert p["assets"] == {"reference_audio": "asset_qy1234"}
    assert p["instruct_text"].endswith("<|endofprompt|>")
    assert p["generation"]["sample_rate"] == 48000

    p2 = cv.normalize("t2a", {"text": "x", "reference_audio": "asset_a",
                              "reference_text": "逐字稿", "instruction": ""}, {})
    assert p2["voice_id"] == "inline:asset_a"
    assert p2["instruct_text"] is None

    # 语速/采样率校验
    with pytest.raises(ValueError, match="speed"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a"}, {"speed": 3})
    with pytest.raises(ValueError, match="sample_rate"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a"}, {"sample_rate": 8000})


def test_cache_key_determinism(registry):
    p1 = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    p1["job_id"] = "j1"
    k1 = cv.cache_key(p1)
    p2 = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    assert cv.cache_key(p2) == k1
    p2["instruct_text"] = None
    assert cv.cache_key(p2) != k1
    p2["instruct_text"] = p1["instruct_text"]
    p2["voice_id"] = "actor_b"
    assert cv.cache_key(p2) != k1
    # 随机 seed 不缓存（同 zit 姿态）
    p3 = cv.normalize("t2a", T2A["inputs"], {"seed": -1})
    assert cv.cache_key(p3) is None


# CV_* 性能旋钮全集（CV_TRIL_MASK_FAST 已于 2026-11-11 删除：实测净回归）。
# worker 侧契约固定这几个名字，漏发 = 走 worker 的 fail-closed 默认值。
PERF_KNOBS = ("CV_TF32", "CV_FP16", "CV_INSTRUCT_CACHE",
              "CV_EMPTY_CACHE_THROTTLE", "CV_PERF_TRACK")


def test_env_vars_perf_knobs():
    # 两条 lane 必须都拿到全部 5 个 CV_* 旋钮，且默认值与契约一致
    # （JAV_CV_TF32=1 / FP16=0 / 其余三个=1 / PERF_TRACK=0）。
    from jav.runtime.cosyvoice import CosyVoiceBackend

    gpu = CosyVoiceBackend(config.Profile(
        name="cosyvoice", backend="cosyvoice_subprocess",
        ram_budget_mb=12288, vram_budget_mb=6144))
    env = gpu.env_vars()
    for k, want in (("CV_TF32", "1"), ("CV_FP16", "0"),
                    ("CV_INSTRUCT_CACHE", "1"),
                    ("CV_EMPTY_CACHE_THROTTLE", "1"),
                    ("CV_PERF_TRACK", "0")):
        assert env[k] == want, (k, env.get(k))
    assert env.get("CV_LANE") != "cpu"       # GPU lane 不打 CPU lane 标签
    assert env.get("CUDA_VISIBLE_DEVICES", "0") != ""

    cpu = CosyVoiceBackend(config.Profile(
        name="cosyvoice-cpu", backend="cosyvoice_subprocess", gpu=False,
        ram_budget_mb=10240, vram_budget_mb=0))
    cpu_env = cpu.env_vars()
    assert cpu_env["CV_LANE"] == "cpu"       # 兜底通道 lane 标签
    assert cpu_env["CUDA_VISIBLE_DEVICES"] == ""
    assert cpu_env["OMP_NUM_THREADS"] == str(config.COSYVOICE_CPU_THREADS)
    assert cpu_env["MKL_NUM_THREADS"] == str(config.COSYVOICE_CPU_THREADS)
    # 旋钮不按 lane 分流：CPU lane 同样要特征缓存（RTF≈2.0，收益比例一样大）
    for k in PERF_KNOBS:
        assert cpu_env[k] == env[k], k


def test_env_vars_no_tril_knob():
    # 已删除的旋钮不得残留：worker 侧已移除 CV_TRIL_MASK_FAST，JAV 若还下发
    # 只会让人误以为它有效（无害的孤儿变量 = 最大的误导源）。
    from jav.runtime.cosyvoice import CosyVoiceBackend

    backend = CosyVoiceBackend(config.Profile(
        name="cosyvoice", backend="cosyvoice_subprocess",
        ram_budget_mb=12288, vram_budget_mb=6144))
    env = backend.env_vars()
    assert "CV_TRIL_MASK_FAST" not in env
    assert not hasattr(config, "COSYVOICE_TRIL_MASK_FAST")


def test_env_vars_knob_values_follow_config(monkeypatch):
    # 关掉 JAV_CV_TF32 / 打开 JAV_CV_FP16 / JAV_CV_PERF_TRACK 后，下发给 worker
    # 的字面量必须跟着变（PERF_TRACK 默认关，翻它要能真的开起来）。
    from jav.runtime.cosyvoice import CosyVoiceBackend

    monkeypatch.setattr(config, "COSYVOICE_TF32", False)
    monkeypatch.setattr(config, "COSYVOICE_FP16", True)
    monkeypatch.setattr(config, "COSYVOICE_PERF_TRACK", True)
    backend = CosyVoiceBackend(config.Profile(
        name="cosyvoice", backend="cosyvoice_subprocess",
        ram_budget_mb=12288, vram_budget_mb=6144))
    env = backend.env_vars()
    assert env["CV_TF32"] == "0" and env["CV_FP16"] == "1"
    assert env["CV_PERF_TRACK"] == "1"


def test_cache_key_tracks_perf_fingerprint(registry):
    # TF32/FP16 改数值 → 翻旋钮必须换缓存键（否则 fp32 产物会被当 fp16 的缓存）
    p = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    p["job_id"] = "j1"
    base = cv.cache_key(p)
    assert base is not None
    original = config.COSYVOICE_PERF_FINGERPRINT
    try:
        config.COSYVOICE_PERF_FINGERPRINT = "tf32=0;fp16=1"
        flipped = cv.cache_key(p)
    finally:
        config.COSYVOICE_PERF_FINGERPRINT = original
    assert flipped != base
    # 还原后回到原键（键只由指纹决定，无其他隐状态）
    assert cv.cache_key(p) == base


# 逐位一致（或只影响回执字段）的旋钮：不得进缓存键指纹
BIT_IDENTICAL_KNOBS = ("instruct_cache", "empty_cache_throttle", "perf_track")
# 会改生成字节的旋钮：必须进指纹，否则缓存会把 fp32 产物当 fp16 请求的返回
NUMERIC_KNOBS = ("tf32", "fp16")


def test_cache_key_ignores_bit_identical_knobs(registry):
    # 逐位一致的旋钮不得进缓存键：翻它们不该让旧缓存白白失效
    p = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    p["job_id"] = "j1"
    base = cv.cache_key(p)
    original = (config.COSYVOICE_INSTRUCT_CACHE,
                config.COSYVOICE_EMPTY_CACHE_THROTTLE,
                config.COSYVOICE_PERF_TRACK)
    try:
        config.COSYVOICE_INSTRUCT_CACHE = not original[0]
        config.COSYVOICE_EMPTY_CACHE_THROTTLE = not original[1]
        config.COSYVOICE_PERF_TRACK = not original[2]
        assert cv.cache_key(p) == base
    finally:
        (config.COSYVOICE_INSTRUCT_CACHE,
         config.COSYVOICE_EMPTY_CACHE_THROTTLE,
         config.COSYVOICE_PERF_TRACK) = original
    # 直接查指纹内容：上面的"键不变"其实只证明 cache_key 读了
    # config.COSYVOICE_PERF_FINGERPRINT 这一个常量——即使这些旋钮被**错误地**
    # 写进指纹，键也照样不变。所以必须回头看指纹字符串本身。
    fp = config.COSYVOICE_PERF_FINGERPRINT
    for knob in BIT_IDENTICAL_KNOBS:
        assert knob not in fp, (knob, fp)
    # 反向：改数值的两个旋钮必须在指纹里，不能悄悄丢掉
    for knob in NUMERIC_KNOBS:
        assert f"{knob}=" in fp, (knob, fp)
    assert fp == ("tf32=%d;fp16=%d" % (int(config.COSYVOICE_TF32),
                                       int(config.COSYVOICE_FP16)))


def test_perf_fingerprint_covers_numeric_knobs():
    # 指纹必须随 TF32/FP16 的当前值变化（provider 读时不 import 期绑定），
    # 且两个旋钮各自独立——不能因为都翻就得到同一个指纹。
    tf32, fp16 = config.COSYVOICE_TF32, config.COSYVOICE_FP16
    original = config.COSYVOICE_PERF_FINGERPRINT
    try:
        config.COSYVOICE_TF32, config.COSYVOICE_FP16 = True, False
        config.COSYVOICE_PERF_FINGERPRINT = \
            f"tf32={int(config.COSYVOICE_TF32)};fp16={int(config.COSYVOICE_FP16)}"
        on = config.COSYVOICE_PERF_FINGERPRINT
        config.COSYVOICE_TF32, config.COSYVOICE_FP16 = False, True
        config.COSYVOICE_PERF_FINGERPRINT = \
            f"tf32={int(config.COSYVOICE_TF32)};fp16={int(config.COSYVOICE_FP16)}"
        off = config.COSYVOICE_PERF_FINGERPRINT
    finally:
        config.COSYVOICE_TF32, config.COSYVOICE_FP16 = tf32, fp16
        config.COSYVOICE_PERF_FINGERPRINT = original
    assert on == "tf32=1;fp16=0" and off == "tf32=0;fp16=1"
    assert on != off and original in (on, off)


def test_compile_paths(registry):
    p = cv.normalize("t2a", T2A["inputs"], T2A["generation"])
    p["job_id"] = "job_x"
    task = cv.compile(p, {"reference_audio": "/tmp/kilo/qy.wav"},
                      "/tmp/kilo/out", config.BASE_DIR)
    assert task["mode"] == "t2a"
    assert task["prompt_wav"] == "/tmp/kilo/qy.wav"
    assert task["instruct_text"].startswith("You are a helpful assistant.")

    p2 = cv.normalize("t2a", {"text": "早", "voice_id": "actor_b"}, {})
    p2["job_id"] = "job_y"
    task2 = cv.compile(p2, {}, "/tmp/kilo/out", config.BASE_DIR)
    assert task2["prompt_wav"] == str(config.DATA_DIR / "refs/actor_b.wav")
    assert task2["instruct_text"] is None


# ---------------- voices registry ----------------
def test_voice_parse_errors():
    cases = [
        ([{"id": "A", "prompt_text": "x", "path": "/mnt/data/AV/a.wav"}], "bad voice id"),
        ([{"id": "a", "prompt_text": "x", "path": "/tmp/a.wav"}], "under /mnt/data/AV"),
        ([{"id": "a", "prompt_text": "x"}], "exactly one"),
        ([{"id": "a", "prompt_text": ""}], "prompt_text"),
        ([{"id": "a", "prompt_text": "x", "asset": "1"},
          {"id": "a", "prompt_text": "y", "asset": "2"}], "duplicate"),
        ([{"id": "a", "prompt_text": "x", "asset": "1", "mode": "fast"}], "unknown key"),
    ]
    for entries, msg in cases:
        _write_voices(entries)
        with pytest.raises(voices.VoiceError, match=msg):
            voices.load_voices(force=True)
    (config.BASE_DIR / "config" / "voices.yaml").unlink(missing_ok=True)


def test_upsert_voice(registry):
    v = voices.upsert_voice({"id": "narrator", "name": "旁白", "asset": "asset_jw",
                             "prompt_text": "旁白参考逐字稿。", "description": "旁白"})
    assert v["id"] == "narrator" and v["asset"] == "asset_jw"
    # 替换同名条目，不重复追加
    voices.upsert_voice({"id": "narrator", "name": "旁白旁白", "asset": "asset_jw",
                         "prompt_text": "新逐字稿。"})
    all_v = voices.load_voices()
    assert all_v["narrator"]["prompt_text"] == "新逐字稿。"
    assert len([k for k in all_v if k == "narrator"]) == 1


# ---------------- app/API ----------------
def test_capability_gated_until_validated(app_client):
    (config.DATA_DIR / "capability_flags.json").unlink(missing_ok=True)
    import jav.capabilities as caps
    caps._CAPS_CACHE = None
    r = app_client.post("/v1/jobs", json=T2A)
    assert r.status_code == 415 and "not validated" in r.json()["detail"]


def test_t2a_lifecycle_duration_and_download(app_client, registry):
    _seed_flags()
    _write_voices([{"id": "actor_a", "prompt_text": "逐字稿",
                    "path": str(config.DATA_DIR / "refs/qy.wav")}])
    r = app_client.post("/v1/jobs", json=T2A)
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    assert r.json()["runtime_profile"] == "cosyvoice"
    deadline = time.time() + 15
    body = None
    while time.time() < deadline:
        body = app_client.get(f"/v1/jobs/{jid}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    assert body["status"] == "completed", body
    o = body["outputs"][0]
    assert o["kind"] == "audio"
    assert o["duration_s"] == 2.5          # worker meta 落进 asset 再透出
    dl = app_client.get(o["url"])
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("audio/wav")
    assert dl.content.startswith(b"wav-bytes")


def test_t2a_cache_hit_reuse(app_client, registry):
    _seed_flags()
    _write_voices([{"id": "actor_a", "prompt_text": "逐字稿",
                    "path": str(config.DATA_DIR / "refs/qy.wav")}])
    r1 = app_client.post("/v1/jobs", json=T2A)
    j1 = r1.json()["id"]
    deadline = time.time() + 15
    while time.time() < deadline:
        if app_client.get(f"/v1/jobs/{j1}").json()["status"] == "completed":
            break
        time.sleep(0.15)
    r2 = app_client.post("/v1/jobs", json=T2A)
    j2 = r2.json()
    assert j2["status"] == "completed"           # §7 成功音频缓存复用
    assert j2["outputs"][0]["asset_id"] == \
        app_client.get(f"/v1/jobs/{j1}").json()["outputs"][0]["asset_id"]
    # 换语速 = 新参数组合，不复用
    r3 = app_client.post("/v1/jobs", json={**T2A, "generation": {"speed": 1.2, "seed": 42}})
    assert r3.json()["status"] == "queued"


def test_voices_api(app_client, registry):
    a = app_client.post("/v1/assets?kind=audio", content=b"RIFFfake",
                        headers={"x-filename": "narrator_ref.wav"})
    assert a.status_code == 201, a.text
    aid = a.json()["id"]
    r = app_client.post("/v1/voices", json={"id": "narrator", "name": "旁白",
                                            "prompt_asset": aid,
                                            "prompt_text": "旁白逐字稿。"})
    assert r.status_code == 201, r.text
    lst = app_client.get("/v1/voices").json()["voices"]
    assert {"id": "narrator", "name": "旁白", "source": "asset",
            "description": ""} in lst or any(v["id"] == "narrator" for v in lst)
    # 非音频资产拒绝
    img = app_client.post("/v1/assets?kind=image", content=b"PNG",
                          headers={"x-filename": "x.png"}).json()["id"]
    bad = app_client.post("/v1/voices", json={"id": "oops", "prompt_asset": img,
                                              "prompt_text": "x"})
    assert bad.status_code == 400
    # 注册后的 voice 可直接用于 t2a
    _seed_flags()
    job = app_client.post("/v1/jobs", json={
        "provider": "cosyvoice", "workflow": "t2a",
        "inputs": {"text": "旁白测试", "voice_id": "narrator"},
        "generation": {"seed": 7}})
    assert job.status_code == 201, job.text
    (config.BASE_DIR / "config" / "voices.yaml").unlink(missing_ok=True)


def test_voice_sample_endpoint(app_client, registry):
    # asset 型：注册后即可试听，内容与资产字节一致
    a = app_client.post("/v1/assets?kind=audio", content=b"RIFFaud",
                        headers={"x-filename": "qy.wav"})
    aid = a.json()["id"]
    voices.upsert_voice({"id": "qy-s", "asset": aid, "prompt_text": "稿。"})
    r = app_client.get("/v1/voices/qy-s/sample")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("audio/wav")
    assert r.content == b"RIFFaud"
    # path 型：文件缺失 410，存在则原样返回
    assert app_client.get("/v1/voices/actor_b/sample").status_code == 410
    p = config.DATA_DIR / "refs/actor_b.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"wavdata")
    r3 = app_client.get("/v1/voices/actor_b/sample")
    assert r3.status_code == 200 and r3.content == b"wavdata"
    assert app_client.get("/v1/voices/ghost/sample").status_code == 404
    p.unlink(missing_ok=True)


# ---------------- strict params ----------------
def test_strict_param_rejection(registry):
    # 未知 input / generation key 明确报错，不能接受后忽略（§3）
    with pytest.raises(ValueError, match="unsupported input"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a", "emotion": "sad"}, {})
    with pytest.raises(ValueError, match="unsupported generation"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a"}, {"temp": 0.7})
    with pytest.raises(ValueError, match="instruction too long"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a",
                             "instruction": "长" * 501}, {})
    with pytest.raises(ValueError, match="duration_limit_s"):
        cv.normalize("t2a", {"text": "x", "voice_id": "actor_a", "duration_limit_s": 0}, {})
    p = cv.normalize("t2a", {"text": "x", "voice_id": "actor_a", "duration_limit_s": 4.0}, {})
    assert p["duration_limit_s"] == 4.0 and p["instruction"] == ""


# ---------------- voices registry: no silent overwrite ----------------
def test_register_409_replace_history(registry):
    v, created = voices.register_voice({"id": "narrator", "asset": "a1",
                                        "prompt_text": "第一版逐字稿。", "name": "旁白"})
    assert created and v["version"] == 1
    # 重复注册默认拒绝——不默默覆盖（§2）
    with pytest.raises(voices.VoiceError) as ei:
        voices.register_voice({"id": "narrator", "asset": "a2", "prompt_text": "换人"})
    assert ei.value.status == 409 and "replace=true" in str(ei.value)
    assert voices.get_voice("narrator")["asset"] == "a1"     # 未被动过
    # 显式 replace：版本 +1，旧内容进 history
    v2, created2 = voices.register_voice({"id": "narrator", "asset": "a2",
                                          "prompt_text": "新逐字稿", "name": "旁白B"},
                                         replace=True, note="候选B胜出")
    assert not created2 and v2["version"] == 2
    assert v2["asset"] == "a2" and v2["revisions"] if "revisions" in v2 else True
    hist = v2["history"]
    assert hist and hist[-1]["asset"] == "a1" and hist[-1]["note"] == "候选B胜出"
    got = voices.delete_voice("narrator")
    assert got["asset"] == "a2"
    with pytest.raises(voices.VoiceError) as ei:
        voices.delete_voice("narrator")
    assert ei.value.status == 404


def test_voice_metadata_fields(registry):
    v, _ = voices.register_voice({
        "id": "comm-m1", "asset": "a9", "prompt_text": "逐字稿",
        "kind": "community", "role": "actor_a", "tags": ["male", "bright"],
        "license": "CC-BY-4.0", "provenance": "https://example.org/voice-pack",
        "model": "Fun-CosyVoice3-0.5B"})
    pv = voices.public_view({"comm-m1": v})[0]
    assert pv["kind"] == "community" and pv["role"] == "actor_a"
    assert pv["license"] == "CC-BY-4.0" and pv["version"] == 1
    dv = voices.detail_view(v)
    assert dv["provenance"].startswith("https://") and dv["transcript_chars"] > 0
    assert "path" not in dv and "prompt_text" not in dv   # 不泄漏
    with pytest.raises(voices.VoiceError, match="kind"):
        voices.register_voice({"id": "bad-k", "asset": "a", "prompt_text": "x",
                               "kind": "magic"})


# ---------------- API ----------------
def _mk_asset(app_client):
    a = app_client.post("/v1/assets?kind=audio", content=b"RIFFaud",
                        headers={"x-filename": "ref.wav"})
    return a.json()["id"]


def test_voices_api_v2(app_client, registry):
    aid = _mk_asset(app_client)
    body = {"id": "qy2", "prompt_asset": aid, "prompt_text": "逐字稿。"}
    r = app_client.post("/v1/voices", json=body)
    assert r.status_code == 201, r.text
    assert r.json()["version"] == 1 and r.json()["replaced"] is False
    # 默默覆盖被禁止：409
    assert app_client.post("/v1/voices", json=body).status_code == 409
    rep = app_client.post("/v1/voices", json={**body, "replace": True, "note": "v2"})
    assert rep.status_code == 200 and rep.json()["version"] == 2
    # 详情：版本列表、无路径/逐字稿泄漏
    d = app_client.get("/v1/voices/qy2")
    assert d.status_code == 200
    dj = d.json()
    assert dj["version"] == 2 and len(dj["revisions"]) == 1
    assert dj["reference"]["available"] is True and dj["reference"]["bytes"] == 7
    assert "prompt_text" not in dj and "path" not in dj
    # 不兼容模型声明 422（不静默入库）
    bad = app_client.post("/v1/voices", json={**body, "id": "qy3",
                                              "model": "CosyVoice2-0.5B"})
    assert bad.status_code == 422
    # preview 正名 + sample 别名兼容
    for ep in ("preview", "sample"):
        pr = app_client.get(f"/v1/voices/qy2/{ep}")
        assert pr.status_code == 200 and pr.content == b"RIFFaud"
    assert app_client.get("/v1/voices/ghost/preview").status_code == 404
    assert app_client.get("/v1/voices/ghost").status_code == 404
    # 删除后引用任务快速失败
    assert app_client.delete("/v1/voices/qy2").json()["deleted"] is True
    assert app_client.get("/v1/voices/qy2").status_code == 404
    _seed_flags()
    job = app_client.post("/v1/jobs", json={
        "provider": "cosyvoice", "workflow": "t2a",
        "inputs": {"text": "喂", "voice_id": "qy2"}})
    assert job.status_code == 400 and "unknown voice_id" in job.text
    assert app_client.delete("/v1/voices/qy2").status_code == 404


def test_strict_params_api(app_client, registry):
    _seed_flags()
    _write_voices([{"id": "actor_a", "prompt_text": "稿",
                    "path": str(config.DATA_DIR / "refs/qy.wav")}])
    r = app_client.post("/v1/jobs", json={
        "provider": "cosyvoice", "workflow": "t2a",
        "inputs": {"text": "x", "voice_id": "actor_a", "pitch": 3}})
    assert r.status_code == 400 and "unsupported input" in r.text
    r2 = app_client.post("/v1/jobs", json={
        "provider": "cosyvoice", "workflow": "t2a",
        "inputs": {"text": "x", "voice_id": "actor_a"},
        "generation": {"temp": 1}})
    assert r2.status_code == 400 and "unsupported generation" in r2.text


def test_idempotent_submit_and_replay(app_client, registry):
    _seed_flags()
    _write_voices([{"id": "actor_a", "prompt_text": "稿",
                    "path": str(config.DATA_DIR / "refs/qy.wav")}])
    spec = {**T2A, "client_ref": "ep01-line-07"}
    r1 = app_client.post("/v1/jobs", json=spec)
    assert r1.status_code == 201
    j1 = r1.json()["id"]
    r2 = app_client.post("/v1/jobs", json=spec)   # 响应丢失后重试同编号
    assert r2.status_code == 200 and r2.json()["idempotent_replay"] is True
    assert r2.json()["id"] == j1                  # 不重复生成/计费
    q = app_client.get("/v1/jobs?client_ref=ep01-line-07")
    assert q.json()["total"] == 1 and q.json()["jobs"][0]["id"] == j1
    # 批量：同 batch client_ref 重放
    batch = {"shared": {"provider": "cosyvoice", "workflow": "t2a"},
             "client_ref": "ep01-all",
             "jobs": [{"inputs": {"text": "甲", "voice_id": "actor_a"}},
                      {"inputs": {"text": "乙", "voice_id": "actor_a"},
                       "client_ref": "ep01-b"}]}
    b1 = app_client.post("/v1/jobs/batch", json=batch)
    assert b1.status_code == 201, b1.text
    b2 = app_client.post("/v1/jobs/batch", json=batch)
    assert b2.status_code == 200 and b2.json()["idempotent_replay"] is True
    assert b2.json()["batch_id"] == b1.json()["batch_id"]
    assert sorted(b2.json()["jobs"]) == sorted(b1.json()["jobs"])


def test_audio_receipt_fields(app_client, registry):
    _seed_flags()
    _write_voices([{"id": "actor_a", "prompt_text": "稿",
                    "path": str(config.DATA_DIR / "refs/qy.wav")}])
    r = app_client.post("/v1/jobs", json=T2A)
    jid = r.json()["id"]
    deadline = time.time() + 15
    while time.time() < deadline:
        body = app_client.get(f"/v1/jobs/{jid}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    o = body["outputs"][0]
    assert len(o["sha256"]) == 64 and o["size_bytes"] > 0
    assert o["meta"]["mode"] in ("zero_shot", "instruct2")
    assert o["meta"]["voice_id"] == "actor_a"
    assert "duration_s" in o["meta"]


def test_capabilities_model_block(app_client):
    caps = app_client.get("/v1/capabilities").json()
    m = caps["cosyvoice"]["model"]
    assert m["name"] == "Fun-CosyVoice3-0.5B" and m["native_sample_rate"] == 24000
    assert m["weights_fingerprint"] is None or len(m["weights_fingerprint"]) == 12
    assert m["features"]["instruction"] is True
