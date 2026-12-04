"""qwen3tts.voice_design / voice_clone provider + API plumbing tests."""
import json
import time

import pytest

from jav import config
from jav import voices
from jav.providers import qwen3tts as qt

VD = {"provider": "qwen3tts", "workflow": "voice_design",
      "inputs": {"text": "这场报了三个人，记录得对一下。",
                 "instruct": "成年青年男声，克制、稍疲惫，普通说话"},
      "generation": {"seed": 42}}
VC = {"provider": "qwen3tts", "workflow": "voice_clone",
      "inputs": {"text": "那之前公布的两年呢？", "voice_id": "actor_q"},
      "generation": {"seed": 42}}


def _seed_flags(*keys):
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    flags = json.loads((config.DATA_DIR / "capability_flags.json").read_text()
                       ) if (config.DATA_DIR / "capability_flags.json").exists() else {}
    for k in keys or ("qwen3tts.voice_design",):
        flags[k] = True
    (config.DATA_DIR / "capability_flags.json").write_text(json.dumps(flags))


@pytest.fixture
def registry():
    p = config.BASE_DIR / "config" / "voices.yaml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps([]))  # placeholder; real entries written per test
    yield
    p.unlink(missing_ok=True)
    voices.load_voices(force=True)


# ---------------- provider unit ----------------
def test_normalize_requires_instruct_and_text():
    with pytest.raises(ValueError, match="'text' is required"):
        qt.normalize("voice_design", {"instruct": "男声"}, {})
    with pytest.raises(ValueError, match="'instruct' is required"):
        qt.normalize("voice_design", {"text": "你好"}, {})
    with pytest.raises(ValueError, match="unknown workflow"):
        qt.normalize("t2a", {"text": "x", "instruct": "y"}, {})


def test_normalize_chinese_instruct_and_language():
    p = qt.normalize("voice_design", VD["inputs"], VD["generation"])
    assert p["provider"] == "qwen3tts" and p["workflow"] == "voice_design"
    assert p["instruct"] == "成年青年男声，克制、稍疲惫，普通说话"
    assert p["language"] == "Chinese"
    assert p["generation"]["sample_rate"] == 48000
    assert p["generation"]["temperature"] == 0.9
    assert p["generation"]["max_new_tokens"] == 2048
    assert p["assets"] == {}
    # 大小写不敏感 + auto
    p2 = qt.normalize("voice_design", {**VD["inputs"], "language": "english"}, {})
    assert p2["language"] == "english"
    p3 = qt.normalize("voice_design", {**VD["inputs"], "language": "auto"}, {})
    assert p3["language"] == "auto"
    with pytest.raises(ValueError, match="language must be one of"):
        qt.normalize("voice_design", {**VD["inputs"], "language": "Klingon"}, {})


def test_normalize_bounds():
    with pytest.raises(ValueError, match="temperature"):
        qt.normalize("voice_design", VD["inputs"], {"temperature": 2.0})
    with pytest.raises(ValueError, match="temperature"):
        qt.normalize("voice_design", VD["inputs"], {"temperature": 0.05})
    with pytest.raises(ValueError, match="max_new_tokens"):
        qt.normalize("voice_design", VD["inputs"], {"max_new_tokens": 128})
    with pytest.raises(ValueError, match="max_new_tokens"):
        qt.normalize("voice_design", VD["inputs"], {"max_new_tokens": 99999})
    with pytest.raises(ValueError, match="sample_rate"):
        qt.normalize("voice_design", VD["inputs"], {"sample_rate": 8000})
    with pytest.raises(ValueError, match="too long"):
        qt.normalize("voice_design", {"text": "x", "instruct": "描" * 1001}, {})
    with pytest.raises(ValueError, match="too long"):
        qt.normalize("voice_design", {"text": "x" * 5001, "instruct": "男声"}, {})
    with pytest.raises(ValueError, match="duration_limit_s"):
        qt.normalize("voice_design", {**VD["inputs"], "duration_limit_s": 0}, {})


def test_strict_param_rejection():
    # 未知 input / generation key 明确报错，不能接受后忽略（§3，同 t2a 姿态）
    with pytest.raises(ValueError, match="unsupported input"):
        qt.normalize("voice_design", {**VD["inputs"], "voice_id": "x"}, {})
    with pytest.raises(ValueError, match="unsupported input"):
        qt.normalize("voice_design", {**VD["inputs"], "speed": 1.5}, {})
    with pytest.raises(ValueError, match="unsupported generation"):
        qt.normalize("voice_design", VD["inputs"], {"top_p": 0.9})


def test_cache_key_determinism():
    p1 = qt.normalize("voice_design", VD["inputs"], VD["generation"])
    p1["job_id"] = "j1"
    k1 = qt.cache_key(p1)
    p2 = qt.normalize("voice_design", VD["inputs"], VD["generation"])
    assert qt.cache_key(p2) == k1
    p2["instruct"] = "青年女声，明亮"
    assert qt.cache_key(p2) != k1
    p2["instruct"] = p1["instruct"]
    p2["language"] = "English"
    assert qt.cache_key(p2) != k1
    p2["language"] = p1["language"]
    p2["generation"]["temperature"] = 0.5
    assert qt.cache_key(p2) != k1
    # 随机 seed 不缓存（同 zit/cosyvoice 姿态）
    p3 = qt.normalize("voice_design", VD["inputs"], {"seed": -1})
    assert qt.cache_key(p3) is None


def test_compile_task_shape():
    p = qt.normalize("voice_design", {**VD["inputs"], "duration_limit_s": 4.0},
                     {"seed": 7, "sample_rate": 24000})
    p["job_id"] = "job_x"
    task = qt.compile(p, {}, "/tmp/kilo/out")
    assert task["mode"] == "voice_design"
    assert task["job_id"] == "job_x"
    assert task["text"] == VD["inputs"]["text"]
    assert task["instruct"] == VD["inputs"]["instruct"]
    assert task["language"] == "Chinese"
    assert task["temperature"] == 0.9 and task["max_new_tokens"] == 2048
    assert task["seed"] == 7 and task["sample_rate"] == 24000
    assert task["duration_limit_s"] == 4.0
    assert task["output_dir"] == "/tmp/kilo/out"


# ---------------- app/API ----------------
def test_capability_gated_until_validated(app_client):
    (config.DATA_DIR / "capability_flags.json").unlink(missing_ok=True)
    import jav.capabilities as caps
    caps._CAPS_CACHE = None
    r = app_client.post("/v1/jobs", json=VD)
    assert r.status_code == 415 and "not validated" in r.json()["detail"]


def test_voice_design_lifecycle(app_client):
    _seed_flags()
    r = app_client.post("/v1/jobs", json=VD)
    assert r.status_code == 201, r.text
    jid = r.json()["id"]
    assert r.json()["runtime_profile"] == "qwen3tts"
    deadline = time.time() + 15
    body = None
    while time.time() < deadline:
        body = app_client.get(f"/v1/jobs/{jid}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    assert body["status"] == "completed", body
    o = body["outputs"][0]
    assert o["kind"] == "audio" and o["duration_s"] == 2.5
    assert o["meta"]["mode"] == "voice_design"
    assert o["meta"]["instruction"] == VD["inputs"]["instruct"]
    assert o["meta"]["language"] == "Chinese"
    dl = app_client.get(o["url"])
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("audio/wav")


def test_voice_design_cache_hit_reuse(app_client):
    _seed_flags()
    r1 = app_client.post("/v1/jobs", json=VD)
    j1 = r1.json()["id"]
    deadline = time.time() + 15
    while time.time() < deadline:
        if app_client.get(f"/v1/jobs/{j1}").json()["status"] == "completed":
            break
        time.sleep(0.15)
    r2 = app_client.post("/v1/jobs", json=VD)
    j2 = r2.json()
    assert j2["status"] == "completed"           # §7 成功音频缓存复用
    assert j2["outputs"][0]["asset_id"] == \
        app_client.get(f"/v1/jobs/{j1}").json()["outputs"][0]["asset_id"]
    # 换音色描述 = 新参数组合，不复用
    r3 = app_client.post("/v1/jobs", json={**VD, "inputs": {
        **VD["inputs"], "instruct": "青年女声，明亮"}})
    assert r3.json()["status"] == "queued"


def test_strict_params_api(app_client):
    _seed_flags()
    r = app_client.post("/v1/jobs", json={**VD, "inputs": {
        **VD["inputs"], "voice_id": "actor_a"}})
    assert r.status_code == 400 and "unsupported input" in r.text
    r2 = app_client.post("/v1/jobs", json={**VD, "generation": {"temp": 1}})
    assert r2.status_code == 400 and "unsupported generation" in r2.text


def test_batch_submit(app_client):
    _seed_flags()
    batch = {"shared": {"provider": "qwen3tts", "workflow": "voice_design",
                        "inputs": {"instruct": "青年男声，克制"}},
             "client_ref": "vd-batch-01",
             "jobs": [{"inputs": {"text": "甲"}},
                      {"inputs": {"text": "乙"}, "generation": {"seed": 7}}]}
    b1 = app_client.post("/v1/jobs/batch", json=batch)
    assert b1.status_code == 201, b1.text
    b2 = app_client.post("/v1/jobs/batch", json=batch)
    assert b2.status_code == 200 and b2.json()["idempotent_replay"] is True
    assert b2.json()["batch_id"] == b1.json()["batch_id"]


def test_capabilities_model_block(app_client):
    caps = app_client.get("/v1/capabilities").json()
    m = caps["qwen3tts"]["model"]
    assert m["name"] == "Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    assert m["native_sample_rate"] == 24000
    assert "Chinese" in m["languages"] and len(m["languages"]) == 11
    assert m["features"]["voice_design"] is True
    assert m["features"]["voice_clone"] is True
    assert m["features"]["speed_control"] is True
    assert m["features"]["cuda_graph_accel"] is True
    assert m["features"]["cpu_fallback"] is False
    assert m["workflows"]["voice_clone"]["checkpoint"] == "Qwen3-TTS-12Hz-1.7B-Base"
    # 假权重目录下指纹为 None（真盘由 tools/download_qwen3tts.py 登记）
    assert m["weights_fingerprint"] is None


# ---------------- speed (ffmpeg atempo post-process) ----------------
def test_speed_param_bounds():
    with pytest.raises(ValueError, match="speed"):
        qt.normalize("voice_design", VD["inputs"], {"speed": 3})
    with pytest.raises(ValueError, match="speed"):
        qt.normalize("voice_design", VD["inputs"], {"speed": 0.4})
    p = qt.normalize("voice_design", VD["inputs"], {"speed": 1.25})
    assert p["generation"]["speed"] == 1.25
    task = qt.compile({**p, "job_id": "j"}, {}, "/tmp/kilo/out")
    assert task["speed"] == 1.25
    # 语速进缓存键（不同语速不复用）
    p2 = qt.normalize("voice_design", VD["inputs"], {"speed": 1.25, "seed": 42})
    p2["job_id"] = "j"
    p3 = qt.normalize("voice_design", VD["inputs"], {"seed": 42})
    p3["job_id"] = "j"
    assert qt.cache_key(p2) != qt.cache_key(p3)


# ---------------- voice_clone (固定音色) ----------------
def test_clone_normalize_registry_and_inline(registry):
    voices.upsert_voice({"id": "actor_q", "asset": "asset_qy1234",
                         "prompt_text": "参考音频逐字稿。", "model":
                         "Qwen3-TTS-12Hz-1.7B-Base", "kind": "designed"})
    p = qt.normalize("voice_clone", VC["inputs"], VC["generation"])
    assert p["voice_id"] == "actor_q"
    assert p["ref_text"] == "参考音频逐字稿。"
    assert p["assets"] == {"reference_audio": "asset_qy1234"}
    assert p["instruct"] == ""            # clone 的 instruct 可选
    # 内联参考（选声试听）
    p2 = qt.normalize("voice_clone", {"text": "x", "reference_audio": "asset_a",
                                      "reference_text": "逐字稿"}, {})
    assert p2["voice_id"] == "inline:asset_a"
    assert p2["assets"] == {"reference_audio": "asset_a"}
    with pytest.raises(ValueError, match="reference_text"):
        qt.normalize("voice_clone", {"text": "x", "reference_audio": "asset_a"}, {})
    with pytest.raises(ValueError, match="unknown voice_id"):
        qt.normalize("voice_clone", {"text": "x", "voice_id": "ghost"}, {})
    with pytest.raises(ValueError, match="'voice_id' is required"):
        qt.normalize("voice_clone", {"text": "x"}, {})
    # design 与 clone 的 instruct 必填性不同
    with pytest.raises(ValueError, match="'instruct' is required"):
        qt.normalize("voice_design", {"text": "x"}, {})
    assert qt.normalize("voice_clone", {"text": "x", "voice_id": "actor_q"}, {})["instruct"] == ""


def test_clone_compile_and_cache_key(registry):
    voices.upsert_voice({"id": "actor_q", "asset": "asset_qy1234",
                         "prompt_text": "参考音频逐字稿。"})
    p = qt.normalize("voice_clone", {**VC["inputs"], "duration_limit_s": 3.0},
                     {"speed": 0.9, "seed": 7, "sample_rate": 24000})
    p["job_id"] = "job_c"
    task = qt.compile(p, {"reference_audio": "/tmp/kilo/qy.wav"}, "/tmp/kilo/out")
    assert task["mode"] == "voice_clone"
    assert task["prompt_wav"] == "/tmp/kilo/qy.wav"
    assert task["ref_text"] == "参考音频逐字稿。"
    assert task["voice_id"] == "actor_q"
    assert task["speed"] == 0.9 and task["seed"] == 7
    assert task["sample_rate"] == 24000 and task["duration_limit_s"] == 3.0
    # path 型音色：编译期解析到文件路径
    voices.upsert_voice({"id": "actor_p", "path": "/mnt/data/AV/refs/a.wav",
                         "prompt_text": "稿"})
    p2 = qt.normalize("voice_clone", {"text": "x", "voice_id": "actor_p"}, {})
    p2["job_id"] = "job_p"
    task2 = qt.compile(p2, {}, "/tmp/kilo/out")
    assert task2["prompt_wav"] == "/mnt/data/AV/refs/a.wav"
    # 缓存键：换音色/换逐字稿/换语速都不复用
    p3 = qt.normalize("voice_clone", VC["inputs"], VC["generation"])
    p3["job_id"] = "j"
    k = qt.cache_key(p3)
    assert k is not None
    p4 = qt.normalize("voice_clone", {**VC["inputs"], "voice_id": "actor_p"}, {})
    p4["job_id"] = "j"
    assert qt.cache_key(p4) != k
    p5 = qt.normalize("voice_clone", VC["inputs"], {"seed": -1})
    assert qt.cache_key(p5) is None


def test_clone_lifecycle_and_pin_flow(app_client, registry):
    _seed_flags("qwen3tts.voice_design", "qwen3tts.voice_clone")
    # 1) 设计出几条候选，挑中一条
    r = app_client.post("/v1/jobs", json=VD)
    assert r.status_code == 201, r.text
    design_job = r.json()["id"]
    deadline = time.time() + 15
    while time.time() < deadline:
        body = app_client.get(f"/v1/jobs/{design_job}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    assert body["status"] == "completed", body
    out = body["outputs"][0]
    assert out["meta"]["mode"] == "voice_design"
    # 2) 把挑中的产物登记为固定音色（prompt_asset = 该产出的 asset_id）
    reg = app_client.post("/v1/voices", json={
        "id": "jiwei", "name": "纪伟", "prompt_asset": out["asset_id"],
        "prompt_text": "这场报了三个人，记录得对一下。",
        "model": "Qwen3-TTS-12Hz-1.7B-Base", "kind": "designed",
        "description": "成年青年男声，克制、稍疲惫", "role": "jiwei"})
    assert reg.status_code == 201, reg.text
    assert reg.json()["model"] == "Qwen3-TTS-12Hz-1.7B-Base"
    # 3) 之后所有台词走 voice_clone + voice_id，音色跨句稳定
    r2 = app_client.post("/v1/jobs", json={**VC, "inputs": {
        "text": "饭先吃。有人问公示什么时候完。", "voice_id": "jiwei"}})
    assert r2.status_code == 201, r2.text
    clone_job = r2.json()["id"]
    deadline = time.time() + 15
    while time.time() < deadline:
        body2 = app_client.get(f"/v1/jobs/{clone_job}").json()
        if body2["status"] in ("completed", "failed", "cancelled"):
            break
        time.sleep(0.15)
    assert body2["status"] == "completed", body2
    o2 = body2["outputs"][0]
    assert o2["kind"] == "audio"
    assert o2["meta"]["mode"] == "voice_clone"
    assert o2["meta"]["voice_id"] == "jiwei"
    dl = app_client.get(o2["url"])
    assert dl.status_code == 200 and dl.content.startswith(b"wav-bytes")


def test_clone_gate_isolated_from_design(app_client, registry):
    voices.upsert_voice({"id": "actor_q", "path": "/mnt/data/AV/refs/qy.wav",
                         "prompt_text": "稿"})
    # 只有 voice_design flag 时，clone 过不了能力门（权重/验证分 workflow 独立）
    _seed_flags("qwen3tts.voice_design")
    r = app_client.post("/v1/jobs", json=VC)
    assert r.status_code == 415 and "not validated" in r.json()["detail"]
    _seed_flags("qwen3tts.voice_design", "qwen3tts.voice_clone")
    r2 = app_client.post("/v1/jobs", json=VC)
    assert r2.status_code == 201


def test_voice_register_accepts_qwen3tts_model(app_client, registry):
    a = app_client.post("/v1/assets?kind=audio", content=b"RIFFaud",
                        headers={"x-filename": "ref.wav"})
    aid = a.json()["id"]
    r = app_client.post("/v1/voices", json={
        "id": "vd1", "prompt_asset": aid, "prompt_text": "稿",
        "model": "Qwen3-TTS-12Hz-1.7B-Base", "kind": "designed"})
    assert r.status_code == 201, r.text
    d = app_client.get("/v1/voices/vd1").json()
    assert d["kind"] == "designed" and d["model"] == "Qwen3-TTS-12Hz-1.7B-Base"
    # 不兼容模型依旧 422
    bad = app_client.post("/v1/voices", json={
        "id": "vd2", "prompt_asset": aid, "prompt_text": "稿",
        "model": "CosyVoice2-0.5B"})
    assert bad.status_code == 422
    # 非法 kind 拒绝
    bad2 = app_client.post("/v1/voices", json={
        "id": "vd3", "prompt_asset": aid, "prompt_text": "稿", "kind": "magic"})
    assert bad2.status_code == 400


# ---------------- openapi 参数清单不漂移 ----------------
def test_openapi_params_doc_covers_all_workflows():
    from jav import openapi as openapi_mod
    from jav.models import PROVIDER_WORKFLOWS
    for provider, wfmap in PROVIDER_WORKFLOWS.items():
        for wf in wfmap:
            assert f"{provider}.{wf}" in openapi_mod.WORKFLOW_PARAMS, \
                f"{provider}.{wf} missing from openapi WORKFLOW_PARAMS"
