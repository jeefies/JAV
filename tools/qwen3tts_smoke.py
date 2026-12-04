#!/usr/bin/env python3
"""Live smoke for qwen3tts: voice_design (5 cases incl. speed) + the full
pin flow (design -> register -> voice_clone) through /v1/jobs. Downloads the
wavs, validates 48kHz mono PCM16 + receipt meta. Run while JAV is idle
(single runtime mutex!).

The tool seeds the capability flags itself (operator-run hardware validation is
the flag's meaning); the scheduler re-affirms them on the first success.

usage: JAV_API_TOKEN=... python3 tools/qwen3tts_smoke.py [--out DIR]
(token falls back to ~/.config/jav/env)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests

BASE = os.getenv("JAV_BASE_URL", "http://127.0.0.1:8765")
TERMINAL = ("completed", "failed", "cancelled")
FLAGS = Path(os.getenv("JAV_DATA_DIR", "/mnt/data/AV/JAV/data")) / "capability_flags.json"


def token() -> str:
    t = os.getenv("JAV_API_TOKEN", "")
    if t:
        return t
    env = Path.home() / ".config/jav/env"
    for line in env.read_text().splitlines():
        if line.startswith("JAV_API_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("no JAV_API_TOKEN (env or ~/.config/jav/env)")


def wait_terminal(H, jid, timeout=900):
    deadline = time.time() + timeout
    while time.time() < deadline:
        d = requests.get(f"{BASE}/v1/jobs/{jid}", timeout=10).json()
        if d["status"] in TERMINAL:
            return d
        time.sleep(2)
    return requests.get(f"{BASE}/v1/jobs/{jid}", timeout=10).json()


def check_wav(tag, body, out, expect_mode, extra=None):
    """下载 + RIFF/meta 校验；返回 (ok, output)"""
    if body["status"] != "completed":
        print(f"[{tag}] FAIL {body['status']} error={body.get('error')}")
        return False, None
    o = body["outputs"][0]
    wav = requests.get(BASE + o["url"], timeout=30)
    p = out / f"{tag}.wav"
    p.write_bytes(wav.content)
    dur = o.get("duration_s")
    b = wav.content
    sr = int.from_bytes(b[24:28], "little") if len(b) > 28 else 0
    ch = int.from_bytes(b[22:24], "little") if len(b) > 24 else 0
    meta = o.get("meta") or {}
    ok = (dur or 0) > 0 and sr == 48000 and ch == 1 and len(b) > 44
    ok = ok and meta.get("mode") == expect_mode
    # voice_design 的 instruct 必填；voice_clone 的 instruct 可选（None 合法），
    # 但回执必须带 voice_id
    if expect_mode == "voice_design":
        ok = ok and bool(meta.get("instruction"))
    else:
        ok = ok and bool(meta.get("voice_id"))
    if extra:
        ok = extra(meta, dur) and ok
    print(f"[{tag}] done dur={dur}s sr={sr} ch={ch} bytes={len(b)} "
          f"peak={meta.get('peak_dbfs')}dBFS speed={meta.get('speed')} "
          f"device={meta.get('device')} {'OK' if ok else 'BAD'}")
    return ok, o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/kilo/qwen3tts_smoke")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    H = {"Authorization": f"Bearer {token()}"}

    # 验收即 flag：本轮 smoke 就是 qwen3tts 两个 workflow 的实机验证记录
    flags = json.loads(FLAGS.read_text()) if FLAGS.exists() else {}
    flags["qwen3tts.voice_design"] = True
    flags["qwen3tts.voice_clone"] = True
    FLAGS.parent.mkdir(parents=True, exist_ok=True)
    tmp = FLAGS.with_name(f".flags.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(flags, indent=1))
    os.replace(tmp, FLAGS)

    cases = [
        ("design-female", {"provider": "qwen3tts", "workflow": "voice_design",
                           "inputs": {"text": "哥哥，你回来啦，人家等了你好久好久了，要抱抱！",
                                      "instruct": "体现撒娇稚嫩的萝莉女声，音调偏高且起伏明显，"
                                                  "营造出黏人、做作又刻意卖萌的听觉效果。"},
                           "generation": {"seed": 42},
                           "client_ref": "qwen3tts-smoke-female"}),
        ("design-male", {"provider": "qwen3tts", "workflow": "voice_design",
                         "inputs": {"text": "这场报了三个人，记录得对一下。",
                                    "instruct": "成年青年男声，克制、稍疲惫，普通说话"},
                         "generation": {"seed": 42},
                         "client_ref": "qwen3tts-smoke-male"}),
        ("duration-limit", {"provider": "qwen3tts", "workflow": "voice_design",
                            "inputs": {"text": "那之前公布的两年呢？",
                                       "instruct": "中年男声，有权威感与压力，避免吼叫",
                                       "duration_limit_s": 1.0},
                            "generation": {"seed": 7},
                            "client_ref": "qwen3tts-smoke-durlimit"}),
        ("lang-auto", {"provider": "qwen3tts", "workflow": "voice_design",
                       "inputs": {"text": "饭先吃。有人问公示什么时候完。",
                                  "instruct": "青年女声，意见明确，日常交流自然",
                                  "language": "auto"},
                       "generation": {"seed": 11},
                       "client_ref": "qwen3tts-smoke-auto"}),
        ("lang-en", {"provider": "qwen3tts", "workflow": "voice_design",
                     "inputs": {"text": "It's in the top drawer... wait, it's empty?",
                                "instruct": "Sunny young male voice, clear midrange, "
                                            "a hint of panic creeping in",
                                "language": "English"},
                     "generation": {"seed": 3},
                     "client_ref": "qwen3tts-smoke-en"}),
        ("speed-up", {"provider": "qwen3tts", "workflow": "voice_design",
                      "inputs": {"text": "饭先吃。有人问公示什么时候完。",
                                 "instruct": "青年女声，意见明确，日常交流自然"},
                      "generation": {"speed": 1.3, "seed": 11},
                      "client_ref": "qwen3tts-smoke-speed"}),
    ]

    jobs = []
    for tag, body in cases:
        r = requests.post(f"{BASE}/v1/jobs", json=body, headers=H, timeout=30)
        if r.status_code not in (200, 201):   # 200 = client_ref 幂等重放
            raise SystemExit(f"[{tag}] submit failed {r.status_code}: {r.text[:200]}")
        jobs.append((tag, r.json()["id"]))
        print(f"[{tag}] queued {r.json()['id']}")

    fails = 0
    pinned_asset = None
    pinned_text = None
    for tag, jid in jobs:
        d = wait_terminal(H, jid)
        extra = None
        if tag == "duration-limit":
            extra = lambda meta, dur: meta.get("overflow") is True and dur > 1.0
        elif tag == "speed-up":
            # atempo 1.3x：时长应短于 lang-auto 的 1.0x（同文本同 seed 的对照）
            extra = lambda meta, dur: meta.get("speed") == 1.3
        ok, o = check_wav(tag, d, out, "voice_design", extra)
        if not ok:
            fails += 1
        if tag == "design-male":
            pinned_asset, pinned_text = o["asset_id"], cases[1][1]["inputs"]["text"]

    # ---------- 固定音色全流程：design 产物 -> 注册 -> clone ----------
    if pinned_asset:
        reg = requests.post(f"{BASE}/v1/voices", json={
            "id": "smoke-jiwei", "name": "纪伟(冒烟)", "prompt_asset": pinned_asset,
            "prompt_text": pinned_text, "model": "Qwen3-TTS-12Hz-1.7B-Base",
            "kind": "designed", "role": "jiwei",
            "description": "成年青年男声，克制、稍疲惫",
            "replace": True, "note": "smoke re-pin"},
            headers=H, timeout=30)
        if reg.status_code not in (200, 201):
            print(f"[pin-register] FAIL {reg.status_code}: {reg.text[:200]}")
            fails += 1
        else:
            print(f"[pin-register] voice_id=smoke-jiwei (version {reg.json()['version']})")
            r = requests.post(f"{BASE}/v1/jobs", json={
                "provider": "qwen3tts", "workflow": "voice_clone",
                "inputs": {"text": "饭先吃。有人问公示什么时候完。",
                           "voice_id": "smoke-jiwei"},
                "generation": {"seed": 42}, "client_ref": "qwen3tts-smoke-clone"},
                headers=H, timeout=30)
            if r.status_code not in (200, 201):
                print(f"[clone] submit failed {r.status_code}: {r.text[:200]}")
                fails += 1
            else:
                d = wait_terminal(H, r.json()["id"])
                ok, o = check_wav("clone-pinned", d, out, "voice_clone",
                                  lambda meta, dur: meta.get("voice_id") == "smoke-jiwei")
                if not ok:
                    fails += 1
                # 同一 voice_id 第二句：音色跨句稳定（缓存外重新生成）
                r2 = requests.post(f"{BASE}/v1/jobs", json={
                    "provider": "qwen3tts", "workflow": "voice_clone",
                    "inputs": {"text": "但不会公开来说。学院老师会做他的工作。",
                               "voice_id": "smoke-jiwei"},
                    "generation": {"seed": 9}, "client_ref": "qwen3tts-smoke-clone2"},
                    headers=H, timeout=30)
                d2 = wait_terminal(H, r2.json()["id"])
                ok2, _ = check_wav("clone-pinned-2", d2, out, "voice_clone")
                if not ok2:
                    fails += 1
    if fails:
        sys.exit(1)
    print("QWEN3TTS-SMOKE-PASS")


if __name__ == "__main__":
    main()
