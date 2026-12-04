"""Download Qwen3-TTS-12Hz-1.7B-VoiceDesign weights into /mnt/data/AV/models
(same redline + verification posture as download_weights.py: hf-mirror source,
streamed sha256 vs HF LFS oid, registered in data/weights.json).

usage: python3 tools/download_qwen3tts.py [--repo Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
sys.path.insert(0, "/mnt/data/AV/JAV")

from jav import config  # noqa: E402

REPO = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
# dest defaults to <repo basename> under /mnt/data/AV/models — NEVER let two
# repos share a directory (same model.safetensors filename = silent clobber,
# 2026-10-20 incident: a --repo override without --dest overwrote VoiceDesign
# weights with Base weights).
MODELS_ROOT = Path(os.getenv("JAV_MODELS_DIR", "/mnt/data/AV/models"))
STAGING = config.DATA_DIR / "staging" / "qwen3tts"
REGISTRY = config.DATA_DIR / "weights.json"
MARGIN_BYTES = 20 * 1024**3
ENDPOINT = "https://hf-mirror.com"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch_manifest(repo: str) -> list[dict]:
    import requests
    url = f"{ENDPOINT}/api/models/{repo}/tree/main?recursive=true"
    r = requests.get(url, timeout=30, headers={"User-Agent": "jav-weight-sync/1.0"})
    r.raise_for_status()
    picked = []
    for f in r.json():
        if f["type"] != "file":
            continue
        lfs = f.get("lfs", {})
        if not lfs.get("size"):
            continue  # skip small text files (config/json/txt): fetched inline below
        picked.append({"path": f["path"], "size": lfs["size"],
                       "sha256": lfs.get("oid", "")})
    return picked


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--dest", default=None,
                    help="target dir (default: /mnt/data/AV/models/<repo basename>)")
    args = ap.parse_args()
    dest_root = Path(args.dest) if args.dest else MODELS_ROOT / args.repo.split("/")[-1]
    if dest_root.resolve() == MODELS_ROOT.resolve():
        raise SystemExit(f"refusing to download into {dest_root} (would collide with other models)")
    manifest = fetch_manifest(args.repo)
    if not manifest:
        log("no LFS files matched"); sys.exit(1)
    required = sum(f["size"] for f in manifest)
    log(f"{len(manifest)} LFS files, {required/1e9:.1f} GB total -> {dest_root}")

    free = shutil.disk_usage("/mnt/data").free
    if free < required + MARGIN_BYTES:
        log(f"ABORT: free {free/1e9:.1f} GB < required {required/1e9:.1f} GB + 20 GB margin")
        sys.exit(2)

    from huggingface_hub import hf_hub_download
    STAGING.mkdir(parents=True, exist_ok=True)
    registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}

    for f in manifest:
        target = dest_root / f["path"]
        if target.exists() and f["sha256"] and sha256_file(target) == f["sha256"]:
            log(f"skip (verified at destination): {f['path']}")
            registry[str(target)] = f | {"repo": args.repo, "ts": time.strftime("%F %T")}
            continue
        log(f"downloading {f['path']} ({f['size']/1e9:.2f} GB)...")
        t0 = time.time()
        local = Path(hf_hub_download(repo_id=args.repo, filename=f["path"],
                                     local_dir=str(STAGING), endpoint=ENDPOINT))
        got = local.stat().st_size
        if got != f["size"]:
            local.unlink(missing_ok=True)
            log(f"FAIL size {got} != {f['size']}")
            sys.exit(3)
        if f["sha256"]:
            h = sha256_file(local)
            if h != f["sha256"]:
                local.unlink(missing_ok=True)
                log(f"FAIL sha {h[:12]} != {f['sha256'][:12]}")
                sys.exit(3)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(local), target)
        dt = time.time() - t0
        registry[str(target)] = f | {"repo": args.repo, "ts": time.strftime("%F %T")}
        log(f"OK {target.name} ({got/1e9:.2f} GB, {dt:.0f}s, {got/1e6/max(dt,1):.0f} MB/s)")

    REGISTRY.write_text(json.dumps(registry, indent=1))
    # every non-LFS file (configs/tokenizer jsons incl. speech_tokenizer/):
    # the loader resolves them by exact relative path, none may be skipped
    import requests
    tree = requests.get(f"{ENDPOINT}/api/models/{args.repo}/tree/main?recursive=true",
                        timeout=30, headers={"User-Agent": "jav-weight-sync/1.0"}).json()
    for f in tree:
        if f["type"] != "file" or f.get("lfs", {}).get("size"):
            continue
        name = f["path"]
        try:
            r = requests.get(f"{ENDPOINT}/{args.repo}/resolve/main/{name}", timeout=30)
            if r.status_code == 200:
                target = dest_root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(r.content)
                log(f"text file: {name} ({len(r.content)} B)")
        except Exception as e:
            log(f"text file {name} skipped: {e}")
    log("DOWNLOAD_ALL_DONE")


if __name__ == "__main__":
    main()
