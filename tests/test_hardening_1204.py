"""2026-12-04 加固回归：验证状态以 jobs 表为真相 / health degraded /
按 id 认领 / EventBus 有界且不泄漏。"""
import json

from jav import capabilities as caps
from jav import config
from jav.scheduler import EventBus


def _reset_caps(flags: dict | None = None):
    f = config.DATA_DIR / "capability_flags.json"
    if flags is None:
        f.unlink(missing_ok=True)
    else:
        f.write_text(json.dumps(flags))
    caps._CAPS_CACHE = None
    caps._LAST_GOOD_FLAGS = None


def _completed(store, provider="cosyvoice", workflow="t2a", profile="cosyvoice"):
    j = store.create_job(provider=provider, workflow=workflow, runtime_profile=profile,
                         payload={"text": "x"}, assets=[])
    store.set_status(j["id"], "completed")
    return j


# ------------------------------------------------- validation source of truth
def test_flags_file_missing_is_not_unvalidated_when_jobs_completed(fresh_store):
    """11-15 事故：flags 文件丢失 ≠ 全线未验证。jobs 表有成功记录即可用。"""
    _reset_caps(None)
    assert caps.is_available("cosyvoice", "t2a")[0] is False
    _completed(fresh_store)
    caps._CAPS_CACHE = None
    assert caps.is_available("cosyvoice", "t2a") == (True, "")


def test_flag_false_revokes_even_with_completed_jobs(fresh_store):
    _completed(fresh_store)
    _reset_caps({"cosyvoice.t2a": False})
    ok, reason = caps.is_available("cosyvoice", "t2a")
    assert not ok and reason == "revoked by operator"
    # 吊销是运维显式意图，不计入 degraded
    assert "cosyvoice.t2a" not in {d["workflow"] for d in caps.degraded()}
    _reset_caps(None)


def test_flag_true_still_preapproves(fresh_store):
    _reset_caps({"cosyvoice.t2a": True})
    assert caps.is_available("cosyvoice", "t2a")[0] is True
    _reset_caps(None)


def test_db_unreadable_falls_back_without_raising(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "nope" / "jav.db")
    assert caps._validated_from_jobs() == set()


# ------------------------------------------------------------- health ------
def test_health_reports_degraded_with_detail(app_client):
    _reset_caps(None)  # fresh store: no completed cosyvoice job, no flag
    h = app_client.get("/v1/health").json()
    assert h["status"] == "degraded"
    items = {d["workflow"]: d["reason"] for d in h["degraded"]}
    assert items["cosyvoice.t2a"].startswith("not validated")
    assert "zit.t2i" not in items  # zit 默认视为已验证


def test_health_probe_failure_is_not_500(app_client, monkeypatch):
    def boom():
        raise RuntimeError("probe exploded")
    monkeypatch.setattr(caps, "degraded", boom)
    r = app_client.get("/v1/health")
    assert r.status_code == 200
    assert r.json()["status"] == "degraded"
    assert "probe exploded" in r.json()["degraded"][0]["reason"]


# ------------------------------------------------------------- claim -------
def test_claim_job_is_compare_and_set(fresh_store):
    j = fresh_store.create_job(provider="zit", workflow="t2i", runtime_profile="zit",
                               payload={"prompt": "x"}, assets=[])
    got = fresh_store.claim_job(j["id"])
    assert got["id"] == j["id"] and got["status"] == "starting_runtime"
    assert got["started_at"]
    assert fresh_store.claim_job(j["id"]) is None          # 已被认领
    k = fresh_store.create_job(provider="zit", workflow="t2i", runtime_profile="zit",
                               payload={"prompt": "y"}, assets=[])
    fresh_store.set_status(k["id"], "cancelled")
    assert fresh_store.claim_job(k["id"]) is None          # 已取消
    assert fresh_store.claim_job("job_missing") is None


def test_tied_created_at_claims_exactly_the_chosen_job(fresh_store):
    """同 priority 同 created_at 平局：旧路径 claim_next 与 choose 可能挑不同行。"""
    from jav.scheduler import Scheduler

    class Sup:
        active_profile = None
        profiles = {}

    ts = "2026-12-04T00:00:00+00:00"
    ids = []
    for i in range(5):
        j = fresh_store.create_job(provider="zit", workflow="t2i", runtime_profile="zit",
                                   payload={"prompt": str(i)}, assets=[])
        fresh_store.update_job(j["id"], created_at=ts)
        ids.append(j["id"])
    sched = Scheduler(fresh_store, Sup())
    chosen = sched.choose()
    claimed = fresh_store.claim_job(chosen["id"])
    assert claimed["id"] == chosen["id"]
    still = {j["id"] for j in fresh_store.oldest_queued()}
    assert still == set(ids) - {chosen["id"]}


# ------------------------------------------------------------- event bus ---
def test_eventbus_drops_oldest_keeps_terminal():
    bus = EventBus()
    q = bus.subscribe("j1")
    for i in range(EventBus.MAXSIZE + 10):
        bus.publish("j1", {"status": "running", "i": i})
    bus.publish("j1", {"status": "completed"})
    assert q.qsize() == EventBus.MAXSIZE
    last = None
    while not q.empty():
        last = q.get_nowait()
    assert last == {"status": "completed"}


def test_eventbus_unsubscribe_frees_key():
    bus = EventBus()
    a, b = bus.subscribe("j1"), bus.subscribe("j1")
    bus.unsubscribe("j1", a)
    assert "j1" in bus._subs
    bus.unsubscribe("j1", b)
    assert "j1" not in bus._subs
    bus.unsubscribe("j1", b)        # 幂等
    bus.publish("j1", {"status": "x"})  # 无订阅者不报错
