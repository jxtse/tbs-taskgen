"""Regression and performance tests for Batch 1 throughput & Opus cost optimizations."""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tbsgen import codeagent, diversity, gates, models, pools, probe_outputs, robust_probes, runner, sandbox, stages_a, stages_b
from tbsgen.config import load_config
from tbsgen.models import FakeClient, TeacherClient
from tbsgen.pipeline import Pipeline
from tbsgen.prompts_code import S5G_AUTHOR
from tbsgen.state import Store, read_json, write_json

from test_codeagent import _agent_item
from test_s5g_spec_check import _files as _s5g_files, _image_spec
from test_taskimage import BASE, DF


# ------------------------------------------------------------------ 1. Active-slot pool index
def test_pool_active_index_is_o_active_and_tracks_direct_writes(tmp_path, monkeypatch):
    monkeypatch.setattr(pools, "INDEX_MIN_ITEMS", 5)
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run"), "pool_index": True},
        "concurrency": {
            "pools": {"opus": {"cap": 4, "reserve": {"teacher": 1, "review": 1}}, "deepseek": {"cap": 0}},
            "routes": {"S4c": "deepseek", "S5G": "opus", "S9:glm": "deepseek", "S9:teacher": "opus", "S9R": "opus"},
        },
    })
    P = Pipeline(cfg)
    ids = P.ingest([dict(doi=f"10.1/idx-{i}") for i in range(10)])
    write_json(P.store.item(ids[0]).p("S5G", "run.json"), {"state": "launched", "job_name": "j0"}, pool_index=True)
    it1 = P.store.item(ids[1])
    it1.state.update(stage="S9", status="waiting")
    it1.save()
    write_json(it1.p("calib", "runs.json"), [dict(job_name="t1", who="teacher", state="launched", outcome=None, n=1)], pool_index=True)

    # First call bootstraps .pool-active/.ready
    u1 = pools.usage(P)
    assert u1["opus"]["used"] == 2
    assert (P.store.root / pools.INDEX_DIR / pools.INDEX_READY).is_file()

    # Subsequent calls must NOT call pools._items (no full directory scan!)
    monkeypatch.setattr(pools, "_items", lambda *a, **k: pytest.fail("full items scan should not run with warm index"))
    assert pools.usage(P)["opus"]["used"] == 2

    # Direct write_json of a newly launched job is immediately visible via marker-before-replace
    write_json(P.store.item(ids[2]).p("S5G", "run.json"), {"state": "launched", "job_name": "j2"}, pool_index=True)
    assert pools.usage(P)["opus"]["used"] == 3

    # Corrupt state.json on an active item keeps its calib slot
    it1.p("state.json").write_text("{")
    assert pools.usage(P)["opus"]["used"] == 3

    # Finished job drops occupancy immediately and marker is lazily pruned after PRUNE_GRACE_S
    write_json(P.store.item(ids[2]).p("S5G", "run.json"), {"state": "finished", "job_name": "j2"}, pool_index=True)
    assert pools.usage(P)["opus"]["used"] == 2
    marker = P.store.root / pools.INDEX_DIR / ids[2]
    old = time.time() - pools.PRUNE_GRACE_S - 5
    os.utime(marker, (old, old))
    assert pools.usage(P)["opus"]["used"] == 2
    assert not marker.exists()


# ------------------------------------------------------------------ 2. Pool-full short-circuit & live-poll priority
def test_pipeline_short_circuits_queued_s5g_and_polls_live_jobs_first(tmp_path, monkeypatch):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "concurrency": {
            "pools": {"opus": {"cap": 1, "reserve": {}}},
            "routes": {"S5G": "opus"},
        },
    })
    P = Pipeline(cfg)
    ids = P.ingest([dict(doi=f"10.1/q-{i}", title=f"Paper {i}") for i in range(12)])
    P.cfg["run"]["prioritize_live_polls"] = True
    # Item 0 is actively running a job; items 1..11 are queued waiting for an opus slot.
    live_id = ids[0]
    it0 = P.store.item(live_id)
    it0.state.update(stage="S5G", status="waiting", reason="S5G:agent_running")
    it0.save()
    write_json(it0.p("S5G", "run.json"), {"state": "launched", "job_name": "live0"})
    for iid in ids[1:]:
        it = P.store.item(iid)
        it.state.update(stage="S5G", status="waiting", reason="S5G:queued: pool opus full (1/1)")
        it.save()

    stepped = []
    real_step = P.step

    def spy_step(it):
        stepped.append((it.item_id, it.state.get("reason")))
        if it.item_id == live_id:
            return "ok"  # still running
        return real_step(it)

    monkeypatch.setattr(P, "step", spy_step)
    monkeypatch.setattr(stages_a, "_s5g", lambda P_, it_: it_.finish("waiting", "S5G:queued: pool opus full (1/1)"))

    P.run(stages={"S5G"})
    # Live job MUST be polled first, and only ONE queued item is probed before short-circuiting the other 10!
    assert stepped[0][0] == live_id
    assert len(stepped) == 2


# ------------------------------------------------------------------ 3. Per-pool slot_lock isolation
def test_slot_lock_glm_does_not_block_on_opus_pool_lock(tmp_path):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run"), "split_locks": True},
        "concurrency": {
            "pools": {"opus": {"cap": 4, "reserve": {}}, "deepseek": {"cap": 0}},
            "routes": {"S5G": "opus", "S9:glm": "deepseek", "S9:teacher": "opus", "S9R": "opus"},
        },
    })
    P = Pipeline(cfg)
    opus_lock = P.store.root / ".pool-opus.lock"
    with open(opus_lock, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            # S9:glm routes to deepseek, so slot_lock(P, "glm") must NOT touch .pool-opus.lock!
            entered = False
            with stages_b.slot_lock(P, "glm"):
                entered = True
            assert entered
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# ------------------------------------------------------------------ 4. Diversity cache equivalence & invalidation
def test_diversity_cached_admission_matches_uncached_and_invalidates(tmp_path):
    run = tmp_path / "run"
    store = Store(run)
    for iid, title in [("r1", "Bayesian optimal transport"), ("r2", "Spectral graph clustering")]:
        it = store.item(iid)
        it.state.update(stage="S10", status="done")
        it.save()
        write_json(it.p("S1_candidate.json"), {"title": title, "_target": f"method:{iid}"})
        write_json(it.p("_spec", "spec.json"), {"title": title, "domain": "statistics", "field": "bayesian",
                                                "competencies": ["bayesian"], "metrics": [], "depgraph": {"nodes": []}})
        write_json(it.p("_spec", "provenance.json"), {"target": f"method:{iid}"})
    (run / "release").mkdir()
    manifest = run / "release/manifest.jsonl"
    manifest.write_text(json.dumps({"item_id": "r1", "label": "hard"}) + "\n")

    P = SimpleNamespace(cfg=load_config(), store=store)
    cand = store.item("c1")
    write_json(cand.p("S1_candidate.json"), {"title": "Bayesian optimal transport 2", "_target": "method:r1"})
    diversity.admission(P, cand, "S5G")
    assert cand.state["diversity"]["S5G"]["released"] == 1
    assert cand.state["diversity"]["S5G"]["template_members"] == ["r1"]

    # Append r2 -> manifest stat changes -> cache invalidates automatically
    with manifest.open("a") as fh:
        fh.write(json.dumps({"item_id": "r2", "label": "hard"}) + "\n")
    cand2 = store.item("c2")
    write_json(cand2.p("S1_candidate.json"), {"title": "Other paper", "_target": "method:other"})
    diversity.admission(P, cand2, "S5G")
    assert cand2.state["diversity"]["S5G"]["released"] == 2
    assert cand2.state["diversity"]["S5G"]["template_members"] == []


# ------------------------------------------------------------------ 5. sandbox.local_mounts = True
def test_sandbox_local_mounts_skips_rsync_and_cleanup_container(tmp_path, monkeypatch):
    cfg = load_config(None, {
        "sandbox": {"backend": "ssh", "host": "tbs-local", "docker_config": "/w/dc", "local_mounts": True},
    })
    calls = []

    def fake_sh(cmd, timeout, env=None, cwd=None):
        calls.append(cmd)
        return dict(rc=0, out="ok", err="", sec=0.05)

    monkeypatch.setattr(sandbox, "sh", fake_sh)
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    r = sandbox.run(cfg, [(tmp_path / "in", "/app/data", "ro"), (tmp_path / "out", "/app/output", "rw")],
                    "python x.py", 60, "tbsgen-fast", root=True)
    assert r["rc"] == 0 and r["remote"] == "tbs-local"
    assert len(calls) == 1, f"expected exactly 1 ssh call, got {calls}"
    assert not any(c[0] == "rsync" for c in calls)
    cmd = calls[0][-1]
    assert f"{(tmp_path / 'in').resolve()}:/app/data:ro" in cmd
    assert f"{(tmp_path / 'out').resolve()}:/app/output:rw" in cmd
    assert "chmod -R a+rwX /app/output" in cmd


# ------------------------------------------------------------------ 6. PROG hidden cache & parallel S7 probes
def test_probe_hidden_main_uses_cache_when_present(tmp_path, monkeypatch):
    cache_root = tmp_path / "cache"
    (cache_root / "h1").mkdir(parents=True)
    (cache_root / "h1" / "ans.csv").write_text("id,val\na,1\nb,2\nc,3\n")
    dest = tmp_path / "dest"
    dest.mkdir()

    # Fake pwd.getpwnam("nobody") to match current uid/gid and point /probe_hidden_cache to tmp_path/cache
    real_path = probe_outputs.Path

    class PatchedPath(type(Path())):
        def __new__(cls, *args, **kwargs):
            if args == ("/probe_hidden_cache",):
                return real_path(cache_root)
            return real_path(*args, **kwargs)

    fake_pw = SimpleNamespace(pw_uid=os.geteuid(), pw_gid=os.getegid())
    monkeypatch.setattr(probe_outputs.pwd, "getpwnam", lambda name: fake_pw)
    monkeypatch.setattr(probe_outputs, "Path", PatchedPath)
    monkeypatch.setattr(probe_outputs.subprocess, "run", lambda *a, **k: pytest.fail("cache should avoid re-running ref"))
    monkeypatch.setattr(sys, "argv", ["solution_cli.py", "/tests/hidden/h1", str(dest)])
    probe_outputs.hidden_main("hidden_garbage", "h1", use_cache=True)
    assert (dest / "ans.csv").is_file() and (dest / "ans.csv").read_text() != "id,val\na,1\nb,2\nc,3\n"

    # Same check for robust_probes.hidden_main
    dest2 = tmp_path / "dest2"
    dest2.mkdir()
    monkeypatch.setattr(robust_probes.pwd, "getpwnam", lambda name: fake_pw)
    monkeypatch.setattr(robust_probes, "Path", PatchedPath)
    monkeypatch.setattr(robust_probes.subprocess, "run", lambda *a, **k: pytest.fail("cache should avoid re-running ref"))
    monkeypatch.setattr(sys, "argv", ["solution_cli.py", "/tests/hidden/h1", str(dest2)])
    robust_probes.hidden_main(json.dumps({"kind": "const", "file": "ans.csv"}), use_cache=True)
    assert (dest2 / "ans.csv").read_text().count(",2") == 3


def test_robust_probe_parallel_and_skip_advisory(tmp_path, monkeypatch):
    import shlex
    cfg = load_config(None, {"gates": {"parallel_workers": 4, "skip_advisory_on_blocking_fail": True}})
    task = tmp_path / "task"
    task.mkdir()
    (task / "instruction.md").write_text("Write `/app/output/a.csv` and `/app/output/b.csv`.\n")
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "a.csv").write_text("id,v1,v2\nx,1,10\ny,3,20\nz,5,30\n")
    (ref / "b.csv").write_text("id,w\nx,0.1\ny,0.2\nz,0.4\n")
    gen = tmp_path / "gen"
    (gen / "tests/hidden").mkdir(parents=True)

    def fake_run(cfg_, item_dir, mounts, cmd, *a, **k):
        out = mounts[0][0]
        spec = json.loads(shlex.split(cmd.split("&&", 1)[1])[-1])
        return dict(rc=0, out=json.dumps(robust_probes.apply(out, spec)) + "\n", err="")

    monkeypatch.setattr(runner.taskimage, "run", fake_run)
    monkeypatch.setattr(runner, "test", lambda *a, **k: dict(rc=0, reward="0", failed=["pub_err"],
                                                             metrics=[dict(name="pub_err", passed=False)]))
    work1 = tmp_path / "w1"
    work1.mkdir()
    r_full = runner.robust_probe(cfg, task, gen, ref, work1, False)
    assert r_full["ok"] and r_full["n_advisory"] > 0

    work2 = tmp_path / "w2"
    work2.mkdir()
    r_skip = runner.robust_probe(cfg, task, gen, ref, work2, False, skip_advisory=True)
    assert r_skip["ok"] and r_skip["n_advisory"] == 0 and len(r_skip["scopes"]) == r_skip["n_blocking"]


# ------------------------------------------------------------------ 7. S5G Stop hook, spec_repair & context hygiene
def test_s5g_stop_hook_is_installed_and_blocks_invalid_spec(tmp_path, monkeypatch):
    real_run = subprocess.run
    assert "Context and token hygiene" not in S5G_AUTHOR
    P, it, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    P.cfg["code"]["stop_hook"] = True
    P.step(it)
    rec = read_json(it.p("S5G/run.json"))
    staged = Path(rec["task"])
    hook = staged / "environment/work/contract/stop_check.py"
    settings = staged / "environment/work/contract/claude-stop-settings.json"
    df = (staged / "environment/Dockerfile").read_text()
    assert hook.is_file() and settings.is_file()
    assert "stop_check.py" in settings.read_text()
    assert "/app/.claude/settings.json" in df

    # Syntax-check and run stop_check.py with stop_hook_active=True -> exits cleanly with no output (never loops)
    compile(hook.read_text(), str(hook), "exec")
    r = real_run([sys.executable, str(hook)], input=json.dumps({"stop_hook_active": True}),
                 capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and r.stdout.strip() == ""


@pytest.mark.parametrize("interruption", ["none", "before_send", "sent", "response", "partial", "network", "price"])
def test_s5g_spec_repair_saves_structurally_invalid_spec(tmp_path, monkeypatch, interruption):
    bad_spec = dict(_image_spec(packages=["h5py==3.11.0"]), method_names=["FastSmoother"])
    good_spec = json.loads(json.dumps(bad_spec))
    bad_spec["depgraph"] = dict(bad_spec["depgraph"],
                                nodes=[n for n in bad_spec["depgraph"]["nodes"] if n.get("kind") != "deliverable"])
    P, it, _ = _agent_item(tmp_path, monkeypatch, _s5g_files(bad_spec), stage="S5G")
    P.cfg["taskimage"]["enabled"] = True
    P.cfg["code"]["spec_repair"] = True
    from tbsgen import prompts_code
    stages_a.prepare_authored_spec(good_spec, prompts_code.CODE_PROMPT_VERSION, True, True)
    fc = FakeClient(P.ledger, P.cfg, [{"stage": "S5G", "text": json.dumps(good_spec)}])
    P._clients["spec"] = fc
    assert P.step(it) == "ok"
    if interruption in ("network", "price"):
        if interruption == "price":
            fc.name = "unpriced"
            fc.real = True
        else:
            fc.script = [{"stage": "S5G", "error": "network"}]
        P.step(it.load())
        assert it.state["status"] == "dropped" and it.state["reason"] == "spec_invalid"
        if interruption == "price":
            assert not fc.log
        assert it.state["attempts"]["S5G:job"] == 1
        return
    if interruption != "none":
        def crash(*args, **kwargs):
            raise KeyboardInterrupt
        with monkeypatch.context() as m:
            if interruption == "before_send":
                m.setattr(fc, "chat", crash)
            elif interruption == "sent":
                m.setattr(fc, "_call", crash)
            elif interruption == "partial":
                def interrupt_depgraph(path, obj, **kwargs):
                    if path == it.p("_spec/depgraph.json"):
                        crash()
                    write_json(path, obj, **kwargs)
                m.setattr(stages_a, "write_json", interrupt_depgraph)
            else:
                m.setattr(stages_a, "save_raw", crash)
            with pytest.raises(KeyboardInterrupt):
                P.step(it.load())
    if interruption == "partial":
        it.p("_spec/spec.json").write_text("newer edit")
    P.step(it.load())
    if interruption in ("sent", "partial"):
        assert it.state["reason"] == "spec_invalid" and it.state["attempts"]["S5G:job"] == 1
        if interruption == "partial":
            assert it.p("_spec/spec.json").read_text() == "newer edit" and len(fc.log) == 1
        else:
            assert not fc.log
        return
    st = it.load().state
    assert st["stage"] == "S6I" and st["status"] == "active", st
    assert len(fc.log) == 1 and fc.log[0]["effort"] == "low"
    assert read_json(next(it.dir.glob("S5G_spec_repair-*.json")))["state"] == "installed"
    assert read_json(it.p("S5G_spec_repair.json"))["ok"] is True
    assert any(e["kind"] == "s5g_spec_repaired" for e in P.store.events())
    if interruption == "none":
        # The installed spec and its authored Dockerfile belong to the same job.
        P.cfg["code"]["dockerfile_lint_repair"] = True
        P._clients["repair"] = fc
        monkeypatch.setattr(stages_a.taskimage, "build", lambda *a, **kw: stages_a.taskimage.lint_failure(["lint"]))
        P.step(it)
        assert it.load().state["image_retry_used"] and len(fc.log) == 1



# ------------------------------------------------------------------ 8. S8 / S6C Prompt caching
def test_teacher_client_emits_user_cache_control_blocks(tmp_path, monkeypatch):
    cfg = load_config(None, {
        "run": {"root": str(tmp_path / "run")},
        "budget": {"daily_usd_total": 100.0},
        "models": {"teacher": {"url": "http://127.0.0.1:9999/v1/messages", "max_tokens": 1000}},
    })
    P = Pipeline(cfg)
    client = TeacherClient(P.ledger, P.cfg, "teacher")
    sent = []

    class FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({
                "model": "claude-opus-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "ok"}],
                "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 1000},
            }).encode()

    class FakeOpener:
        def open(self, req, timeout=0):
            sent.append(json.loads(req.data.decode()))
            return FakeResp()

    monkeypatch.setattr(models.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    client.chat("sys", "dynamic tail", stage="S8", item="i1", max_tokens=1000, cached_prefix="big static prefix")
    client.chat("sys", "first prompt", stage="S6C", item="i1", max_tokens=1000, cache_user=True)
    client.chat("sys", "tail", stage="S9P", item="i1", max_tokens=1000, cached_prefix="pre")

    assert sent[0]["messages"][0]["content"] == [
        {"type": "text", "text": "big static prefix", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "dynamic tail"},
    ]
    assert sent[1]["messages"][0]["content"] == [
        {"type": "text", "text": "first prompt", "cache_control": {"type": "ephemeral"}},
    ]
    # S9P stays plain string for non-Anthropic compatibility
    assert sent[2]["messages"][0]["content"] == "pretail"


def test_inventory_timestamp_preserving_rewrite(tmp_path):
    import os
    from tbsgen import diversity
    path = tmp_path / "inventory.json"
    cfg = load_config()
    cfg["diversity"]["o70_inventory"] = str(path)
    pipeline = SimpleNamespace(cfg=cfg, store=Store(tmp_path))
    item = pipeline.store.item("candidate")
    write_json(item.p("S1_candidate.json"), {"_target": "t"})
    path.write_text('{"target_group":{"t":"A"}}')
    st = path.stat()
    assert diversity.o70_quota(pipeline, item)["group"] == "A"
    path.write_text('{"target_group":{"t":"B"}}')
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert diversity.o70_quota(pipeline, item)["group"] == "B"


@pytest.mark.parametrize("needs_repair", [False, True])
def test_stopped_spec_model_ingests_finished_job(tmp_path, monkeypatch, needs_repair):
    spec = dict(_image_spec(packages=["h5py==3.11.0"]), method_names=["FastSmoother"])
    if needs_repair:
        spec["depgraph"]["nodes"] = [n for n in spec["depgraph"]["nodes"] if n["kind"] != "deliverable"]
    pipeline, item, _ = _agent_item(tmp_path, monkeypatch, _s5g_files(spec), stage="S5G")
    pipeline.cfg["taskimage"]["enabled"] = True
    pipeline.cfg["code"]["spec_repair"] = True
    client = FakeClient(pipeline.ledger, pipeline.cfg, [])
    pipeline._clients["spec"] = client
    assert pipeline.step(item) == "ok"
    pipeline.stopped_models.add(client.name)
    result = pipeline.step(item.load())
    assert item.p("S5G_result.json").exists()
    assert result == "ok"
    if needs_repair:
        assert item.load().state["reason"] == "spec_invalid"
    assert item.load().state["stage"] == ("S5G" if needs_repair else "S6I")
    assert not client.log and not list(item.dir.glob("S5G_spec_repair-*.json"))


@pytest.mark.parametrize("enabled", [False, True])
def test_s5g_stage_budget_stops_s5g(tmp_path, monkeypatch, enabled):
    pipeline, item, _ = _agent_item(tmp_path, monkeypatch, {}, stage="S5G", spec_repair=enabled)
    pipeline.cfg["budget"]["daily_usd_per_stage"]["S5G"] = 0
    assert pipeline.step(item) == "paused"
    assert item.load().state["reason"] == "budget:daily_stage"
    assert pipeline.stopped_models == {"S5G"}
