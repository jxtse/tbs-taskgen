"""Tests for PR #107: multi-line apt pin stripping in official packaging + multi-seed robust reference thresholds."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tbsgen import difficulty, official, official_ci, spec, stages_a
from tbsgen.config import load_config
from tbsgen.state import Item, read_json, write_json


def test_official_agent_files_strips_multiline_and_multi_pkg_apt_pins(tmp_path):
    """Regression test for Batch 4 doi-5552b318310c930d: multi-line apt-get install with pkg=ver pins must be
    stripped completely so official_ci.check_dockerfile_sanity passes, while pip pins and flags stay intact."""
    recipe = """\
FROM python:3.11.11-slim-bookworm@sha256:a8e0a3090316aed0b11037aac613aef32fb1747dcc1dcb5c0f6c727a0113a07f

RUN apt-get update && apt-get install -y --no-install-recommends -o Acquire::Retries=3 \\
    libexpat1=2.5.0-1+deb12u2 \\
    libglib2.0-0=2.74.6-2+deb12u3 \\
    gdal-bin=3.6.2+dfsg-1+b2 \\
    && rm -rf /var/lib/apt/lists/*

RUN apt install -y ca-certificates=20230311 curl=7.88.1-10+deb12u8 && pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1

WORKDIR /app
"""
    cooked, req = official.agent_files(recipe, "numpy==2.1.3\nscipy==1.14.1\n", official.DEFAULTS)
    assert "libexpat1=2.5.0" not in cooked
    assert "libglib2.0-0=2.74.6" not in cooked
    assert "gdal-bin=3.6.2" not in cooked
    assert "ca-certificates=20230311" not in cooked
    assert "curl=7.88.1" not in cooked
    assert "libexpat1" in cooked and "libglib2.0-0" in cooked and "gdal-bin" in cooked
    assert "Acquire::Retries=3" in cooked
    assert "numpy==2.1.3" in cooked and "scipy==1.14.1" in cooked

    # Verify official_ci.check_dockerfile_sanity accepts the cooked Dockerfile
    env = tmp_path / "environment"
    env.mkdir()
    (env / "Dockerfile").write_text(cooked)
    assert official_ci.check_dockerfile_sanity(tmp_path) == []


def test_s6a_run_measures_ref_extra_seeds_and_widens_thresholds(tmp_path, monkeypatch):
    """gen.ref_extra_seeds runs generate+ref on extra seeds so set_thresholds sees true multi-seed ref scatter
    and difficulty.check_lever_separation still checks mid/naive strictly over their own measured seeds."""
    cfg = load_config(None, {
        "run": {"root": str(tmp_path)},
        "gen": {"seeds": [0, 1], "ref_extra_seeds": [2, 3, 4, 5]},
        "thresholds": {"loose_margin": 1.0},
    })
    it = Item(tmp_path, "doi-aspired-sim")
    it.dir.mkdir(parents=True)
    for rel in ("task/solution/solve.py", "task/baselines/mid.py", "task/baselines/naive.py"):
        p = it.p(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("# stub\n")
    sp = {
        "metrics": [
            {"name": "public_wave_rmse_A", "direction": "<=", "on": "public"},
            {"name": "hidden_flux_p90", "direction": "<=", "on": "hidden"},
        ]
    }
    write_json(it.p("_spec", "spec.json"), sp)
    write_json(it.p("state.json"), {"item_id": it.item_id, "stage": "S6A_run", "status": "active",
                                    "history": [], "attempts": {}})
    it.load()

    # Simulate Batch 4 ASPIRED: seed 0/1 have lucky low wave RMSE (~0.01), seed 4 has realistic scatter (0.025)
    wave_by_seed = {0: 0.0096, 1: 0.0114, 2: 0.015, 3: 0.018, 4: 0.025, 5: 0.014}
    calls = []

    monkeypatch.setattr("tbsgen.runner.generate", lambda c, t, s, dst: {"rc": 0, "sec": 0.1, "err": "", "public_mb": 1.0})
    monkeypatch.setattr("tbsgen.runner.speed_bench", lambda c, t, g, w, s: {"sec": 0.1})

    def fake_solve(c, t, g, prog, w, tag):
        calls.append(tag)
        out = w / f"out-{tag}"
        out.mkdir(parents=True, exist_ok=True)
        return {"rc": 0, "sec": 0.1, "err": "", "outdir": str(out)}

    def fake_measure(c, t, g, outdir, w, tag):
        if tag.startswith("nop"):
            return {"rc": 0, "err": "", "values": {"public_wave_rmse_A": 1e6, "hidden_flux_p90": 1e6}}
        s = int(tag[-1])
        if tag.startswith("ref"):
            return {"rc": 0, "err": "", "values": {"public_wave_rmse_A": wave_by_seed[s], "hidden_flux_p90": 0.085}}
        if tag.startswith("mid"):
            return {"rc": 0, "err": "", "values": {"public_wave_rmse_A": wave_by_seed[s], "hidden_flux_p90": 0.22}}
        return {"rc": 0, "err": "", "values": {"public_wave_rmse_A": 50.0, "hidden_flux_p90": 20.0}}

    monkeypatch.setattr("tbsgen.runner.solve", fake_solve)
    monkeypatch.setattr("tbsgen.runner.measure", fake_measure)

    class _P:
        pass
    P = _P()
    P.cfg = cfg
    stages_a.s6a_run(P, it)
    assert it.state["stage"] == "S6B"
    meas = read_json(it.p("S6A_measure.json"))
    assert sorted(meas["ref"].keys()) == ["0", "1", "2", "3", "4", "5"]
    assert sorted(meas["mid"].keys()) == ["0", "1"]
    assert sorted(meas["naive"].keys()) == ["0", "1"]
    # mid/naive were NOT executed on extra seeds 2..5
    assert not any(tag.startswith(("mid2", "mid3", "naive2", "naive3")) for tag in calls)

    th = spec.set_thresholds(sp, meas, cfg)
    assert th["status"] == "ok"
    # ref_worst picked up seed 4's 0.025 -> with loose_margin=1.0, threshold is 0.05 (well above 0.025 scatter!)
    assert th["thresholds"]["public_wave_rmse_A"]["ref_worst"] == pytest.approx(0.025)
    assert th["thresholds"]["public_wave_rmse_A"]["threshold"] >= 0.05
    assert th["thresholds"]["hidden_flux_p90"]["separating"] is True

    # Lever separation checks ref across all 6 seeds and mid/naive across their 2 measured seeds
    write_json(it.p("_spec", difficulty.DESIGN_FILE), {
        "profile": "p1",
        "levers": [{"weakness_id": "w1", "metrics": ["hidden_flux_p90"]}],
    })
    (it.p("task", "instruction.md")).write_text("Clean scientific statement.\n")
    chk = difficulty.check_lever_separation(it.dir, sp, th["thresholds"])
    assert chk["ok"] is True


def test_ref_extra_seeds_config_validation_and_overlay():
    overlay = Path(__file__).resolve().parents[1] / "configs" / "tbs-prod-frontier-neon-author.toml"
    cfg = load_config(overlay)
    assert cfg["gen"]["ref_extra_seeds"] == [2, 3, 4, 5]
    assert cfg["thresholds"]["loose_margin"] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="ref_extra_seeds"):
        load_config(None, {"gen": {"ref_extra_seeds": ["2"]}})
