"""Regression cases from the calibration cutover review."""
import json
from pathlib import Path

import pytest

from tbsgen import calib, retry, stages_b
from tbsgen.state import read_json, write_json
from test_calib_ds4 import _cfg, _r
from test_calib_ds4_review import _ds4_env
from test_calib_s9 import _finish, _runs, _trial
from test_retry_policy import item, pipeline


def test_infra_limit_drains_siblings():
    runs = [dict(_r("glm", None), wave=1) for _ in range(3)]
    runs += [dict(_r("glm", "infra"), wave=w) for w in range(1, 5)]
    assert calib.ds4_plan(runs, _cfg(infra_retries=1)) == ("wait", None, 0)


def test_api_outage_is_infra(tmp_path):
    for status, message, reward, outcome in [(503, "", 0, "infra"), (None, "rate limit exceeded", 0, "infra"),
                                              (503, "", 1, "pass")]:
        trial = _trial(tmp_path, reward=reward)
        (trial / "agent").mkdir(exist_ok=True)
        (trial / "agent/claude-code.txt").write_text(json.dumps(
            dict(type="result", api_error_status=status, result=message)))
        assert calib.classify_trial(trial)["outcome"] == outcome


def test_paid_quota_rollover(tmp_path):
    p = pipeline(tmp_path)
    it = item(p, "S6C", "parked", "model_error:S6C:server")
    now = 1700000000
    book = {"paid_day": retry.today(now - 86400), "paid_count": 50}
    retry._maybe(p, it, now, p.cfg, book, False)
    assert retry._maybe(p, it, now + 600, p.cfg, book, False)["applied"]
    assert book["paid_count"] == 1


def test_first_retry_is_available(tmp_path):
    p = pipeline(tmp_path, retry=dict(classes={"model_error": dict(max_attempts=1, backoff=[10])}))
    item(p, "S8", "parked", "model_error:S8:server")
    assert retry.sweep(p, now=100, force=True)[0]["action"] == "scheduled"
    assert retry.sweep(p, now=101, force=True) == []
    assert retry.sweep(p, now=110, force=True)[0]["applied"]
