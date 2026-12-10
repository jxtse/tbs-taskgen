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
