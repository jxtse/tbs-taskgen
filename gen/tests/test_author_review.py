import copy
import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tbsgen import codeagent, lessons, prompts_code, stages_a
from tbsgen.budget import BudgetStop
from tbsgen.config import load_config
from tbsgen.models import ModelError
from tbsgen.state import Store
from test_s5g_spec_check import _image_spec


@pytest.mark.parametrize("error", [BudgetStop("daily"), ModelError("server", "503"), None])
def test_repair_preserves_contract(tmp_path, error):
    store = Store(tmp_path)
    item = store.item("item")
    candidate = _image_spec()
    version = prompts_code.CODE_PROMPT_VERSION
    stages_a.prepare_authored_spec(candidate, version, True, True)
    spec = copy.deepcopy(candidate)
    spec["depgraph"]["nodes"].pop()
    candidate["metrics"][0]["name"] = "changed"

    def chat(*args, stage, **kw):
        if error:
            raise error
        return SimpleNamespace(text=json.dumps(candidate), stop_reason="end_turn", usage={}, usd=0, model="test")

    p = SimpleNamespace(client=lambda role: SimpleNamespace(chat=chat), cfg=load_config(), store=store)
    args = (p, item, spec, ["no deliverable node"], tmp_path, {}, version, True, True)
    if error:
        with pytest.raises(type(error)):
            stages_a._repair_authored_spec(*args)
    else:
        assert stages_a._repair_authored_spec(*args) is None
