"""The stage registry: one module per pipeline step, the internal stage ids frozen behind it.

The registry must cover every stage id the state machine and the orchestrator know, exactly once, in pipeline
order; names must resolve back to the same ids; and the CLI/`--stages` parsing must keep every worker-group
string the production drivers pass working unchanged.
"""
import argparse
import subprocess

import pytest

from tbsgen import cli, pipeline, stages
from tbsgen.pipeline import HANDLERS
from tbsgen.state import STAGES


# ------------------------------------------------------------------------------- coverage of the internal ids
def test_every_state_stage_maps_to_exactly_one_module():
    owners = {}
    for module in stages.MODULES:
        for internal_id in module.ids:
            assert internal_id not in owners, f"{internal_id} is owned by {owners[internal_id]} and {module.label}"
            owners[internal_id] = module.label
    assert set(owners) >= set(STAGES), f"state ids without a module: {sorted(set(STAGES) - set(owners))}"


def test_every_handler_and_substage_maps_to_exactly_one_module():
    for handler_stage in HANDLERS:
        module = stages.module_of(handler_stage)
        assert handler_stage in module, f"{handler_stage} not in its module {module.label}"
    # the orchestrator-only sub-stages
    assert stages.module_of("S6A_run").name == "measure"
    assert stages.module_of("S6M").name == "measure"


def test_registry_covers_nothing_the_state_machine_does_not_know():
    """ORDER is state.STAGES plus the two orchestrator sub-stages, nothing else."""
    extra = set(stages.ORDER) - set(STAGES)
    assert extra == {"S6A_run", "S6M"}
    assert set(stages.ORDER) == set(STAGES) | extra


def test_order_is_consistent_with_the_state_machine_order():
    assert [i for i in stages.ORDER if i in STAGES] == STAGES


def test_order_lists_each_id_once():
    assert len(stages.ORDER) == len(set(stages.ORDER))


def test_module_numbers_are_contiguous_and_phases_partition_modules():
    assert [int(m.number) for m in stages.MODULES] == list(range(1, len(stages.MODULES) + 1))
    covered = [number for phase in stages.PHASES for number in phase.modules]
    assert covered == [m.number for m in stages.MODULES], "phases must cover the modules in order, exactly once"


# ------------------------------------------------------------------------------- module ids, order, display
def test_module_ids_are_the_expected_ones():
    expected = {
        "01": {"S1"}, "02": {"S2a", "S2"}, "03": {"S3"}, "04": {"S3b", "S3c"}, "05": {"S4"},
        "06": {"S4c"}, "07": {"S5G", "S5", "S6A"}, "08": {"S6I"},
        "09": {"S6A_run", "S6B", "S6M"}, "10": {"S6C"}, "11": {"S7"}, "12": {"S8"}, "13": {"PKG"},
        "14": {"S9"}, "15": {"S9R"}, "16": {"S10"},
    }
    assert {m.number: set(m.ids) for m in stages.MODULES} == expected


def test_module_and_phase_names():
    assert [m.name for m in stages.MODULES] == [
        "intake", "screen", "fulltext", "code", "probe", "runcheck", "author", "image",
        "measure", "tests", "gates", "repair", "package", "calibrate", "review", "release"]
    assert [p.name for p in stages.PHASES] == ["supply", "author", "verify", "calibrate", "release"]


def test_legacy_ids_are_marked_and_only_module_07_has_them():
    legacy = {m.name for m in stages.MODULES if m.legacy}
    assert legacy == {"author"}
    author = next(m for m in stages.MODULES if m.name == "author")
    assert author.legacy_ids == frozenset({"S5", "S6A"})
    assert not stages.is_legacy("S5G") and stages.is_legacy("S5") and stages.is_legacy("S6A")


def test_display_uses_the_module_number_and_name():
    assert stages.display("S9") == "14 calibrate (S9)"
    assert stages.display("S5G") == "07 author (S5G)"
    assert stages.display("S5") == "07 author (S5, legacy)"
    # an unknown (ledger-only) stage is shown as-is so a report never crashes
    assert stages.display("S9P") == "S9P"


def test_display_of_every_stage_is_unique():
    labels = [stages.display(i) for i in stages.ORDER]
    assert len(labels) == len(set(labels)), "two stages would print the same label"


def test_order_key_sorts_in_pipeline_order_and_puts_unknown_last():
    mixed = ["S10", "S1", "PKG", "S6B", "S6A_run", "UNKNOWN"]
    assert sorted(mixed, key=stages.order_key) == ["S1", "S6A_run", "S6B", "PKG", "S10", "UNKNOWN"]


# ------------------------------------------------------------------------------- ids_of
@pytest.mark.parametrize("name, expected", [
    ("author", {"S5G", "S5", "S6A"}),
    ("AUTHOR", {"S5G", "S5", "S6A"}),              # names are case-insensitive
    ("07", {"S5G", "S5", "S6A"}),                  # module number
    ("7", {"S5G", "S5", "S6A"}),                   # unpadded number
    ("07-author", {"S5G", "S5", "S6A"}),           # number and name
    ("07 author", {"S5G", "S5", "S6A"}),
    ("screen", {"S2a", "S2"}),
    ("S5G", {"S5G"}),                              # an internal id resolves to itself
    ("s6a_run", {"S6A_run"}),
    ("measure", {"S6A_run", "S6B", "S6M"}),
    ("package", {"PKG"}),
    ("phase:supply", {"S1", "S2a", "S2", "S3", "S3b", "S3c", "S4"}),
    ("phase:verify", {"S6A_run", "S6B", "S6M", "S6C", "S7", "S8"}),
])
def test_ids_of_accepts_names_numbers_and_ids(name, expected):
    assert stages.ids_of(name) == expected


def test_ids_of_phase_and_module_do_not_collide_by_accident():
    """`author` and `calibrate` are both a module and a phase; the module wins for a bare name."""
    assert stages.ids_of("author") == {"S5G", "S5", "S6A"}
    assert stages.ids_of("phase:author") == {"S4c", "S5G", "S5", "S6A", "S6I"}
    assert stages.ids_of("calibrate") == {"S9"}
    assert stages.ids_of("phase:calibrate") == {"S9", "PKG"}
    assert stages.ids_of("verify") == {"S6A_run", "S6B", "S6M", "S6C", "S7", "S8"}   # a bare phase with no module clash


def test_ids_of_can_drop_the_legacy_path():
    assert stages.ids_of("author", include_legacy=False) == {"S5G"}
    assert stages.ids_of("phase:author", include_legacy=False) == {"S4c", "S5G", "S6I"}


def test_ids_of_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown"):
        stages.ids_of("nonsense")
    with pytest.raises(ValueError, match="unknown"):
        stages.ids_of("17")


# ------------------------------------------------------------------------------- until / reset helpers
def test_until_id_takes_the_last_stage_of_a_module_or_phase():
    assert stages.until_id("measure") == "S6M"
    assert stages.until_id("author") == "S5G"          # legacy S6A is skipped
    assert stages.until_id("screen") == "S2"
    assert stages.until_id("S4") == "S4"
    assert stages.until_id("phase:verify") == "S8"
    assert stages.until_id("supply") == "S4"


def test_reset_id_accepts_a_single_stage_module_only():
    assert stages.reset_id("package") == "PKG"
    assert stages.reset_id("S6B") == "S6B"
    with pytest.raises(ValueError) as err:
        stages.reset_id("measure")
    assert "S6A_run, S6B, S6M" in str(err.value), "the error lists the ids to choose from"


# ------------------------------------------------------------------------------- parse_stages backward compatibility
@pytest.mark.parametrize("value, expected", [
    ("intake,code", {"S1", "S2a", "S2", "S3", "S4", "S3b", "S3c"}),
    ("agent", {"S4c", "S5G"}),
    ("build,sandbox,S5,S6A,S6M", {"S6I", "S6A_run", "S6B", "S6C", "S7", "S8", "PKG", "S5", "S6A", "S6M"}),
    ("calib", {"S9", "S9R", "S10"}),
    ("harden", {"harden"}),
    ("S9,S9R", {"S9", "S9R"}),
    ("intake,agent,sandbox,calib,harden",
     {"S1", "S2a", "S2", "S3", "S4", "S4c", "S5G", "S6A_run", "S6B", "S6C", "S7", "S8", "PKG", "S9", "S9R", "S10",
      "S5", "S6A", "S6M", "harden"}),
])
def test_parse_stages_keeps_every_production_group_string(value, expected):
    assert pipeline.parse_stages(value) == expected


def test_a_group_name_wins_over_a_module_name_of_the_same_word():
    """`intake` is both a worker group (S1,S2a,S2,S3,S4) and module 01 (S1); the group meaning is preserved."""
    assert pipeline.parse_stages("intake") == pipeline.STAGE_GROUPS["intake"]
    assert pipeline.parse_stages("intake") != stages.ids_of("intake")
    # `code` is the group for S3b,S3c and module 04 is also S3b,S3c: same ids, resolved as the group
    assert pipeline.parse_stages("code") == pipeline.STAGE_GROUPS["code"]


def test_parse_stages_accepts_module_and_phase_names():
    assert pipeline.parse_stages("screen") == {"S2a", "S2"}
    assert pipeline.parse_stages("author") == {"S5G", "S5", "S6A"}
    assert pipeline.parse_stages("07") == {"S5G", "S5", "S6A"}
    assert pipeline.parse_stages("measure") == {"S6A_run", "S6B", "S6M"}
    # `calib` is the group (S9,S9R,S10); module 14 `calibrate` is narrower
    assert pipeline.parse_stages("calibrate") == {"S9"}
    assert pipeline.parse_stages("verify") == {"S6A_run", "S6B", "S6M", "S6C", "S7", "S8"}


def test_parse_stages_mixes_names_groups_and_ids():
    assert pipeline.parse_stages("screen,S9R,S8") == {"S2a", "S2", "S9R", "S8"}


def test_parse_stages_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown"):
        pipeline.parse_stages("nonsense")


# ------------------------------------------------------------------------------- CLI parsing
def _parse(argv):
    return cli.main(argv)


def test_cli_accepts_a_module_name_for_until(tmp_path, monkeypatch):
    """`tbsgen run --until measure` reaches the pipeline as its last id (S6M), not as a raw module name."""
    seen = {}

    class FakeStore:
        root = tmp_path

        def event(self, *a, **k):
            pass

    class FakePipeline:
        def __init__(self, cfg, **kw):
            self.cfg = cfg
            self.store = FakeStore()
            self.stopped_models = set()

        def run(self, *a, **kw):
            seen.update(kw)
            return {"progress": False}

    class FakeCaps:
        def __init__(self, *a, **k):
            pass

        def apply(self):
            pass

    import tbsgen.livecaps as livecaps
    monkeypatch.setattr(cli, "Pipeline", FakePipeline)
    monkeypatch.setattr(livecaps, "LiveCaps", FakeCaps)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: {"run": {"root": str(tmp_path)}})
    cli.main(["run", "--run", str(tmp_path), "--until", "measure"])
    assert seen["until"] == "S6M"


def test_cli_accepts_a_module_name_for_until_directly(tmp_path):
    """The argparse type is what turns the name into an id; check it without running the pipeline."""
    assert cli._until_arg("author") == "S5G"
    assert cli._until_arg("S4") == "S4"
    with pytest.raises(argparse.ArgumentTypeError):
        cli._until_arg("nonsense")
    with pytest.raises(argparse.ArgumentTypeError):
        cli._until_arg("S99")


def test_cli_until_help_still_rejects_an_unknown_stage(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["run", "--run", str(tmp_path), "--until", "S99"])


def test_cli_reset_stage_accepts_a_module_and_rejects_an_ambiguous_one(tmp_path):
    assert cli._reset_arg("package") == "PKG"
    assert cli._reset_arg("S6B") == "S6B"
    with pytest.raises(argparse.ArgumentTypeError, match="S6A_run, S6B, S6M"):
        cli._reset_arg("measure")


def test_cli_resume_stage_expands_module_names():
    assert cli._stage_ids_arg("calibrate") == ["S9"]
    assert cli._stage_ids_arg("screen") == ["S2a", "S2"]
    assert cli._stage_ids_arg("S9,S9R") == ["S9", "S9R"]
    with pytest.raises(argparse.ArgumentTypeError, match="empty stage filter"):
        cli._stage_ids_arg("")


# ------------------------------------------------------------------------------- status / report presentation
def test_status_by_stage_is_labelled_and_ordered(tmp_path):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    from tbsgen.dryrun import make_toy_candidate

    cfg = load_config(None, {"run": {"root": str(tmp_path)}})
    P = Pipeline(cfg, clients={})
    P.ingest([make_toy_candidate(tmp_path)])
    st = P.status()
    assert list(st["by_stage"]) == ["01 intake (S1)/active"], st["by_stage"]


def test_daily_report_shows_module_labels(tmp_path):
    from tbsgen.config import load_config
    from tbsgen.pipeline import Pipeline
    from tbsgen.report import daily_report

    cfg = load_config(None, {"run": {"root": str(tmp_path)}})
    P = Pipeline(cfg, clients={})
    P.store.event("stage_end", item="x", stage="S1", to="S2a", status="active", sec=0.1)
    text = daily_report(P).read_text()
    assert "01 intake (S1)" in text
