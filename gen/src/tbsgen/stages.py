"""The pipeline's stage registry: one ordered list of modules, the single source of truth for what the
pipeline does and in which order.

A *module* is one step of the pipeline as a person talks about it ("screen", "measure", "calibrate").  Each
module owns one or more *internal stage ids* (``S1``, ``S2a``, ... ``S10``) — the ids that are written to
``state.json``, the spend ledger, ``events.jsonl``, artefact file names and remote job names.  Those ids are
frozen: thousands of in-flight items and every historical ledger row carry them, so this module only names
them, it never renames them.

    >>> import tbsgen.stages as stages
    >>> stages.module_of("S9R").name
    'review'
    >>> stages.display("S9")
    '14 calibrate (S9)'
    >>> sorted(stages.ids_of("07-author"))
    ['S5', 'S5G', 'S6A']

Modules are grouped into five *phases* for documentation and dashboards (supply, author, verify, calibrate,
release).  A module also carries the worker group that steps it (``pipeline.STAGE_GROUPS``), so a name can be
resolved to the ids one worker process should take.

Name resolution (``ids_of``, ``until_id``, ``reset_id``) accepts, case-insensitively for names:

  * a module name                  ``author``, ``calibrate``
  * a module number                ``07``, ``7``
  * a number and a name            ``07-author``, ``7 author``
  * an internal stage id           ``S5G``, ``s6a_run``
  * a phase name, prefixed         ``phase:author`` — a bare phase name is accepted only when it is not also a
                                   module name (``author`` and ``calibrate`` are both, there the module wins)
  * a phase name, bare             ``verify``

``pipeline.parse_stages`` resolves worker-group names *before* module and phase names, so ``--stages intake``
keeps its historical meaning (every supply module) rather than module 01 only.
"""
from __future__ import annotations

from dataclasses import dataclass

from .state import STAGES

__all__ = ["Module", "Phase", "MODULES", "PHASES", "ORDER", "module_of", "module_of_optional", "ids_of",
           "display", "order_key", "phase_of", "is_legacy", "until_id", "reset_id"]


@dataclass(frozen=True)
class Module:
    """One pipeline step.  ``ids`` are the internal stage ids, current one first and legacy ones after it."""

    number: str
    name: str
    ids: tuple[str, ...]
    description: str
    group: str = ""
    legacy_ids: frozenset[str] = frozenset()

    @property
    def label(self) -> str:
        return f"{self.number} {self.name}"

    @property
    def legacy(self) -> bool:
        return bool(self.legacy_ids)

    def id_label(self, internal_id: str) -> str:
        mark = ", legacy" if internal_id in self.legacy_ids else ""
        return f"{self.label} ({internal_id}{mark})"

    def __contains__(self, internal_id: str) -> bool:
        return internal_id in self.ids


@dataclass(frozen=True)
class Phase:
    """A documentation/dashboard grouping of consecutive modules."""

    name: str
    modules: tuple[str, ...]        # module numbers, in order
    description: str = ""


MODULES: tuple[Module, ...] = (
    Module("01", "intake", ("S1",), "paper record created", "intake"),
    Module("02", "screen", ("S2a", "S2"), "code-signal prescreen + LLM screen of the abstract", "intake"),
    Module("03", "fulltext", ("S3",), "full text download", "intake"),
    Module("04", "code", ("S3b", "S3c"), "confirm the authors' code exists, fetch and pin it", "code"),
    Module("05", "probe", ("S4",), "LLM feasibility probe on the full text", "intake"),
    Module("06", "runcheck", ("S4c",), "agent job: install and run the authors' code", "agent"),
    # S5 (spec) + S6A (generate files) are the older two-model-call authoring path; S5G is the current one.
    Module("07", "author", ("S5G", "S5", "S6A"), "agent job writes spec + task files", "agent",
           legacy_ids=frozenset({"S5", "S6A"})),
    Module("08", "image", ("S6I",), "build the task image", "build"),
    Module("09", "measure", ("S6A_run", "S6B", "S6M"),
           "run reference/mid/naive, set thresholds, rewrite mid baseline", "sandbox"),
    Module("10", "tests", ("S6C",), "write grader tests and statement", "sandbox"),
    Module("11", "gates", ("S7",), "automatic quality gates", "sandbox"),
    Module("12", "repair", ("S8",), "model repair loop", "sandbox"),
    Module("13", "package", ("PKG",), "package the task", "sandbox"),
    Module("14", "calibrate", ("S9",), "difficulty calibration runs (student/teacher)", "calib"),
    Module("15", "review", ("S9R",), "review agent", "calib"),
    Module("16", "release", ("S10",), "release", "calib"),
)

PHASES: tuple[Phase, ...] = (
    Phase("supply", ("01", "02", "03", "04", "05"), "paper admitted, full text and feasibility known"),
    Phase("author", ("06", "07", "08"), "the task is authored and its image built"),
    Phase("verify", ("09", "10", "11", "12"), "measured, graded, gated and repaired"),
    Phase("calibrate", ("13", "14"), "packaged and calibrated"),
    Phase("release", ("15", "16"), "reviewed and released"),
)

# Every internal stage id in pipeline order: the states in `state.STAGES`, with the sub-stages that only the
# orchestrator knows (S6A_run right after S6A, S6M right after S6B) in their execution place.  Filtering ORDER
# back to the states gives `state.STAGES` unchanged.
ORDER: tuple[str, ...] = (
    "S1", "S2a", "S2", "S3", "S3b", "S3c", "S4", "S4c", "S5", "S5G", "S6I", "S6A", "S6A_run", "S6B", "S6M",
    "S6C", "S7", "S8", "PKG", "S9", "S9R", "S10",
)

_MODULE_OF: dict[str, Module] = {internal_id: module for module in MODULES for internal_id in module.ids}
_MODULE_BY_NUMBER: dict[str, Module] = {module.number: module for module in MODULES}
_MODULE_BY_NAME: dict[str, Module] = {module.name: module for module in MODULES}
_PHASE_BY_NAME: dict[str, Phase] = {phase.name: phase for phase in PHASES}


def _validate() -> None:
    """The registry is consistent: ids unique, names/number unique, every state-machine stage covered."""
    for internal_id in ORDER:
        assert ORDER.count(internal_id) == 1, f"{internal_id} is listed more than once in ORDER"
    assert len(_MODULE_BY_NUMBER) == len(MODULES), "module numbers are not unique"
    assert len(_MODULE_BY_NAME) == len(MODULES), "module names are not unique"
    assert [i for i in ORDER if i in STAGES] == list(STAGES), "ORDER disagrees with state.STAGES order"
    missing = [stage for stage in STAGES if stage not in _MODULE_OF]
    assert not missing, f"state.STAGES ids without a module: {missing}"
    for module in MODULES:
        assert module.ids, f"module {module.label} has no internal id"
        assert not (module.legacy_ids - set(module.ids)), f"module {module.label} marks unknown ids legacy"
        assert all(i in ORDER for i in module.ids), f"module {module.label} names an id missing from ORDER"


_validate()


def module_of(internal_id: str) -> Module:
    """The module that owns an internal stage id (KeyError if it is not a pipeline stage)."""
    return _MODULE_OF[internal_id]


def module_of_optional(internal_id: str) -> Module | None:
    return _MODULE_OF.get(internal_id)


def _lookup(name: str) -> "Module | Phase | str":
    key = str(name).strip()
    if key.startswith("phase:"):
        phase = _PHASE_BY_NAME.get(key[len("phase:"):].strip().lower())
        if phase is None:
            raise ValueError(f"unknown phase: {name!r}")
        return phase
    lowered = key.lower()
    module = (_MODULE_BY_NAME.get(lowered) or _MODULE_BY_NUMBER.get(lowered)
              or (_MODULE_BY_NUMBER.get(lowered.zfill(2)) if lowered.isdigit() else None))
    if module is not None:
        return module
    phase = _PHASE_BY_NAME.get(lowered) if lowered not in _MODULE_BY_NAME else None
    if phase is not None:
        return phase
    number, _, rest = lowered.replace("-", " ").replace("_", " ").partition(" ")
    if number.isdigit() and rest.strip():
        module = _MODULE_BY_NUMBER.get(number.zfill(2))
        if module is not None and module.name == rest.strip():
            return module
    try:
        return _ID_TO_ID[key.upper()]
    except KeyError:
        raise ValueError(f"unknown stage id, module or phase: {name!r}") from None


_ID_TO_ID: dict[str, str] = {internal_id.upper(): internal_id for internal_id in ORDER}


def ids_of(name_or_id: str, *, include_legacy: bool = True) -> set[str]:
    """Internal stage ids behind a module name / number / 'number-name' / phase name / internal id.

    ``include_legacy=False`` drops the ids of a path no longer used for new work (module 07's S5 and S6A), which
    is what a worker starting new steps wants; historical items and ledgers still carry them.
    """
    target = _lookup(name_or_id)
    if isinstance(target, Module):
        return set(target.ids) if include_legacy else set(target.ids) - target.legacy_ids
    if isinstance(target, Phase):
        out: set[str] = set()
        for number in target.modules:
            module = _MODULE_BY_NUMBER[number]
            out.update(module.ids if include_legacy else set(module.ids) - module.legacy_ids)
        return out
    return {target}


def is_legacy(internal_id: str) -> bool:
    module = _MODULE_OF.get(internal_id)
    return bool(module and internal_id in module.legacy_ids)


def phase_of(internal_id: str) -> Phase:
    module = module_of(internal_id)
    return next(phase for phase in PHASES if module.number in phase.modules)


def display(internal_id: str) -> str:
    """Human label of a stage, e.g. ``'07 author (S5G)'``.  Unknown ids (ledger-only stages such as ``S9P``)
    are returned unchanged so reports never crash on them."""
    module = _MODULE_OF.get(internal_id)
    return module.id_label(internal_id) if module else str(internal_id)


def order_key(name_or_id: str) -> tuple[int, int, str]:
    """Sort key in pipeline order; unknown names sort last (so a report keeps them, visibly apart)."""
    module = _MODULE_OF.get(str(name_or_id))
    if module is not None:
        return int(module.number), module.ids.index(str(name_or_id)), ""
    return len(MODULES) + 1, 0, str(name_or_id)


def until_id(name_or_id: str) -> str:
    """The internal id a ``run --until NAME`` stops after: a module's last current id, a phase's last id.

    A module with several ids that are all part of the live path (``09 measure``) resolves to its last one
    (S6M); legacy ids are skipped so ``--until author`` means S5G, not S6A.
    """
    target = _lookup(name_or_id)
    if isinstance(target, str):
        return target
    ids = ids_of(name_or_id)
    if len(ids) > 1:
        current = ids_of(name_or_id, include_legacy=False)
        ids = current or ids
    ordered = [internal_id for internal_id in ORDER if internal_id in ids]
    return ordered[-1]


def reset_id(name_or_id: str) -> str:
    """The single internal id a ``reset --stage NAME`` accepts; a name covering several ids is an error."""
    ids = ids_of(name_or_id)
    if len(ids) > 1:
        listed = ", ".join(internal_id for internal_id in ORDER if internal_id in ids)
        raise ValueError(f"{name_or_id!r} covers {len(ids)} pipeline stages ({listed}); name one of them")
    return next(iter(ids))
