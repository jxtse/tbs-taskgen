"""Configuration for the v2 task-generation pipeline.

Every value not decided yet ("待定") is a config key with a conservative default; the
README lists them.  Budgets default to None: a *real* model cannot be called until the daily budget
for it is set explicitly (fake models are exempt).

Load order: DEFAULTS <- config.toml (optional) <- explicit overrides dict.
"""
from __future__ import annotations

import copy
import os
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]          # repo root (gen/ and retrieval/ live here)
# Optional external locations.  No machine-specific defaults: unset -> the feature that needs them is off
# (no full-text cache, no TB-Science dedup, no launcher-based calibration submit).  Set them in config.toml
# (fulltext.cache_dirs, probe.tbs_tasks_root, calib.harbor_root; TBS_HARBOR_ROOT also works for the last).
HARBOR_ROOT = os.environ.get("TBS_HARBOR_ROOT") or None     # directory holding your Harbor launcher scripts

DEFAULTS: dict[str, Any] = {
    "run": {
        "split_locks": False,  # reserve before staging and lock only the selected calibration pool
        "pool_index": False,  # enable only after every writer supports index publication
        "prioritize_live_polls": False,
        "throttle_idle_status": False,
        "root": None,                       # run directory; required
        "tasks_per_paper": 1,               # MVP: 1 task per paper (variants = S9b, calib.variant_depth)
    },
    # ---------------------------------------------------------------- budget / breaker
    "budget": {
        # USD per UTC+8 day.  None = not configured -> real model calls refuse to start.
        "daily_usd_total": None,
        "window_caps": [],
        "daily_usd_per_model": {},          # e.g. {"claude-opus-5-5": 50.0}
        "daily_total_exempt_models": [],    # models outside daily_usd_total (not checked, not counted)
        "daily_usd_per_stage": {},          # e.g. {"S6A": 20.0}
        "daily_calls_per_model": {},        # hard call caps, e.g. {"claude-opus-5-5": 6}
        "run_usd_total": None,              # whole-run caps (all days; daily caps reset at 0:00 UTC+8)
        # per-paper cap on the authoring stages (S4c..S8, incl. hardening rounds; not S9 calibration / S9R review):
        # settled + reserved USD of one item.  Agent jobs (S4c / S5G) get --max-budget-usd clamped to what is left
        "item_usd_cap": None,
        "item_usd_cap_stages": ["S4c", "S5", "S5G", "S6A", "S6M", "S6C", "S8"],
        # separate cap for all hardening rounds of one item together (difficulty.py; those stages + S7, reservations
        # tagged with the round).  None = the hardening rounds share item_usd_cap (the original rule); set: the
        # first version keeps item_usd_cap to itself and the rounds get this one
        "item_harden_usd_cap": None,
        # separate cap for all S9b variant rounds of one item together (a task the student labelled easy is re-
        # authored harder; those stages + S7, reservations tagged calls.variant).  Independent of the hardening
        # rounds' cap, so an item whose item_harden_usd_cap is spent still gets its variant rounds
        "item_variant_usd_cap": 15.0,
        # Per-paper review admission allowance (None = unlimited). Clamp each reservation to remaining USD.
        # The CLI receives the hold less review.preflight_usd for the launcher.
        "item_review_usd_cap": None,
        "item_review_usd_cap_stages": ["S9R"],
        "run_calls_per_model": {},
        "max_calls_per_item": 24,           # all stages, all attempts, one item
        "breaker_consecutive_errors": 4,    # N consecutive failed calls -> breaker opens for that model
        "breaker_open_on": ["quota", "auth"],  # these error classes open the breaker immediately
        "est_usd_per_call": 1.5,            # pre-call reservation used for the "would exceed" check
    },
    # ---------------------------------------------------------------- models
    "models": {
        "cheap": None,                      # 待定: cheap-model role; None -> rules-only fallbacks
        "roles": {                          # stage role -> model alias ("teacher"/"cheap"/"rules"/explicit)
            "screen": "rules",              # S2: "rules" (rules-v2, intake.screen) | "jev" (TypeSafe Jev, screen.jev)
            "probe": "rules",               # S4: "rules" (rule probe + TB-Science dedup) | "jev" (+ Jev task-ability
                                            # questions on the full-text opening, probe.jev; ~$0.0002 per paper)
            "spec": "teacher",              # S5
            "gen": "teacher",               # S6A
            "tests": "teacher",             # S6C
            "repair": "teacher",            # S8
            "prereview": "prereview",       # S9P, only when prereview.mode is enabled
            "review": "rules",              # S8 preservation review (mechanical diff; cheap model 待定)
            "code_owner": "rules",          # S3b ambiguous code links: "rules" (keep as own) | "jev" (cheap; never
                                            # the teacher model)
            "invert": None,                 # S7 L4b cheap-agent inversion attack (待定; disabled)
        },
        # The teacher model (S5 / S6 / S8): an Anthropic-compatible /v1/messages endpoint.  No default URL: set
        # models.teacher.url or TBS_TEACHER_URL.
        "teacher": {"model": "claude-opus-5-5", "url": os.environ.get("TBS_TEACHER_URL") or None,
                 "effort": "medium", "max_tokens": 32000, "timeout": 1800, "retries": 2,
                 # per-stage effort override, e.g. {"S6A": "low"}; empty -> "effort" for every stage
                 "effort_by_stage": {},
                 # empty answer with stop_reason=max_tokens (adaptive thinking used the whole output budget, seen on
                 # S6A at 64k with effort medium): one retry at this effort if it is lower than the call's; None -> no retry
                 "effort_on_thinking_exhausted": "low"},
        "prereview": {"model": "deepseek-chat", "url": None, "key_env": None,
                      "max_tokens": 6000, "timeout": 90},
        # USD per million tokens.  PLACEHOLDERS: set real prices for your model.
        "prices": {"claude-opus-5-5": {"in": 5.0, "out": 25.0, "cache_read": 0.5},
                   "deepseek-chat": {"in": 0.3, "out": 0.5, "cache_read": 0.03},
                   # TypeSafe list price: input tokens only, $0.042 per million (output not billed)
                   "jev-1.14.0": {"in": 0.042, "out": 0.0, "cache_read": 0.0},
                   "jev-latest": {"in": 0.042, "out": 0.0, "cache_read": 0.0},
                   "fake": {"in": 0.0, "out": 0.0}},
    },
    # ---------------------------------------------------------------- stages
    "screen": {
        # rules (rules-v2): each cue stem counts once, "survey" is negative only as a literature survey.  Keep
        # threshold picked on the dev half of the S2 reference set (gen/eval/screen_jev/).
        "min_score": 1,
        # Papers whose full text S3 has rarely or never obtained (history per rule below), dropped at S2 before
        # any screen call.  Match = DOI prefix [+ published before `before_year`].  Set to [] to disable.
        "blocklist": [
            {"name": "elsevier-pre2000", "doi_prefix": "10.1016", "before_year": 2000,
             "why": "Elsevier TDM returns metadata only for pre-2000 volumes (0/11)"},
            {"name": "sage", "doi_prefix": "10.1177", "why": "no TDM/OA route; 0/3"},
            {"name": "ams-meteorology", "doi_prefix": "10.1175", "why": "American Meteorological Society; 0/3"},
            {"name": "powder-diffraction", "doi_prefix": "10.1154", "why": "Powder Diffraction (Cambridge/ICDD); 0/3"},
            {"name": "asce", "doi_prefix": "10.1061", "why": "Cloudflare-walled, no TDM; 1/4"},
            {"name": "spie", "doi_prefix": "10.1117", "why": "mostly proceedings, no TDM/OA; 1/4"},
        ],
        # Blocklist auto-recheck: a rule that blocks more than `min_share` of any target's candidates is given a
        # small weekly trial quota — that many of its papers go through the normal S2 screen -> S3 fetch path
        # (nothing else changes).  Once a rule has `min_trials` decided trials its success rate decides: >=
        # `lift_rate` -> the rule is lifted (recorded; `tbsgen review summary` shows it), else it stays and the
        # weekly quota keeps probing.  Every trial / lift / keep is an event and lands in the review summary.
        "blocklist_recheck": {
            "min_share": 0.10,             # min blocked share of a target's candidates for trials
            "weekly_quota": 5,             # trial papers per rule per ISO week
            "min_trials": 5,               # decided trials before a lift decision
            "lift_rate": 0.6,              # full-text success rate that lifts a rule
        },
        "jev": {
            "model": "jev-1.14.0",          # pinned version (thresholds were set on it); "jev-latest" = alias
            "url": "https://api.typesafe.ai/v1/systemone",
            "key_env": "TYPESAFE_API_KEY",  # env var holding the key; inject from your secret store
            "proxy": "env",                 # "env": honour HTTPS_PROXY; "none": direct connection
            "timeout": 30,                  # seconds per HTTP attempt
            "max_retries": 4,               # 429 / 529 / 5xx / network: exponential backoff + retry-after
            "backoff_base": 1.0, "backoff_max": 30.0, "retry_after_max": 120,
            "concurrency": 4,               # parallel requests when prefetching a batch of S2 items
            "uncertain": "keep",            # "keep" (flagged uncertain=true) | "drop"
            "on_unavailable": "rules",      # no key / breaker open / API down: "rules" (rules fallback) | "park"
            "est_usd_per_call": 0.001,      # ledger reservation per call (actual ~1.3k input tokens ~ $0.00006)
            "max_chars": 4000,              # full-text opening sent when the record has no abstract (S4 re-screen)
            "thresholds": {},               # overrides of screen_jev.THRESHOLDS
            # paper types dropped on type alone (P(type) >= thresholds.type_drop), e.g. ["applied_study"]
            "drop_types": [],
        },
    },
    "fulltext": {
        # Cascade (first success wins).  Every network channel has its own switch; only cache + oa are on by
        # default.  See fulltext.py and README (S3).
        "cascade": ["cache", "oa", "elsevier", "wiley", "inst", "browser"],
        "cache_dirs": [],                   # read-only full-text caches (<key>.txt), e.g. an earlier pipeline's
        "write_cache_dir": None,            # downloaded texts + provenance json; None -> <run.root>/fulltext_cache
        "keep_raw": True,                   # also keep the raw PDF/XML under <write_cache_dir>/raw/
        "ledger_path": None,                # download ledger (sqlite); None -> <run.root>/fulltext_ledger.sqlite
        "queue_path": None,                 # browser queue (jsonl); None -> <run.root>/fulltext_queue.jsonl
        # a queue entry whose channels made a request and got nothing waits this long (doubling, max 8x).  Papers
        # only refused by the ledger (caps, cooldowns, breakers) or the egress check are not backed off: they are
        # due again when the earliest refusal lifts (see fulltext.classify).
        "queue_backoff_s": 21600,
        "min_chars": 8000,
        "title_match_min": 0.6,
        "max_pdf_mb": 40,
        "timeout": 90,
        "allow_network": True,              # False: cache only (every network channel off)
        "use_env_proxy": False,             # False: urllib ignores HTTP(S)_PROXY (ProxyHandler({}))
        "mailto": None,                     # contact address put in the User-Agent
        # Refuse network downloads unless the public egress IP is inside allow_cidrs (e.g. the institution's
        # ranges, so subscription access and IP-based TDM entitlements apply).  Checked once per ttl_s, for
        # urllib and (separately, through the browser) for the browser channel.  When a proxy routes per domain,
        # list a publisher-domain URL that echoes the client IP (e.g. a Cloudflare-fronted publisher's
        # "/cdn-cgi/trace") first, so the check sees the route the downloads take.
        "egress_check": {"enabled": False, "allow_cidrs": [], "ttl_s": 600, "timeout": 15,
                         "urls": ["https://api.ipify.org", "https://checkip.amazonaws.com"]},
        "oa": {"enabled": True, "europepmc": True, "unpaywall_email": None, "max_urls": 3, "skip_hosts": [],
               # Europe PMC's render endpoint (www.ebi.ac.uk .../fullTextXML) answered HTTP 500 on 38 of 49 requests
               # in e2e-prod-20261108/09: it is tried after the publisher / arXiv / Unpaywall links, and after
               # server_error_streak consecutive 5xx from one host that host is cooled for server_error_cooldown_s
               # (0 disables).  last_hosts: hosts sorted to the end of the OA candidate list.
               "europepmc_last": True,
               "last_hosts": ["www.ebi.ac.uk", "europepmc.org"],
               "server_error_streak": 5, "server_error_cooldown_s": 1800,
               # NCBI PMC (PMC ID converter + E-utilities efetch JATS) after Europe PMC, when europepmc_last
               "ncbi_pmc": True},
        "elsevier": {"enabled": False, "prefixes": ["10.1016/", "10.1006/", "10.1053/", "10.1067/"],
                     "key_env": "ELSEVIER_API_KEY", "insttoken_env": "ELSEVIER_INSTTOKEN"},
        "wiley": {"enabled": False, "prefixes": ["10.1002/", "10.1111/", "10.1029/", "10.1113/"],
                  "token_env": "WILEY_TDM_TOKEN"},
        # Publisher PDF URLs the institution's IP range is entitled to, e.g.
        # {prefix = "10.1007/", url = "https://link.springer.com/content/pdf/{doi}.pdf"}.  Empty by default.
        # cookies = true keeps Set-Cookie answers for that one download's redirect chain (nature.com sends every
        # PDF request through idp.nature.com and loops until its session cookie comes back).
        "inst": {"enabled": False, "routes": []},
        "browser": {
            "enabled": False,               # needs a local ego-browser (Ego Lite) with a logged-in profile
            "inline": False,                # False: S3 only queues; `tbsgen fetch` drains the queue
            "binary": "ego-browser",
            "space": "tbsgen-s3-fulltext",  # one fixed TaskSpace, reused
            "concurrency": 2,               # parallel publishers (one Page each); never 2 of one publisher
            "challenge_wait_s": 40,         # a challenge page must clear by itself within this, else cooldown
            "challenge_cooldown_s": 86400,
            "nav_timeout_s": 45, "download_timeout_s": 120, "script_timeout_s": 420, "max_navigations": 5,
            "download_wait_s": 6,           # extra wait for a download after the navigation settled
            "batch_only": False,            # true: the browser runs only in egress-gated batches (--browser)
            # Batch mode (`tbsgen fetch --browser`): the reviewed script first, then (agent.enabled) one Hermes CLI
            # agent run for the papers the script could not get.  See browser_agent.py.
            "batch": {
                "window_s": 600,            # egress window opened by the user (e.g. a VPN client paused for 10 min)
                "margin_s": 60,             # stop this long before the window ends
                "batch_max": 8,
                "per_publisher_max": 2,
                "require_http_first": True, # only papers the HTTP channels already tried (browser quota is small)
                "est_script_s": 60,         # planning estimates per paper (script run, agent run)
                "min_script_s": 20,         # no script is started with less time than this left in the window
                "est_agent_s": 120,
                "agent_fraction": 0.5,      # expected share of papers the script cannot get
                "poll_s": 5,                # --wait-for-egress: egress probe interval (>= 5 s; not a download)
                "max_wait_s": 1800,         # --wait-for-egress: give up (exit 0) after this
                "recheck_s": 30,            # egress re-check interval during a batch
                "probe_host_gap_s": 15,     # per echo host; rotate over several watch_urls for 5 s polling
                "watch_urls": [],           # IP-echo pages for the probes (rotated); [] -> egress_check.urls
                "refuse_hint": "",          # extra text printed when the browser egress is outside allow_cidrs
            },
            # Verification (bot wall) and login pages are never solved by the agent: with handoff.enabled the
            # tool hands the paper's TaskSpace to the user (macOS notification), waits up to wait_s for the
            # user to finish and continue (the agent works on other papers meanwhile), then re-checks the
            # page.  One hand-off per paper and per publisher per batch; the wait counts against the window.
            "handoff": {
                "enabled": False,           # repo default off; enable on the machine in front of the browser
                "wait_s": 120,              # max wait for the user (also capped by the window deadline)
                "notify": True,             # macOS notification when the control is handed to the user
                "bark_cmd": [],             # optional local notification command; off by default, never group chats
            },
            # Institution / WAYF domains every paper may navigate to (they are added to allowed_domains).
            "sso": {
                "domains": ["carsi.edu.cn", "openathens.net", "shibboleth.net"],
            },
            # Browser-autofill login on the institution's own SSO domains (also allowed for every paper):
            # `tbsgen-browser N sso_login` checks that Chromium autofilled the form (its :autofill state - values
            # are never read, returned or logged) and clicks Login; POST to the SSO domain only.  The submission
            # is counted BEFORE the click; no retry after a failure; at most max_submissions per batch; a
            # captcha / slider / SMS / MFA code or missing autofill hands the page to the user instead.
            "sso_login": {
                "enabled": False,           # repo default off; enable on the machine with the logged-in profile
                "domains": [],              # e.g. ["authserver.nju.edu.cn"]; HTTPS only
                "max_submissions": 2,       # per batch
            },
            "agent": {
                "enabled": False,
                "hermes_bin": "hermes",
                "provider": None,           # hermes --provider
                "model": None,              # hermes -m
                "provider_config": None,    # provider entry for the agent's isolated Hermes home (no api_key)
                "skills": [],               # skills linked into the agent's isolated Hermes home
                "max_violations": 3,        # blocked commands before the run is ended
                "max_turns": 80,
                "run_budget_s": 420,        # hermes --run-budget (also capped by the egress window)
                "extra_domains": ["doi.org"],   # always allowed besides the queued papers' publisher domains
                "gate_max_wait_s": 150,     # the per-paper gate waits at most this long for the publisher's slot
                "prompt_template": None,    # None -> packaged browser_agent_prompt.md
                "max_calls_per_paper": 25,  # ego-browser calls the agent may make per paper
                "max_navigations_per_paper": 12,   # page-changing calls per paper (open / click / click_xy / hover /
                                                   # scroll / select / type / back / sso_login / save_pdf)
                "vision": True,             # the agent may view the screenshots it saved (vision_analyze, batch only)
                "nav_gap_s": 2.5,           # min seconds between two page loads of the same publisher
                "call_timeout_s": 150,      # one ego-browser call of the agent
                "keep_batch_dir": False,    # keep prompt / wrapper state after the batch (debugging)
                "hermes_installs_dir": None,  # Hermes' dependency state; None -> <HERMES_HOME or ~/.hermes>/installs
            },
        },
        # Remote mode: run the HTTP channels (oa / elsevier / wiley / inst) on another host over ssh, e.g. a
        # machine on the institution's network.  The local ledger stays the only persistent ledger; see remote.py.
        "remote": {
            "enabled": False,
            "host": None,                   # ssh destination (alias from ~/.ssh/config)
            "python": None,                 # remote interpreter with tbsgen installed (absolute path)
            "workdir": None,                # remote data dir (job dirs live in <workdir>/jobs)
            "pdftotext": None,              # remote pdftotext binary (None -> "pdftotext" on PATH)
            "ca_file": None,                # remote CA bundle (None -> Python default, else a system bundle)
            "ssh": ["ssh", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4"],
            # a remote job starts no new paper after this; it also bounds how stale the job's copy of the ledger
            # state (cooldowns set meanwhile by the local browser) can get
            "max_job_s": 1800,
            "submit_grace_s": 600,  # release leases with no submitted marker after this interval
            "unreachable_after_s": 1800,  # stop waiting after continuous SSH failure; retain the lease
            "stale_after_s": 7200,  # observe a missing or dead job this long before reclaiming its lease
            "batch_max": 50,
            # Command printing a JSON object of secrets on stdout; it gets the wanted names (JSON list) on stdin.
            # None -> read them from this process's environment.  Secrets go to the remote worker on ssh stdin.
            "secrets_cmd": None,
            # Deployment (`tbsgen remote deploy` / `status`): the remote git checkout of this repository and the
            # dependency sync run in its gen/ directory after the checkout.
            "code_dir": None,               # e.g. "~/tbsgen/code"
            "deploy_sync": "uv sync -q --no-dev",
            "scp": ["scp", "-q", "-o", "BatchMode=yes"],
            # `tbsgen fetch` refuses to start a remote job (before anything is leased or sent) when the local
            # package has uncommitted changes or the remote code fingerprint differs; fix with `remote deploy`.
            "require_clean_tree": True,
            "preflight": True,
        },
        # A TDM API (elsevier / wiley) answering 200 with too little text (metadata / abstract only: the
        # institution does not subscribe to that volume): that (channel, DOI) is never asked again.
        # ttl_days: forget such records after this many days (None: never).
        "not_entitled": {"enabled": True, "channels": ["elsevier", "wiley"], "ttl_days": None},
        "pdftotext": None,                  # pdftotext binary; None -> "pdftotext" on PATH
        "ca_file": None,                    # CA bundle for HTTPS; None -> Python default, else a system bundle
        # Caps / pacing (dlledger.DEFAULT_LIMITS etc.); dicts merge per channel / host.
        "limits": {},
        "global_limits": {},
        "host_caps": {},
        "host_hourly_caps": {},             # per download host: hourly attempt cap overriding the channel default
        "meta_limits": {},                  # per metadata host: daily_calls / hourly_calls / gap_s / jitter_s
    },
    # Order in which active items are stepped (pipeline.Pipeline.order).  Matters for the expensive model stages:
    # with a daily call cap only the first few papers get S5 each day.  e2e-prod-20261109 ordered globally by Jev
    # score and 6 of the 12 papers that reached S5 were cosmology perturbation-theory papers from one target.
    "schedule": {
        "order": "round_robin",             # "round_robin" (targets in turn, best score first within a target) |
                                            # "score" (global score order) | "id" (item id; old behaviour)
        # within a target, a paper whose title shares >= this fraction of content words (Jaccard) with a paper
        # already placed earlier in that target is moved behind the others (method near-duplicates); 0 disables
        "similar_title_jaccard": 0.5,
        # optional JSON file of historical shrunk easy rates (e.g. easy-priors.json with base_easy + by_group /
        # by_target). When set, targets with lower easy rate (higher hard yield) are scheduled ahead of high-easy
        # targets; missing / unreadable files fall back to the default score order.
        "easy_priors_path": None,
    },
    # ---------------------------------------------------------------- automatic retry (retry.py)
    # Transient failures are retried automatically instead of waiting for a human: a class per failure kind, each
    # with a backoff schedule, an attempt budget and a cost kind (a "paid" attempt spends model money and is capped
    # per day; "free" attempts only re-run local work).  Classes: calib_prepare (S9 environment hook), review_infra
    # (S9R review with no verdict), model_error (S5/S6A/S6M/S6C/S8 endpoint server / stream / network / empty),
    # code_launch (S4c / S5G launch never started), code_fetch (S3c code download), code_host (S3b host unavailable).
    # Deterministic failures (spec_invalid, gates, repair_limit, review:drop / human / invalid, item_*_usd_cap,
    # s5g_budget_exhausted) and operator decisions (budget:*, diversity:*, label:*, parked:*) are never retried;
    # fulltext_unavailable and remote_unknown are known but owned by the fetch queue / the remote reconciliation.
    # A class's counter resets when the item reaches another stage; after its attempt budget it parks once with
    # auto_retry_exhausted:<class>: <reason>.
    "retry": {
        "enabled": True,
        "sweep_interval_s": 300,             # Pipeline.run sweeps at most this often; `tbsgen retry` forces a sweep
        "max_paid_per_day": 50,              # attempts that spend model money, per UTC+8 day
        "classes": {                         # per-class overrides, e.g. {model_error = {max_attempts = 2}}
            # "calib_prepare": {"enabled": True, "max_attempts": 3, "backoff": [600, 1800, 7200]},
            # "review_infra": {"max_attempts": 2, "backoff": [1800, 7200, 21600]},
            # "model_error": {"max_attempts": 4, "backoff": [600, 1800, 7200, 21600]},
            # "code_launch": {"max_attempts": 3, "backoff": [600, 1800, 7200]},
            # "code_fetch": {"max_attempts": 2, "backoff": [1800, 7200, 21600]},
            # "code_host": {"max_attempts": 3, "backoff": [600, 3600, 21600]},
        },
    },
    # ---------------------------------------------------------------- code-grounded generation
    # Tasks are built from the paper AND its authors' published code (decision 2026-11-11).  grounded=true:
    # S1 -> S2a (code signal, no download quota) -> S2 -> S3 (full text) -> S3b (own code confirmed on its host)
    # -> S4.  A paper without the authors' code is dropped (no exception route).  Licences are recorded only.
    # See codegate.py for the drop reasons.  grounded=false keeps the paper-only pipeline unchanged.
    "agent": {"remote_launchers": None},  # S4c / S5G launcher classification (same default as calib)
    "code": {
        "grounded": False,
        "prescreen": True,                  # S2a on (needs grounded)
        "openalex_flag": True,              # S2a: one OpenAlex full-text flag call when nothing else signals code
        "fulltext_terms": ["github.com", "zenodo.org", "gitlab"],
        "pwc_path": None,                   # Papers-with-Code archive TSV(.gz) (see retrieval README)
        "github_client": "gh",              # "gh": gh CLI (its own auth) | "rest": anonymous api.github.com
        "proxy": "env",                     # "env": honour HTTPS_PROXY | "none": direct
        "mailto": "jxtse@users.noreply.github.com",
        "jev_own_threshold": 0.5,           # roles.code_owner = "jev": ambiguous links own if P(own) >= this
        # S3c: fetch the authors' code on the build host (third-party code never runs on this machine)
        "fetch": True,
        "host": None,                       # ssh host of the build machine (e.g. the GPU-less build server)
        "remote_root": None,                # build-host directory for repositories (internal; never published)
        "run_tag": None,                    # subdirectory per run (default "run")
        "max_repo_mb": 500,                 # working tree without .git; LFS objects are never fetched
        "fetch_timeout_s": 900,
        # S4c runnability gate + S5G authoring: Claude Code agent jobs (Harbor) on the build host
        "runnability": True,
        "runnability_timeout_s": 3600, "runnability_max_usd": 8.0, "runnability_est_usd": 6.0,
        "authoring": "agent",               # "agent" (S5G) | "single_call" (old S5 + S6A, fallback)
        "authoring_timeout_s": 7200,        # per paper (one S5G job)
        "authoring_max_usd": 20.0,          # Claude Code --max-budget-usd (estimated at list price)
        "authoring_est_usd": 15.0,          # ledger reservation per job, settled with the reported cost
        "authoring_max_jobs": 2,            # S5G jobs per item (S6B back-to-spec / regenerate -> a new job)
        "agent_hints": "",                  # text appended to the agent instructions (build-host notes: mirrors)
        "agent_harbor_root": None,          # local dir with the launcher (default calib.teacher_harbor_root)
        "agent_launcher": None,             # launcher script (default calib.teacher_launcher)
        "agent": None,                      # agent import path (default calib.teacher_agent)
        "agent_environment": None,          # environment import path (default calib.teacher_environment)
        "agent_model": None,                # default calib.teacher_model
        "runnability_model": None,          # S4c only (None = agent_model); e.g. "deepseek-flash"
        "runnability_agent": None,          # S4c agent import path override (None = code.agent / teacher_agent)
        "runnability_launcher": None,       # S4c launcher script override (None = code.agent_launcher)
        "runnability_harbor_root": None,    # S4c harbor_root override (None = code.agent_harbor_root)
        "runnability_allowed_hosts": None,  # S4c extra_allowed_hosts override (None = code.agent_allowed_hosts)
        "runnability_env": {},              # S4c agent env overrides when runnability_model is set (ANTHROPIC_BASE_URL)
        "runnability_effort": None,         # S4c reasoning effort when runnability_model is set (None = agent_effort)
        "runnability_cli_budget": True,     # False: no --max-budget-usd for the S4c model (unknown to Claude Code)
        # S5G on its own model/agent route (e.g. Gemini 4 Neon via agy_oauth:AgyOAuth), same fallback rules
        "authoring_model": None,
        "authoring_agent": None,            # e.g. "agy_oauth:AgyOAuth" for Gemini 4 Neon S5G authoring
        "authoring_launcher": None,         # e.g. "batch-neon.sh"
        "authoring_harbor_root": None,
        "authoring_allowed_hosts": None,    # defaults to calib.neon_agent_allowed_hosts when authoring_agent is agy
        "authoring_binary_path": None,      # optional local agy binary (defaults to calib.neon_binary_path)
        "authoring_env": {},
        "authoring_effort": None,
        "authoring_cli_budget": True,
        "agent_effort": "high",
        "agent_allowed_hosts": None,        # model endpoint host(s) (default calib.teacher_agent_allowed_hosts)
        "install_hosts": ["pypi.org", "files.pythonhosted.org", "github.com", "codeload.github.com",
                          "objects.githubusercontent.com", "raw.githubusercontent.com", "zenodo.org",
                          "cran.r-project.org", "cloud.r-project.org", "bioconductor.org", "deb.debian.org",
                          "security.debian.org", "mirrors.nju.edu.cn", "conda.anaconda.org", "repo.anaconda.com",
                          "pkg.julialang.org", "static.crates.io", "index.crates.io", "gitlab.com"],
        "agent_base_image": "python:3.11-slim",
        "agent_cpus": 4, "agent_memory_mb": 16384,
        "agent_jobs_dir": None,             # default <item>/<stage>/jobs
        # production throttles (None = off): papers whose FIRST S4c / S5G job starts per day (Asia/Shanghai; hardening
        # rounds and re-authoring jobs of a paper already admitted do not count), and running S4c + S5G jobs
        "daily_new_runnability": None,
        "daily_new_authoring": None,
        "max_concurrent_agent_jobs": None,
        "agent_job_caps": {},               # per-stage caps, e.g. {"S4c": 10}: that stage leaves the shared pool
        # failure classification (failclass.py): a job that provably made no model call is charged 0, does not
        # use up the stage infra retries and is retried after infra_backoff_s; the same error signature this
        # many consecutive times parks it as infra_repeat:<signature> instead of retrying forever.
        "infra_backoff_s": 600,
        "no_model_retry_limit": 6,
        "infra_repeat_park": 2,
        "infra_repeat_park_transient": 3,
        # S5G image-author Stop hook (check_spec/deliverables/self_check before the agent exits; max 2 blocks)
        "stop_hook": False,
        # append the context/token hygiene section to the image-author prompt (version cg-v10.1-lessons-context)
        "context_hygiene": False,
        # S5G spec_invalid single-call fallback repair: tries one cheap schema repair before dropping a finished
        # S5G job whose spec.json has minor validation errors (only when a spec model client is configured).
        "spec_repair": False,
        # Stage verified setup and Dockerfile lint for S5G image authors.
        "image_lint_contract": False,
        # Try one Dockerfile lint repair to rescue an S6I item after its S5G re-authoring jobs are exhausted.
        "dockerfile_lint_repair": False,
        # S5G difficulty_design_invalid single-call fallback repair before triggering a full S5G re-author.
        "difficulty_design_repair": False,
        # S6I image build / offline_imports / verifier_floor / lint lightweight in-place Dockerfile repair
        # before discarding a finished S5G job and re-authoring from scratch.
        "dockerfile_build_repair": False,
        # Frontier-grade authoring contract: enforces strong independent mid.py baselines, empirical/multi-source
        # data preference, genuine multi-stage coupling against 8h frontier solvers, and stronger hardening guidance.
        "frontier_authoring": False,
        # Empirical holdout & converged-truth guard: mandates real experimental/observational holdout ground truth
        # (or provably converged analytical/numerical truth invariant under 2x tighter tolerance) so unconverged
        # reference iterates can never penalize better solvers, and promotes cross-stratum blind generalization.
        "empirical_holdout": False,
    },
    "probe": {
        "tbs_tasks_root": None,             # TB-Science task texts (<task>/instruction.md ...); None -> no dedup
        "decontam_cos_max": 0.30,
        "min_method_hits": 2,
        # roles.probe = "jev": screen_jev.S4_QUESTIONS on title + the first max_chars of the full text, decided by
        # screen_jev.combine_s4 (thresholds overridable here).  Uses the screen.jev client settings (url, key, model).
        "jev": {
            "max_chars": 6000,
            "thresholds": {},               # overrides of screen_jev.S4_THRESHOLDS
            "on_unavailable": "rules",      # no key / API down: "rules" (keep the rule verdict) | "park"
        },
    },
    "spec": {
        "allowed_forms": ["ANS", "PROG"],   # MVP; DOMF needs per-format readers; INTERACT banned until isolation (3rd phase)
        "prog_quota_frac": 0.5,             # 待定: max share of PROG among released tasks
        "spec_retries": 1,
        "excerpt_chars": 60000,
        "expert_hours": [2, 6],             # target expert time stated in the S5 prompt
        "max_tokens": 32000,
    },
    "gen": {
        "seeds": [0, 1],
        # Optional extra seeds measured on the reference only in S6A_run so set_thresholds() sees true multi-seed
        # reference noise variance without paying mid/naive runtime on every extra seed (e.g. [2, 3, 4, 5]).
        "ref_extra_seeds": [],
        "gen_timeout": 300, "solve_timeout": 900, "baseline_timeout": 600, "test_timeout": 900,
        "verifier_settle_sec": 1.0,         # local verifier: container stays up this long after test.sh before
                                            # reward.txt is read (a process left by the agent program gets to act)
        "max_public_mb": 50,
        # S6B "mid not separable" -> back to S5 (new spec + all code).  0 since e2e-prod-20261109: back-to-S5 was
        # taken by 5 items and none of them came through (3 dropped not separable again, 2 ref_worse_than_naive),
        # each costing S5 + S6A (~$0.5-1.3).  S6M (rewrite mid.py only) stays the one cheap retry.
        "back_to_spec_max": 0,
        "s6a_max_tokens": 64000,            # S6A emits 5 files + adaptive thinking; 32k truncated in e2e-iter1
        "s6c_max_tokens": 48000,
        "mid_rework_max": 1,                # S6B mid not separable -> S6M rewrites only mid.py (before back to S5)
        # Early stops at S6B (content failures that a rewrite does not fix; spec.s6b_decision).  e2e-prod-20261109:
        # the 9 dropped items spent 63% of the budget, mostly on S6M + back-to-S5 + 2 S8 rounds that never helped.
        # mid fails >= max_mid_fail + mid_far_above criteria on every seed (or every criterion, if >= max_mid_fail+1)
        # and did not crash -> drop at once (mid_far_from_ref).  2: the 3 released tasks had mid failing 3 of 4
        # criteria (max_mid_fail + 1) at their first S6B and S6M turned them into near misses; the dropped ones
        # failed 4/4, 4/6 (after repair).  A crashed mid (non-zero exit: e.g. it imports solution/solve.py, which is
        # not mounted) is a code bug, not a content verdict: it goes to S6M regardless of the count.
        "mid_far_above": 2,
        # reference worse than naive by >= this factor (worst seed; error metrics ref/naive, score metrics
        # naive/ref; skipped when the naive value is at the noise floor) -> the reference implementation is wrong:
        # regenerate S6A once (ref_rewrite_max) instead of S8 patch rounds; still that wrong -> drop.  10: in
        # e2e-prod-20261109 the gross case was 9e11x (p22 relerr) and the mild ones 1.2-9.8x (S8's domain).
        "ref_gross_ratio": 10.0,
        "ref_rewrite_max": 1,
        "prompt_cache": False,
        "continue_calls": 1,                # missing files after a truncated multi-file answer -> 1 continuation
        # Deterministic S6C fast-path: when S5G already authored instruction.md, tests/measure.py, and at least one
        # baselines/exploit_*.py, render tests/test_outputs.py mechanically from thresholds.json instead of calling
        # the teacher model (saves ~60 min + 1 Opus call per item and prevents instruction.md quote drift).
        "deterministic_s6c": False,
    },
    "thresholds": {
        "frac": 0.5,                        # 待定: threshold position between ref and mid (log-midpoint)
        # hidden-set metrics: the relative reference margin S7 demands.  None = the old rule (half of
        # min_ref_margin, also when a run config customises min_ref_margin). Recalibrate when changing this margin.
        "min_ref_margin_hidden": None,
        "min_ref_margin": 0.10,             # reference must clear each threshold by >=10% (relative)
        "loose_margin": 0.50,               # non-separating metrics: threshold = ref worsened by 50%
        "noise_floor_abs": 1e-9,            # two values both below this are floating-point noise: never "separating"
                                            # or "ref worse than naive"; a "<=" metric where ref, mid and naive are all
                                            # below it gets it as threshold.  0 disables (metrics on a tiny scale)
        # when ref_worst == 0 on a non-separating metric whose naive baseline is clearly worse (above noise_floor_abs),
        # give real headroom halfway to naive instead of locking the threshold at 1e-9 floating-point noise
        "zero_ref_naive_headroom": True,
        # near-zero / clamped-floor reference (0 < ref_worst <= near_zero_ref_headroom_max, e.g. measure.py floors
        # relerr at 1e-6) on a non-separating <= non-resource metric whose naive baseline is orders of magnitude worse
        # (>= max(100*ref, 1e-3)): widen from ref*(1+loose_margin) to geometric midpoint toward naive (0 disables).
        "near_zero_ref_headroom_max": 1e-4,
        "resource_loose_margin": 2.0,       # non-separating resource metrics (runtime/memory, spec.is_resource_metric):
                                            # ref x3 -- run-to-run timing noise (e2e-prod-20261109: 0.58 s -> 0.93 s)
        "timing_budget_sec": 300,           # extra verifier seconds for those repeats (added to the task's verifier
                                            # timeout; repeats stop when it is used up)
        "timing_repeats": 3,                # resource metrics: _metrics.run_solution times each hidden set this many
                                            # times and reports the median wall time (tasks with a resource metric
                                            # only; 1 = single run).  Applies to S6A measurement (thresholds), S7
                                            # and the packaged verifier alike.  Non-resource metrics are unchanged
        "speed_deadband": 0.1,              # machine-speed ratio within ±10% of 1 -> 1: same-host noise never
                                            # moves a time threshold.  The ratio itself is clamped to [0.25, 8]
        "max_mid_fail": 2, "min_mid_fail": 1,
        "sig_digits": 2,
    },
    "gates": {
        "naive_fail_min": 2,
        "leak_rtol": 1e-6,
        "l4a_spearman": 0.995,
        "l4b_minutes": 20,                  # cheap-agent inversion (待定, disabled)
        "max_repair_rounds": 2,
        "max_exploit_repair_rounds": 2,     # S8 rounds when exploit_valid is the only blocking gate: only the broken
                                            # baselines/exploit_*.py are rewritten (allowed with locked thresholds)
        "blocking": ["oracle", "hidden_shift", "leak", "isolation", "infeasible", "determinism", "truth_isolation",
                     "threshold_format", "statement_clean", "hidden_parity",
                     "assumptions_stated", "cli_contract", "output_contract", "tdm_verbatim", "readymade",
                     "author_leak", "thresholds_hidden", "statement_no_recipe"],
        "statement_max_words": 700,
        # readymade (prerelease.readymade_check): the task image installs, or the reference / a baseline imports,
        # the paper's own implementation (code_links repo names, method_names of the S5 spec).  Rules only.
        # TDM terms (Elsevier: quotes <= 200 chars; Wiley: no redistribution): longest verbatim overlap between
        # a TDM full text and the public task files (whitespace-normalised).  See tdmgate.py.
        "tdm_verbatim_max_chars": 200,
        "tdm_verbatim_channels": ["elsevier", "wiley"],
        "tdm_verbatim_unknown": False,      # True: a full text of unknown channel is checked too
        # S7/S6A_run throughput: run independent arms/probes concurrently inside one item (1 = sequential default;
        # raise e.g. to 4 on multi-core production hosts) and skip advisory robustness probes on blocking failures.
        "hidden_ref_cache": False,
        "parallel_workers": 1,
        "skip_advisory_on_blocking_fail": False,
    },
    "diversity": {"max_area_share": 0.25, "max_per_template": 2, "min_released": 20, "enforce": False,
                  # official-task quota before S5G authoring (diversity.o70_quota); off unless an inventory is set
                  "o70_inventory": None, "o70_max_hard": 4, "o70_enforce": False,
                  # also check the quota before the S4c runnability job (with o70_enforce)
                  "o70_before_runnability": True},
    "taskimage": {
        "enabled": False, "host": None, "docker_config": None, "builder": None,
        "build_timeout_s": 2400, "build_args": {}, "max_gb": 5, "keep_days": 7, "catalog": None,
        "registry_prefix": None, "infra_retries": 6,
    },
    "sandbox": {
        "cleanup_image": None,
        "backend": "docker",                # "docker" (local) | "ssh" (docker on `host`; code-grounded runs: the
                                            # authors' code runs on the build host only)
        "host": None, "remote_dir": None,   # ssh backend: host and per-call work directory there
        "docker_config": None,              # ssh backend: DOCKER_CONFIG on the host (None = default)
        # True when sandbox.host is the same filesystem as the orchestrator (e.g. loopback tbs-local): bind-mount
        # host paths directly into Docker without per-call rsync roundtrips or a second cleanup container.
        "local_mounts": False,
        "image": "tbsgen-base:py311-sci-v2",
        "cpus": 2, "memory": "4g", "pids": 512,
    },
    # ---------------------------------------------------------------- calibration (S9)
    "calib": {
        "harness": "claude-code", "cc_version": "2.1.280",      # decision 2026-11-05
        "student_model": "glm-5.3",
        # Agent / environment: None -> Harbor's built-in "claude-code" agent and "docker" environment;
        # otherwise an import path "module:Class" for a custom Harbor agent / environment.
        "student_agent": None,
        "teacher_model": "claude-opus-5-5",
        "teacher_agent": None,
        # Gemini 4 Neon (Antigravity CLI via AgyOAuth) frontier verifier settings (used by calib.policy = "frontier")
        "neon_model": "google/gemini-4-neon-xhigh",
        "neon_agent": "agy_oauth:AgyOAuth",
        "neon_effort": None,                # None = let model name (e.g. gemini-4-neon-xhigh) control effort
        "neon_binary_path": None,           # optional local agy binary uploaded into the container by AgyOAuth
        "neon_launcher": None,
        "neon_harbor_root": None,
        "neon_environment": None,
        "neon_agent_allowed_hosts": [
            "daily-cloudcode-pa.googleapis.com",
            "cloudcode-pa.googleapis.com",
            "oauth2.googleapis.com",
            "www.googleapis.com",
        ],
        "neon_prepared_tasks_dir": None,
        "neon_available": True,
        # Claude Code --effort of the S9 agents.  2026-12-05 Richard: Opus (teacher, and S9R review via
        # review.effort) runs at "high" (was hard-coded "max"); the DeepSeek student stays at "max" so student
        # labels keep their meaning.
        "student_effort": "max",
        "teacher_effort": "high",
        "environment": None,
        # Launchers: scripts under harbor_root called as `./<launcher> run <job-config.json>`.  Unset -> the
        # manual launch uses Harbor directly, and allow_submit=true refuses to launch.
        "harbor_root": HARBOR_ROOT,
        "jobs_dir": str(REPO_ROOT / "gen" / "state" / "harbor-jobs"),
        "remote_launchers": None,           # explicit script basenames, default: all wrappers except harbor
        "student_launcher": None,
        "teacher_launcher": None,
        "allow_submit": False,              # must be flipped explicitly; True = reserve in ledger + tmux launch
        "est_usd_per_run": 20.0,            # ledger reservation per Harbor run; settled with the job's cost_usd
        "teacher_available": True,          # False: GLM#1 fail -> parked:teacher_unavailable (no teacher run)
        "prepared_tasks_dir": None,         # sandbox-prepared task copies (docker_image set), one dir per item
        # Environment-preparation hook: shell command (bash, cwd = prepare_cwd or harbor_root) that turns an item's
        # pkg/ into the run-ready copy <prepared_tasks_dir>/<item_id> (e.g. build an image, register a sandbox
        # template, write task.toml).  Placeholders {item_id} {pkg} {out} {who} (shell-quoted); env TBSGEN_ITEM_ID,
        # TBSGEN_PKG, TBSGEN_PREPARED_DIR, TBSGEN_WHO.  Run by S9 before writing a job config (needs
        # prepared_tasks_dir) and by `tbsgen calib prepare`.  None = prepare outside tbsgen.
        "prepare_command": None,
        "prepare_cwd": None,
        "prepare_timeout_s": 3600,
        # Teacher-only overrides (None = use the shared key above): a teacher routed through another endpoint /
        # launcher host needs its own environment, allowed model hosts, launcher root and prepared copies.
        "teacher_environment": None,
        "teacher_agent_allowed_hosts": None,
        "teacher_harbor_root": None,
        "teacher_prepared_tasks_dir": None,
        # A failed student run that timed out without writing its deliverable (result_type timeout_no_output):
        # "fail" counts it like any fail (default, unchanged labels); "retry" reruns the student instead (up to
        # timeout_no_output_retries times, then it counts as a fail); "park" parks the item for a human.
        "timeout_no_output": "fail",
        "timeout_no_output_retries": 1,
        "watch_interval_s": 120,            # `tbsgen calib watch` poll interval
        # At most this many Harbor jobs (S9 calibration + S9R review, all items of the run) running at once; a new
        # job waits (status waiting, "queued: slots full") and is stepped again by the next run / calib watch.
        # None = no limit.
        "max_concurrent_jobs": None,
        "max_concurrent_jobs_by_who": {},
        # Hosts the agent may reach while it works when the task's agent phase is an allowlist
        # (package.network.mode = "agent-allowlist"): the model endpoint(s).  Written to the job config as
        # agents[].extra_allowed_hosts (= harbor run --allow-agent-host).  Empty with an allowlisted task: S9 does
        # not submit (the agent could not reach its model).
        "agent_allowed_hosts": [],
        "glm_runs_on_first_fail": 1,        # first GLM fail -> teacher (no 2nd GLM run)
        "teacher_runs_max": 2,
        # decisive student runs a version built by a hardening / S9b round needs before the teacher branch can
        # label it hard (its first failure may come from a defect the re-authoring introduced); 1 = the old rule
        "hardened_min_student_runs": 2,
        "quick_pass_minutes": None,         # 待定: 1st-pass shortcut to "easy" (e.g. 30); None=off
        # decisive student runs of a version whose first student run passed (difficulty.harden off, or no hardening
        # round left): a failure among them labels it "unstable" (kept; the library tiers it medium), all passing
        # -> "easy".  2 = the original GLM 1/2 rule; 3 = GLM#2 and GLM#3 (a 2/3 task is medium, not easy)
        "student_runs_on_first_pass": 2,
        "keep_labels": ["hard", "unstable"],  # decision 2026-11-05: GLM 1/2, or GLM 0 + teacher pass (sequential
                                            # policy; calib.policy ds4 has its own keep set, calib.keep_labels)
        # Label rule: "sequential" (above: GLM#1, then teacher or more GLM runs) or "ds4" (Richard 2026-12-10):
        # ds4_student_runs student runs at once; all pass -> easy; >= ds4_medium_min pass -> ds4_teacher_runs teacher
        # runs (recorded) -> medium; fewer -> teacher runs -> any pass hard, none frontier (calib.ds4_plan).
        # "ds4" keeps hard / medium / frontier whatever keep_labels says, ignores difficulty.harden and
        # calib.variant_depth (no hardening / S9b round: an easy item is dropped), and one launch wave is one infra
        # attempt (calib.ds4_infra_park).
        "policy": "sequential",
        "ds4_student_runs": 4,
        "ds4_student_batch_size": None,     # None = launch all ds4_student_runs at once; e.g. 2 = staged 2+2 waves
        "ds4_teacher_runs": 2,
        "ds4_medium_min": 2,
        # Cost-saving ds4 toggles (conservative defaults preserve legacy tests; in prod set false / true):
        #   ds4_teacher_on_medium=False skips Opus teacher runs when ds_pass >= ds4_medium_min (label is already medium)
        #   ds4_teacher_early_stop=True launches teacher runs 1 at a time on hard/frontier and stops on first pass
        #   ds4_keep_medium=False drops medium items (skipping teacher runs, S9R and S10) so only hard/frontier advance
        #   ds4_student_early_stop=True (requires ds4_keep_medium=False) settles as medium and stops remaining student
        #     runs as soon as ds_pass >= ds4_medium_min
        #   ds4_drop_teacher_all_pass=True labels 0-1/4 student items where the teacher solved every run (e.g. 2/2) as
        #     "teacher_easy" (dropped, skipping S9R/S10); cannot combine with ds4_teacher_early_stop
        "ds4_teacher_on_medium": True,
        "ds4_teacher_early_stop": False,
        "ds4_keep_medium": True,
        "ds4_student_early_stop": False,
        "ds4_drop_teacher_all_pass": False,
        # Skip re-running 4x student on an item that already got label:easy and had no S5G/S8/hardening change since
        "ds4_skip_prior_easy": False,
        # Frontier policy (calib.policy = "frontier"): direct Gemini 4 Neon + Claude Opus 5.5 acceptance without
        # DeepSeek pre-screen.  Each configured stage in frontier_order ("neon", "teacher" / alias "opus") must stay
        # <= 50% pass rate (pass <= target // 2).  For n=4 with frontier_expand_on_three=true, 3/4 expands to
        # frontier_expand_runs (8, requiring <= 4/8).  Set frontier_neon_runs=1 for V3-style 1-trial fast-screen.
        "frontier_order": ["neon", "teacher"],
        "frontier_neon_runs": 1,
        "frontier_opus_runs": 4,
        "frontier_neon_batch_size": None,
        "frontier_opus_batch_size": None,
        "frontier_expand_on_three": True,
        "frontier_expand_runs": 8,
        "frontier_early_stop": True,
        # When True (and difficulty.harden=true with rounds left), a frontier item labelled neon_easy or opus_easy
        # enters a hardening round (S5G with previous_version + passing solver feedback) instead of dropping at once.
        "frontier_harden_easy": False,
        # GLM 0 + every teacher run a real (non-infra, non-timeout) fail -> "frontier": released on its own channel
        # only after S9R confirms the task (reference reward 1, consistent / complete statement, no shortcut, genuine
        # difficulty; review.frontier_*).  False: the old parked:teacher_failed.
        "frontier": True,
        "infra_retries": 2,                 # API quota / sandbox errors do not count as attempts
        # failure classification (failclass.py), same rule as [code]: these many consecutive runs with the same
        # error signature park the item (parked:infra_repeat:<signature>) instead of retrying; a run proven to
        # have made no model call is retried after infra_backoff_s and is not counted in the infra streak.
        "infra_repeat_park": 2,
        "infra_repeat_park_transient": 3,
        "infra_backoff_s": 600,
        # A remote_unknown job is auto-resolved only after its launcher exit status has been on disk this long
        # (the final sync may still be delivering files right after the launcher returns). 0 = resolve at once.
        "stale_remote_grace_s": 300,
        # A job the model relay refused at its preflight (launcher log "relay preflight http=<non-200>", exit 3, no
        # Harbor job) ran nothing: S4c / S5G / S9 / S9R wait this long and launch again, without using up
        # infra_retries / code infra retries / review.infra_retries (calib.relay_preflight_refused).
        "launch_grace_s": 60,  # grace period for legacy launches without permits
        "preflight_retry_s": 600,
        "variant_depth": 0,                 # S9b: per-item S9b variant rounds (a task the student labels easy is
                                            # re-authored harder, then re-calibrated); 0 = off
        "variant_max_attempts": 4,          # all S9b variant starts of one item incl. infra-reverted ones (no loop)
    },
    # ---------------------------------------------------------------- task review (S9R, after S9, before S10)
    # difficulty targeting of code-grounded tasks (difficulty.py): S5G targets the calibration student's weak points
    # listed in an internal weakness profile, and a task the student solves on its first S9 attempt goes back to
    # S5G for a hardening round
    "difficulty": {
        "profile_path": None,               # internal markdown profile ("## <ID> <title>" entries); None = off
        "profile_id": None,                 # default: front matter profile_id, else the file stem
        "design_gate": "block",             # S7 check of _spec/difficulty_design.json: block | warn | off
        "harden": True,                     # hardening loop on (code-grounded items only)
        "harden_max_rounds": 2,             # per item; then S9 calibrates under the original rule.  A round
                                            # reverted for infrastructure (agent died without deliverables,
                                            # launcher / relay failure, model network errors) is not counted
        "harden_max_attempts": 4,           # all hardening starts of one item incl. infra-reverted ones (no loop)
        "harden_authoring_timeout_s": None, # extra S5G time per round (None = code.authoring_timeout_s)
        "harden_authoring_max_usd": None,   # extra S5G spend per round (None = code.authoring_max_usd)
        "harden_exclude": [],               # item ids never hardened
    },
    "prereview": {"mode": "off", "allowed_contexts": ["base", "review_revision"]},
    # provider concurrency pools: `[concurrency]` in the run's TOML replaces the older caps
    # (code.max_concurrent_agent_jobs / code.agent_job_caps and calib.max_concurrent_jobs /
    # calib.max_concurrent_jobs_by_who) with one cap per model route shared by every stage and worker process.
    # Left unset here (None) so a run that does not set it keeps the older behaviour exactly; the documented
    # defaults are pools.TEMPLATE / the README "Concurrency" section:
    #     [concurrency.pools.opus]
    #     cap = 4
    #     reserve = { teacher = 1, review = 1 }
    #     [concurrency.pools.deepseek]
    #     cap = 0                                # 0 = unlimited
    #     [concurrency.routes]
    #     S4c = "deepseek"; S5G = "opus"; "S9:glm" = "deepseek"; "S9:teacher" = "opus"; S9R = "opus"
    "concurrency": None,
    "review": {
        "preflight_usd": 0.01,  # reserved per capped launch and booked alongside reported agent spend
        # A Claude Code agent (fresh context, inside the task's own image, model endpoint only) audits every task
        # S9 would keep (calib.keep_labels; under ds4 hard / medium / frontier) and, as a diagnosis, the labels in
        # review_parked.  Verdicts pass /
        # revise / drop (the verdict is derived from the blocking issues' fix_kinds: any fundamental -> drop, only
        # local ones -> revise, none -> pass); there is no human exit.  pass -> S10; revise -> S8 review revision
        # (thresholds locked) -> S6A_run..PKG -> S9 -> S9R again, up to max_revisions, then drop; drop -> dropped.
        # An invalid verdict (malformed / unbound / blocking issue without a fix_kind) re-runs the review within
        # the round, up to infra_retries, then drops.  allow_human=True (off by default) restores the old
        # operator park at every one of those exits.  A scoring-only revision re-scores the kept calibration with
        # the new grader (calib/deliverables/<job>/) instead of archiving it.
        "enabled": True,
        "model": None,                      # None = calib.teacher_model (Opus)
        "release_models": None,             # None accepts the model recorded when the review was prepared
        "agent": None,                      # None = calib.teacher_agent
        "environment": None,                # None = the teacher's (calib.teacher_environment or environment)
        "agent_allowed_hosts": None,        # None = the teacher's
        "harbor_root": None,                # None = the teacher's launcher root
        "launcher": None,                   # None = calib.teacher_launcher
        "jobs_dir": None,                   # None = calib.jobs_dir
        "est_usd_per_run": None,            # ledger reservation (stage S9R); None = calib.est_usd_per_run
        "effort": None,                     # Claude Code --effort of the review agent; None = calib.teacher_effort
        "timeout_sec": 3600,                # agent timeout of the review task
        "max_revisions": 3,                 # review revisions per item; after the limit -> drop
        "allow_human": False,               # explicit opt-in: park for an operator instead of dropping
        # a revision (or regate) that changed only the grader (tests/test_outputs.py, tests/measure.py; statement,
        # data and thresholds untouched) re-scores the kept calibration's saved deliverables
        # (items/<id>/calib/deliverables/<job>/, `tbsgen review deliverable`) with the new grader: all outcomes
        # unchanged -> the label stands and S9R reviews again; a changed outcome or a run that cannot be re-scored
        # -> the calibration is archived and redone.  False: always recalibrate.
        "rescore_scoring_only": True,
        "review_parked": ["parked:teacher_failed"],   # also reviewed (diagnosis only; never released by S9R)
        "infra_retries": 2,                 # review runs without a usable verdict (infra + invalid) before drop
        "trace_digest_kb": 150,             # per calibration run, in the review bundle
        # True: keep full trace_digest.md once per distinct passing student digest and a concise pointer for duplicate
        # passing student runs (all failing student runs, all teacher runs, and all runs.json / verifier files stay full).
        "dedup_pass_student_traces": False,
        # `tbsgen review summary` anomaly alerts: drop rate over this (and other structural warnings)
        "summary_alerts": {"drop_rate": 0.5},
    },
    "package": {
        "dockerfile_mode": "selfcontained",  # "selfcontained" (pip in Dockerfile, portable) | "local_base"
        # Layout of pkg/: "tbsgen" (this pipeline's own layout; Harbor accepts it as is) or "official" (the
        # released Terminal-Bench-Science layout: separate verifier image, canary in every code file, official
        # task.toml metadata, README, answer material under authoring/; see official.py).  The official layout is
        # written directly, so no second format conversion is needed downstream.
        "layout": "pipeline",
        # package.layout = "official" only: overrides of official.DEFAULTS (canary GUID, author block, closing
        # sentence, resources, taxonomy by item id or "<domain>/<field>", ...).
        "official": {},
        "agent_hours": 2,
        # packaged task resources ([environment] of task.toml; the verifier time note states task_cpus).  The
        # training library standard (Richard 2026-12-08): agent_hours 8, task_cpus 4, task_memory_mb 8192.
        "task_cpus": 2,
        "task_memory_mb": 4096,
        # True: the statement carries no agent time budget (S6C is not given one; PKG removes a leftover line)
        "no_time_budget": False,
        "verifier_timeout": 900,
        "autofix_verifier_timeout": True,
        "max_verifier_timeout_s": 7200,
        # verifier seconds kept for everything but the agent program's scored runs (image start, pytest, speed
        # benchmark, metric computation).  The scored runs of one verifier session get at most
        # min(verifier_timeout, gen.test_timeout) - verifier_overhead_sec in total (_metrics.SCORED_BUDGET_SEC),
        # whatever timeout tests/measure.py passes; the timed repeats get thresholds.timing_budget_sec on top, which
        # is added to the task's verifier timeout.  PKG checks scored + repeats + overhead <= the verifier timeout.
        "verifier_overhead_sec": 120,
        # Network of the packaged task (prerelease.py).  "agent-allowlist": no internet while the agent works
        # except `agent_hosts` + the model endpoint added per run (calib.agent_allowed_hosts / --allow-agent-host);
        # agent setup runs before that with network (installs the agent CLI); the verifier is offline.
        # "no-network": offline throughout (oracle-only checks).  "public": old behaviour, comparison runs only.
        # disable_index: also strip pip/uv/conda indexes from the image (off: agent setups that pip-install their
        # own runtime would break; the allowlist already blocks package downloads).
        "network": {"mode": "agent-allowlist", "agent_hosts": [], "disable_index": False},
    },
}


def _merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def review_agent_supports_budget(import_path, harness):
    if import_path:
        return import_path == "s9t_agent:ClaudeCodeS9Teacher"
    return harness == "claude-code"


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    settings = {}
    if path is not None:
        p = Path(path)
        settings = tomllib.loads(p.read_text())
        cfg = _merge(cfg, settings)
        cfg["config_path"] = str(p.resolve())
    if overrides:
        cfg = _merge(cfg, overrides)
    # [concurrency] is documented in DEFAULTS but is only *in force* when the run's TOML (or an override) sets it:
    # without it the older per-module caps keep working exactly as before (pools.enabled()).
    if "concurrency" not in (settings or {}) and "concurrency" not in (overrides or {}):
        cfg.pop("concurrency", None)
    if (cfg["taskimage"]["enabled"] and "max_public_mb" not in settings.get("gen", {})
            and "max_public_mb" not in (overrides or {}).get("gen", {})):
        cfg["gen"]["max_public_mb"] = 500
    if remote := cfg.get("fetch", {}).get("remote"):
        cfg["fulltext"]["remote"] = _merge(cfg["fulltext"]["remote"], remote)
    release_models = cfg["review"].get("release_models")
    if release_models is not None and (not isinstance(release_models, list)
                                       or not all(isinstance(m, str) and m for m in release_models)):
        raise ValueError("review.release_models must be a list of model names")
    if "hosts" in cfg["fulltext"]["remote"]:
        raise ValueError("fetch.remote.hosts is unsupported: configure a single remote host with remote.host")
    calib = cfg["calib"]
    if cfg["budget"].get("item_review_usd_cap") is not None:
        from math import isfinite
        cap = float(cfg["budget"]["item_review_usd_cap"])
        preflight = float(cfg["review"].get("preflight_usd", 0.01))
        if not isfinite(preflight) or preflight < 0:
            raise ValueError("review.preflight_usd must be finite and nonnegative")
        if not isfinite(cap) or cap < 0:
            raise ValueError("item_review_usd_cap must be a finite nonnegative number")
        if "S9R" not in (cfg["budget"].get("item_review_usd_cap_stages") or ["S9R"]):
            raise ValueError("item_review_usd_cap_stages must include S9R when the review cap is set")
        agent = cfg["review"].get("agent") or calib.get("teacher_agent")
        if not review_agent_supports_budget(agent, calib["harness"]):
            raise ValueError("item_review_usd_cap requires a review agent that supports --max-budget-usd")
        estimate = cfg["review"].get("est_usd_per_run")
        estimate = float(calib["est_usd_per_run"] if estimate is None else estimate)
        if not isfinite(estimate) or estimate <= 0:
            raise ValueError("item_review_usd_cap requires a positive review estimate")
    for key in ("ds4_student_runs", "ds4_teacher_runs", "ds4_medium_min"):
        if type(calib[key]) is not int or calib[key] < 1:
            raise ValueError(f"calib.{key} must be a positive integer")
    if calib.get("ds4_student_batch_size") is not None:
        bs = calib["ds4_student_batch_size"]
        if type(bs) is not int or bs < 1:
            raise ValueError("calib.ds4_student_batch_size must be a positive integer or None")
    if calib["ds4_medium_min"] > calib["ds4_student_runs"]:
        raise ValueError("calib.ds4_medium_min exceeds ds4_student_runs")
    for key in ("ds4_keep_medium", "ds4_student_early_stop", "ds4_drop_teacher_all_pass"):
        if type(calib[key]) is not bool:
            raise ValueError(f"calib.{key} must be a boolean")
    if calib["ds4_student_early_stop"] and calib["ds4_keep_medium"]:
        raise ValueError("calib.ds4_student_early_stop requires calib.ds4_keep_medium = false")
    if calib["ds4_drop_teacher_all_pass"] and calib["ds4_teacher_early_stop"]:
        raise ValueError("calib.ds4_drop_teacher_all_pass cannot be combined with calib.ds4_teacher_early_stop")
    if calib["ds4_drop_teacher_all_pass"] and calib["ds4_teacher_runs"] < 2:
        raise ValueError("calib.ds4_drop_teacher_all_pass requires calib.ds4_teacher_runs >= 2")
    if calib.get("policy") not in ("sequential", "ds4", "frontier"):
        raise ValueError(f"calib.policy must be one of ('sequential', 'ds4', 'frontier'), got {calib.get('policy')!r}")
    for key in ("frontier_neon_runs", "frontier_opus_runs"):
        if type(calib[key]) is not int or calib[key] < 0:
            raise ValueError(f"calib.{key} must be a non-negative integer")
    for key in ("frontier_neon_batch_size", "frontier_opus_batch_size"):
        bs = calib.get(key)
        if bs is not None and (type(bs) is not int or bs < 1):
            raise ValueError(f"calib.{key} must be a positive integer or None")
    for key in ("frontier_expand_on_three", "frontier_early_stop", "frontier_harden_easy", "neon_available"):
        if type(calib[key]) is not bool:
            raise ValueError(f"calib.{key} must be a boolean")
    for key in ("frontier_authoring", "empirical_holdout"):
        if type(cfg["code"].get(key, False)) is not bool:
            raise ValueError(f"code.{key} must be a boolean")
    nz_max = cfg["thresholds"].get("near_zero_ref_headroom_max", 0.0)
    if isinstance(nz_max, bool) or not isinstance(nz_max, (int, float)) or nz_max < 0:
        raise ValueError("thresholds.near_zero_ref_headroom_max must be a non-negative number")
    extra_seeds = cfg["gen"].get("ref_extra_seeds")
    if not isinstance(extra_seeds, list) or any(type(s) is not int for s in extra_seeds):
        raise ValueError("gen.ref_extra_seeds must be a list of integers")
    exp_n = calib["frontier_expand_runs"]
    if type(exp_n) is not int or exp_n < 6 or exp_n % 2 != 0:
        raise ValueError("calib.frontier_expand_runs must be an even integer >= 6")
    order = calib.get("frontier_order")
    if not isinstance(order, list) or not order:
        raise ValueError("calib.frontier_order must be a non-empty list of roles ('neon', 'teacher'/'opus')")
    norm_order = []
    for item in order:
        if not isinstance(item, str) or item not in ("neon", "teacher", "opus"):
            raise ValueError(f"calib.frontier_order contains unknown role {item!r}")
        canon = "teacher" if item == "opus" else item
        if canon in norm_order:
            raise ValueError(f"calib.frontier_order contains duplicate role {item!r}")
        norm_order.append(canon)
    if calib.get("policy") == "frontier":
        run_map = {"neon": calib["frontier_neon_runs"], "teacher": calib["frontier_opus_runs"]}
        if not any(run_map[r] > 0 for r in norm_order):
            raise ValueError("calib.policy = 'frontier' requires at least one role in frontier_order with runs > 0")
    from . import pools
    if cfg["package"]["layout"] not in ("pipeline", "official"):
        raise ValueError("package.layout must be pipeline or official")
    concurrency = pools.config(cfg)
    if concurrency:
        for route, pool in concurrency["routes"].items():
            if not isinstance(pool, str) or pool not in concurrency["pools"]:
                raise ValueError(f"concurrency route {route} names unknown pool {pool!r}")
        if (calib.get("policy") == "frontier"
                and "neon" in norm_order and calib["frontier_neon_runs"] > 0
                and pools.pool_of(cfg, "S9:neon") is None):
            raise ValueError(
                "calib.policy = 'frontier' with active neon stage requires an explicit [concurrency.routes] "
                "mapping for 'S9:neon' (or 'S9'/'default') when [concurrency] is enabled"
            )
    validate_package_limits(cfg)
    return cfg


def validate_package_limits(cfg: dict) -> None:
    """package.task_cpus / task_memory_mb are packaged into every task.toml and compared with the runs' recorded
    limits: a zero / negative value would make every package mismatch its runs."""
    pk = cfg.get("package") or {}
    try:
        cpus = int(pk.get("task_cpus"))
    except (TypeError, ValueError):
        raise ValueError(f"package.task_cpus must be an integer >= 1, got {pk.get('task_cpus')!r}") from None
    try:
        mem = int(pk.get("task_memory_mb"))
    except (TypeError, ValueError):
        raise ValueError(f"package.task_memory_mb must be an integer > 0, got {pk.get('task_memory_mb')!r}") from None
    if cpus < 1:
        raise ValueError(f"package.task_cpus must be an integer >= 1, got {cpus}")
    if mem <= 0:
        raise ValueError(f"package.task_memory_mb must be an integer > 0, got {mem}")


def resolve_role(cfg: dict, role: str) -> str | None:
    """role -> model alias: 'rules' / None / 'fake:*' / 'jev' / 'teacher' / another models.<name> client table."""
    v = cfg["models"]["roles"].get(role, "rules")
    if v == "cheap":
        v = cfg["models"]["cheap"]
    return v
