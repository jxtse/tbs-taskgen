#!/bin/bash
# Reference build-host Harbor launcher for Claude Code (Opus) teacher / review jobs with per-job
# isolated BUILDX_CONFIG, TMPDIR, HOME, and bounded GOMAXPROCS=2.  Prevents 900s Docker buildx
# lock contention when many containers build concurrently on a shared host.
#
# Required env overrides (or edit defaults below for your run directory):
#   TBSGEN_HARBOR_DIR  — shared harbor venv/pylib dir (default: /mnt/ecs-tb4/tbs/harbor)
#   TBSGEN_RUN_HARBOR  — per-run harbor dir (default: dirname of this script)
#   TBSGEN_CODE_ROOT   — per-run author repo root for .tbsgen-remote-repo injection (optional)
#   TBSGEN_INJECT_SH   — path to inject-author-repo.sh (default: alongside this script)
set -uo pipefail
[ "${1:-}" = run ] || { echo "usage: $0 run <job-config.json>" >&2; exit 2; }
CFG=$2
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
H="${TBSGEN_HARBOR_DIR:-/mnt/ecs-tb4/tbs/harbor}"
S="${TBSGEN_RUN_HARBOR:-$SCRIPT_DIR}"
INJECT_SH="${TBSGEN_INJECT_SH:-$SCRIPT_DIR/inject-author-repo.sh}"
NAME=$(basename "$CFG" .json)
JOB_TMP="$S/tmp/$NAME"
JOB_BUILDX="$JOB_TMP/buildx"
mkdir -p "$S/logs" "$S/jobs" "$JOB_TMP" "$JOB_BUILDX"
cp -r "${DOCKER_CONFIG:-/mnt/ecs-tb4/tbs/docker/config}/buildx/instances" "$JOB_BUILDX/instances" 2>/dev/null || true
log() { echo "$(date -Iseconds) $*"; }
PY="$H/venv-teacher/bin/python"

read -r RELAY MODEL < <("$PY" -c 'import json,sys
a=json.load(open(sys.argv[1]))["agents"][0]
print((a.get("env") or {}).get("ANTHROPIC_BASE_URL") or "http://10.213.13.1:13001", a.get("model_name") or "claude-opus-5-5")' "$CFG") || { RELAY=http://10.213.13.1:13001; MODEL=claude-opus-5-5; }
log "$NAME: model $MODEL via $RELAY"

code=000
for try in 1 2 3 4 5 6; do
  code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' "$RELAY/v1/messages" \
    -H 'Content-Type: application/json' -H 'anthropic-version: 2023-06-01' -H 'x-api-key: placeholder' \
    --data-binary "{\"model\":\"$MODEL\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}")
  [ "$code" = 200 ] && break
  log "relay preflight try $try http=$code; retry in 20 s"
  sleep 20
done
log "relay preflight http=$code"
[ "$code" = 200 ] || { log "relay refused: not starting the job"; log "$NAME: harbor exit 3"; exit 3; }

TASK=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["tasks"][0]["path"])' "$CFG") || exit 4
if [ -f "$TASK/environment/work/.tbsgen-remote-repo" ]; then
  CODE_ROOT="${TBSGEN_CODE_ROOT:-$(dirname "$S")/code}"
  bash "$INJECT_SH" "$TASK" "$CODE_ROOT" || { log "authors' repo injection refused"; exit 4; }
  log "$NAME: authors' repo injected from $CODE_ROOT"
fi

H20_BUILDER=tbs
if grep -qiE '^[[:space:]]*FROM[[:space:]]+(--[^ ]+[[:space:]]+)*tbsgen-task:' "$TASK/environment/Dockerfile" 2>/dev/null; then
  H20_BUILDER=default
fi
log "$NAME: buildx builder $H20_BUILDER (isolated BUILDX_CONFIG=$JOB_BUILDX)"
cd "$S" || exit 4
log "$NAME: harbor start"
env -i \
  PYTHONPATH="$H/pylib" \
  PATH="/mnt/ecs-tb4/tbs/runs/tbs-prod/hermes-runtime/bin:/mnt/ecs-tb4/tbs/tools/bin:/usr/local/bin:/usr/bin:/bin" \
  HOME="$JOB_TMP" \
  USER="$(id -un)" \
  TMPDIR="$JOB_TMP" \
  GOMAXPROCS="2" \
  PYTHONDONTWRITEBYTECODE="1" \
  LANG=en_US.UTF-8 \
  DOCKER_HOST="${DOCKER_HOST:-unix:///run/tbs-docker.sock}" \
  DOCKER_CONFIG="${DOCKER_CONFIG:-/mnt/ecs-tb4/tbs/docker/config}" \
  BUILDX_BUILDER="$H20_BUILDER" \
  BUILDX_CONFIG="$JOB_BUILDX" \
  HARBOR_TELEMETRY="0" \
  ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-placeholder-h20-relay}" \
  ANTHROPIC_BASE_URL="$RELAY" \
  "$H/venv-teacher/bin/harbor" run --config "$CFG" --yes < /dev/null
rc=$?
log "$NAME: harbor exit $rc"
exit $rc
