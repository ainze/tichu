#!/usr/bin/env bash
# Runs ON THE VM, piped over ssh by scripts/deploy.py — never run it locally.
#
#   bash -s -- <TAG_KEY> <SERVICE> <IMAGE> <TAG> <REGISTRY> <REGION>
#
# Points the tichu-inference compose service at a new image tag and waits for
# it to answer /health. The service lives in the SAME compose project as usolan
# (~/usolan/docker-compose.yml); its tag lives in ~/usolan/.env under TAG_KEY
# (TICHU_INFERENCE_TAG), which the compose file interpolates — see
# docs/deploy.md → One-time setup.
#
# Lines starting with `@@` are markers deploy.py parses; everything else is
# passed through to your terminal.
set -euo pipefail

TAG_KEY="$1"
SERVICE="$2"
IMAGE="$3"
TAG="$4"
REGISTRY="$5"
REGION="$6"
REF="${REGISTRY}/${IMAGE}:${TAG}"

cd ~/usolan

if docker compose version >/dev/null 2>&1; then
  DC=(docker compose)
elif command -v docker-compose >/dev/null 2>&1; then
  DC=(docker-compose)
else
  echo "Neither 'docker compose' nor 'docker-compose' is available on the VM." >&2
  exit 2
fi

# Refuse before touching anything if the one-time .env setup hasn't been done.
if [ ! -f .env ] || ! grep -qE "^${TAG_KEY}=" .env; then
  echo "@@MISSING_KEY"
  exit 3
fi
# …and if the compose file still hardcodes the image: the .env edit would then
# change nothing and the "deploy" would silently keep the old model.
if ! grep -qF "\${${TAG_KEY}}" docker-compose.yml; then
  echo "@@NOT_INTERPOLATED"
  exit 3
fi
OLD_TAG="$(grep -E "^${TAG_KEY}=" .env | tail -n1 | cut -d= -f2-)"
echo "@@PREVIOUS_TAG=${OLD_TAG}"

# The /health JSON carries featurizer_version / requires_v7 / requires_v8 —
# the client contract the Nuxt backend must speak. Show it before and after.
# `</dev/null` is load-bearing: this script arrives on stdin (`bash -s`), and
# `docker compose exec` reads stdin, so without it the first health() call
# swallowed the rest of the script and bash exited 0 having changed nothing.
# The Rust image has only its own binary; images from before ADR-0049 have Python.
health() {
  "${DC[@]}" exec -T "$SERVICE" /tichu-service health 2>/dev/null </dev/null && return
  "${DC[@]}" exec -T "$SERVICE" python -c \
    "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).read().decode())" \
    2>/dev/null </dev/null
}
echo "==> Current ${SERVICE} /health: $(health || echo '(not answering)')"

echo "==> Logging the VM in to ECR"
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY" >/dev/null

# Pull by full reference BEFORE editing .env: a typo'd or missing tag fails here
# and leaves the running config untouched.
echo "==> Pulling ${REF}"
docker pull "$REF"

echo "==> ${TAG_KEY}: ${OLD_TAG} -> ${TAG}"
cp .env .env.bak
sed -i "s|^${TAG_KEY}=.*|${TAG_KEY}=${TAG}|" .env

# Double-check the compose file now resolves the service to the new image.
RESOLVED="$("${DC[@]}" config --format json 2>/dev/null \
  | python3 -c "import json,sys; print(json.load(sys.stdin)['services']['$SERVICE']['image'])" 2>/dev/null || true)"
if [ -n "$RESOLVED" ] && [ "$RESOLVED" != "$REF" ]; then
  echo "Compose resolves ${SERVICE} to '${RESOLVED}', not '${REF}'. Restoring .env." >&2
  cp .env.bak .env
  exit 5
fi

echo "==> Restarting ${SERVICE} only"
"${DC[@]}" up -d --no-deps "$SERVICE" </dev/null

echo "==> Waiting for ${SERVICE} /health (up to 90s)"
for _ in $(seq 1 45); do
  if BODY="$(health)" && printf '%s' "$BODY" | grep -q '"ok"'; then
    RUNNING="$(docker inspect -f '{{.Config.Image}}' "$("${DC[@]}" ps -q "$SERVICE")" 2>/dev/null || true)"
    if [ -n "$RUNNING" ] && [ "$RUNNING" != "$REF" ]; then
      echo "${SERVICE} is healthy but runs '${RUNNING}', not '${REF}'." >&2
      exit 6
    fi
    echo "==> ${SERVICE} is healthy: ${BODY}"
    echo "==> Logs of the new container (last 50 lines):"
    "${DC[@]}" logs --no-log-prefix --tail 50 "$SERVICE" 2>&1 || true
    echo "==> end of ${SERVICE} logs"
    echo "@@HEALTHY"
    exit 0
  fi
  sleep 2
done

echo "==> ${SERVICE} did not become healthy. Last 50 log lines:" >&2
"${DC[@]}" logs --tail 50 "$SERVICE" >&2 || true
exit 4
