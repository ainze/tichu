#!/usr/bin/env bash
# Runs ON THE HOME SERVER (Unraid), piped over ssh by scripts/deploy.py — never
# run it locally. deploy.py puts one line in front of this script on stdin:
#
#   ECR_PASSWORD='<token from aws ecr get-login-password>'
#
# then calls it as
#
#   bash -s -- <NAME> <SIDECAR> <REF> <REGISTRY> <ENV_FILE>
#
# The bot container NAME runs inside the network of the WireGuard container
# SIDECAR (docs/deploy.md → Home server), so it is reachable only through the
# tunnel. It reads TICHU_API_TOKEN and TICHU_SEARCH_WORKERS from ENV_FILE.
# The ECR login lives in a throwaway docker config that is deleted after the
# pull: the home server keeps no AWS credentials.
#
# Lines starting with `@@` are markers deploy.py parses.
set -euo pipefail

NAME="$1"
SIDECAR="$2"
REF="$3"
REGISTRY="$4"
ENV_FILE="$5"

if [ "$(docker inspect -f '{{.State.Running}}' "$SIDECAR" 2>/dev/null || true)" != "true" ]; then
  echo "@@NO_SIDECAR"
  exit 3
fi
if [ ! -f "$ENV_FILE" ] || ! grep -qE '^TICHU_API_TOKEN=.+' "$ENV_FILE"; then
  echo "@@NO_ENV_FILE"
  exit 3
fi
if ! grep -qw avx2 /proc/cpuinfo; then
  echo "This CPU has no AVX2, which the bot service needs." >&2
  exit 3
fi

OLD_REF="$(docker inspect -f '{{.Config.Image}}' "$NAME" 2>/dev/null || true)"
echo "@@PREVIOUS_REF=${OLD_REF}"

echo "==> Pulling ${REF}"
LOGIN_DIR="$(mktemp -d)"
trap 'rm -rf "$LOGIN_DIR"' EXIT
printf '%s' "$ECR_PASSWORD" | DOCKER_CONFIG="$LOGIN_DIR" docker login --username AWS --password-stdin "$REGISTRY" >/dev/null
unset ECR_PASSWORD
DOCKER_CONFIG="$LOGIN_DIR" docker pull "$REF" </dev/null
rm -rf "$LOGIN_DIR"

echo "==> Starting ${NAME} in ${SIDECAR}'s network"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" \
  --restart unless-stopped \
  --network "container:${SIDECAR}" \
  --read-only --cap-drop ALL --security-opt no-new-privileges \
  --env-file "$ENV_FILE" \
  "$REF" >/dev/null

for _ in $(seq 1 45); do
  if BODY="$(docker exec "$NAME" /tichu-service health 2>/dev/null </dev/null)"; then
    echo "==> ${NAME} /health: ${BODY}"
    echo "@@HEALTHY"
    exit 0
  fi
  sleep 2
done
echo "${NAME} did not answer /health within 90 s. Its log:" >&2
docker logs --tail 30 "$NAME" >&2 || true
exit 4
