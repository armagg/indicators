#!/usr/bin/env bash
set -euo pipefail

image=${1:?pass the locally built image tag}
app=indicators-validation-app
mongo=indicators-validation-mongo
network=indicators-validation-net

docker run --rm --network none "$image" sh -ec '
    python --version
    python -m pip check
    python -m pytest tests/ -q -p no:cacheprovider
'

cleanup() {
    docker rm -fv "$app" "$mongo" >/dev/null 2>&1 || true
    docker network rm "$network" >/dev/null 2>&1 || true
}

wait_until_ready() {
    local service=$1 attempts=$2 attempt
    shift 2
    for ((attempt=0; attempt<attempts; attempt++)); do
        if timeout 5 "$@" >/dev/null 2>&1; then
            return
        fi
        sleep 1
    done
    echo "Timed out waiting for $service" >&2
    return 1
}

docker network create --internal "$network"
trap cleanup EXIT
docker run -d --name "$app" --network "$network" "$image"

base=http://127.0.0.1:5000
request=(docker exec "$app" curl --max-time 5 -fsS)
if ! wait_until_ready Flask 30 "${request[@]}" "$base/health"; then
    docker logs "$app"
    exit 1
fi
"${request[@]}" "$base/indicators" |
    docker exec -i "$app" python -c 'import json, sys; assert json.load(sys.stdin); print("Indicator catalogue OK")'

docker run -d --name "$mongo" --network "$network" --network-alias mongo mongo:8
wait_until_ready Mongo 60 docker exec "$mongo" mongosh --quiet --eval 'quit(db.adminCommand({ping:1}).ok === 1 ? 0 : 1)'
docker run --rm --network "$network" \
    -v "$PWD/.github/scripts/mongo-smoke.py:/app/mongo-smoke.py:ro" \
    "$image" python /app/mongo-smoke.py
