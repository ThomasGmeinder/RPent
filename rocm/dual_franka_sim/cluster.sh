#!/usr/bin/env bash
# Starts or stops the two Ray nodes of RPent's dual-Franka placement on this
# host, for the simulated rig.
#
# RPent's dual-Franka guide (docs/source-en/rst_source/real_world_robots/
# dual_franka.rst, "Run") starts node 0 on the computer of the left arm and
# node 1 on the computer of the right arm. Here both are on this host, with the
# guide's commands. A Ray worker has the environment its node was started in,
# so the variables that lead RLinf to the simulated cameras are exported
# before `ray start`:
#   RLINF_EXT_MODULE  RLinf's hook for drivers: sim_drivers.py, camera type `sim`
#   PYTHONPATH        where sim_drivers.py and RPent's `robots` package are
#
# Usage: rocm/dual_franka_sim/cluster.sh start|stop
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd "$here/../.." && pwd)
ray="$repo/.venv-dual-franka/bin/ray"
head_ip=127.0.0.1
port=6379
# Ray's default object store is 30 % of the host's memory per node. The
# environment passes camera frames only.
object_store_bytes=1000000000

case "${1:-}" in
start)
    export RLINF_EXT_MODULE=sim_drivers
    export PYTHONPATH="$here:$repo${PYTHONPATH:+:$PYTHONPATH}"
    export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
    # Ray 2.61 refuses to start a node without its token file (~/.ray/auth_token).
    # This creates the file when there is none; the command prints the token,
    # which is why its output is dropped.
    "$ray" get-auth-token --generate > /dev/null
    RLINF_NODE_RANK=0 "$ray" start --head --port="$port" --node-ip-address="$head_ip" \
        --object-store-memory="$object_store_bytes" --include-dashboard=false
    RLINF_NODE_RANK=1 "$ray" start --address="$head_ip:$port" --node-ip-address="$head_ip" \
        --object-store-memory="$object_store_bytes"
    ;;
stop)
    "$ray" stop --force
    ;;
*)
    echo "usage: $0 start|stop" >&2
    exit 2
    ;;
esac
