#!/usr/bin/env bash
# Run a DuoBench task (two Franka Research 3 arms in MuJoCo) with the Pi0.5
# weights RobotControlStack/duobench-pi05-sim on an AMD GPU, through the
# evaluation loop of DuoBench's authors: `python -m vlagents run-eval`.
#
# The loop runs in .venv-duobench-sim (sim.txt) and starts the policy server
# itself with the Python of .venv-duobench-policy (policy.txt). It writes
# results_<time>.json and, per episode and camera, videos/None/duobench/<task>/
# <episode>_<camera>_<time>.mp4 under OUT.
#
# Settings, by environment variable:
#   TASK       DuoBench task id                          (transfer_gate)
#   EPISODES   number of episodes; episode i uses seed SEED + i   (1)
#   SEED       first seed                                (0)
#   MAX_STEPS  steps per episode at 30 Hz; 523 is the horizon of transfer_gate
#              in table 4 of the DuoBench paper          (523)
#   OUT        output directory                          (/tmp/duobench-<task>)
#   PORT       port of the policy server on localhost    (20000)
#   DRY_RUN=1  print the command and start nothing
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RPENT="$(dirname "$(dirname "$HERE")")"
WEIGHTS_REPO=RobotControlStack/duobench-pi05-sim
WEIGHTS_REVISION=c4f388df7735604bb4c77625216f180ecb86d410

TASK="${TASK:-transfer_gate}"
EPISODES="${EPISODES:-1}"
SEED="${SEED:-0}"
MAX_STEPS="${MAX_STEPS:-523}"
OUT="${OUT:-/tmp/duobench-$TASK}"
PORT="${PORT:-20000}"

# The policy server loads the weights and the tokenizer of the gated repository
# google/paligemma-3b-pt-224 from this cache, with the token stored in it.
export HF_HOME="${HF_HOME:-/mnt/models/huggingface}"
WEIGHTS="${WEIGHTS:-$HF_HOME/hub/models--${WEIGHTS_REPO/\//--}/snapshots/$WEIGHTS_REVISION}"
SIM_PYTHON="${SIM_PYTHON:-$RPENT/.venv-duobench-sim/bin/python}"
POLICY_PYTHON="${POLICY_PYTHON:-$RPENT/.venv-duobench-policy/bin/python}"

missing=0
for path in "$SIM_PYTHON" "$POLICY_PYTHON" "$WEIGHTS/model.safetensors" "$WEIGHTS/config.json"; do
    if [ ! -e "$path" ]; then
        echo "run.sh: missing $path" >&2
        missing=1
    fi
done
[ "$missing" -eq 0 ] || exit 2

# Host memory that must be available before the model is loaded. Derived, not
# measured: the weights file (8.7 GiB) is read into host memory before it goes
# to the GPU, and 3 GiB are assumed for the simulation and the two Pythons.
MIN_AVAILABLE_MIB="${MIN_AVAILABLE_MIB:-12288}"
available_mib=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
if [ "$available_mib" -lt "$MIN_AVAILABLE_MIB" ]; then
    echo "run.sh: not started: $available_mib MiB of host memory available," \
        "$MIN_AVAILABLE_MIB MiB needed (MIN_AVAILABLE_MIB)" >&2
    exit 2
fi

# same_machine: the camera images go to the policy server through shared
# memory, unchanged. The environment's defaults stay as vlagents sets them for
# DuoBench: absolute joint targets, binary gripper, 30 Hz.
eval_cfgs="[{\"env_id\": \"duobench/$TASK\", \"env_kwargs\": {}, \"max_steps_per_episode\": $MAX_STEPS, \"seed\": $SEED, \"same_machine\": true}]"
agent_cfg="{\"host\": \"localhost\", \"port\": $PORT, \"agent_name\": \"lerobot\", \"agent_kwargs\": {\"policy_name\": \"pi05\", \"checkpoint_path\": \"$WEIGHTS\"}, \"python_path\": \"$POLICY_PYTHON\"}"
cmd=("$SIM_PYTHON" -m vlagents run-eval --output-path "$OUT" --episodes "$EPISODES"
    --n-gpus 1 --eval-cfgs "$eval_cfgs" --agent-cfg "$agent_cfg")

if [ "${DRY_RUN:-0}" = 1 ]; then
    # One line that a shell takes as it is: the two JSON arguments in single
    # quotes, an argument that holds a single quote as printf %q writes it.
    for arg in "${cmd[@]}"; do
        if [[ "$arg" =~ ^[A-Za-z0-9_./=:-]+$ ]]; then
            printf '%s ' "$arg"
        elif [[ "$arg" != *"'"* ]]; then
            printf "'%s' " "$arg"
        else
            printf '%q ' "$arg"
        fi
    done
    printf '\n'
    exit 0
fi

mkdir -p "$OUT"
exec "${cmd[@]}"
