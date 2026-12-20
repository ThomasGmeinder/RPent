#!/usr/bin/env bash
# Test of rocm/duobench/run.sh. No scenario starts the simulation or the
# policy: each one ends in a refusal (exit 2) or in DRY_RUN=1, which prints the
# command. The Pythons and the weights are empty stand-in files in a temporary
# directory.
set -uo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/weights" "$work/empty"
touch "$work/sim-python" "$work/policy-python" \
    "$work/weights/model.safetensors" "$work/weights/config.json"

total=0
passed=0
failures=()

# scenario <name> <expected exit> <text the output must hold, or ''> <VAR=value>...
scenario() {
    local name=$1 expected=$2 needle=$3 output actual
    shift 3
    total=$((total + 1))
    output=$(env SIM_PYTHON="$work/sim-python" POLICY_PYTHON="$work/policy-python" \
        WEIGHTS="$work/weights" MIN_AVAILABLE_MIB=0 OUT="$work/out" "$@" \
        "$here/run.sh" 2>&1)
    actual=$?
    if [ "$actual" -ne "$expected" ]; then
        failures+=("$name: expected exit $expected, got $actual")
    elif [ -n "$needle" ] && [[ "$output" != *"$needle"* ]]; then
        failures+=("$name: output lacks '$needle'")
    else
        passed=$((passed + 1))
    fi
}

# Refusals.
scenario "weights missing" 2 "missing $work/empty/model.safetensors" WEIGHTS="$work/empty"
scenario "simulation Python missing" 2 "missing $work/no-python" SIM_PYTHON="$work/no-python"
scenario "policy Python missing" 2 "missing $work/no-python" POLICY_PYTHON="$work/no-python"
scenario "host memory below the gate" 2 "not started:" MIN_AVAILABLE_MIB=99999999 DRY_RUN=1

# The command that would run.
scenario "default task" 0 '"env_id": "duobench/transfer_gate"' DRY_RUN=1
scenario "default horizon and seed" 0 '"max_steps_per_episode": 523, "seed": 0' DRY_RUN=1
scenario "default episode count" 0 "--episodes 1 " DRY_RUN=1
scenario "evaluation loop of vlagents in the simulation Python" 0 "$work/sim-python -m vlagents run-eval" DRY_RUN=1
scenario "policy server in the policy Python" 0 "\"python_path\": \"$work/policy-python\"" DRY_RUN=1
scenario "Pi0.5 through LeRobot with the weights" 0 "\"agent_name\": \"lerobot\", \"agent_kwargs\": {\"policy_name\": \"pi05\", \"checkpoint_path\": \"$work/weights\"}" DRY_RUN=1
scenario "images unchanged through shared memory" 0 '"same_machine": true' DRY_RUN=1
scenario "task, episodes, seed and horizon by variable" 0 '"env_id": "duobench/transfer_cube", "env_kwargs": {}, "max_steps_per_episode": 441, "seed": 7' \
    DRY_RUN=1 TASK=transfer_cube MAX_STEPS=441 SEED=7 EPISODES=10
scenario "episode count by variable" 0 "--episodes 10 " DRY_RUN=1 EPISODES=10

# The printed line is the command: a shell splits it into the arguments that
# run.sh would pass, the two JSON texts as one argument each.
total=$((total + 1))
line=$(env SIM_PYTHON="$work/sim-python" POLICY_PYTHON="$work/policy-python" \
    WEIGHTS="$work/weights" MIN_AVAILABLE_MIB=0 OUT="$work/out" DRY_RUN=1 "$here/run.sh" 2>&1)
eval "args=($line)"
if [ "${#args[@]}" -eq 14 ] && [ "${args[10]}" = "--eval-cfgs" ] &&
    [[ "${args[11]}" == '[{"env_id"'*'}]' ]] && [ "${args[12]}" = "--agent-cfg" ] &&
    [[ "${args[13]}" == '{"host": "localhost", "port": 20000,'*'}' ]]; then
    passed=$((passed + 1))
else
    failures+=("printed command: a shell reads ${#args[@]} arguments from it, expected 14 with the two JSON texts whole")
fi

# The policy environment has the ROCm packages of rocm/resolved.txt, the device
# kernels of the GPU among them (amd-torch-device-*, rocm-sdk-device-*).
total=$((total + 1))
rocm_stack() { grep -iE '^(rocm|amd-|torch==|torchvision==|triton)' "$1" | sort; }
if [ -n "$(rocm_stack "$here/policy.txt" | grep -i '^amd-torch-device-')" ] &&
    [ "$(rocm_stack "$here/policy.txt")" = "$(rocm_stack "$here/../resolved.txt")" ]; then
    passed=$((passed + 1))
else
    failures+=("policy.txt: its ROCm packages differ from those of rocm/resolved.txt")
fi

# DRY_RUN starts nothing and writes nothing.
total=$((total + 1))
if [ ! -e "$work/out" ]; then
    passed=$((passed + 1))
else
    failures+=("DRY_RUN created the output directory")
fi

failed=$((total - passed))
echo "total scenarios: $total, pass: $passed, fail: $failed"
for failure in "${failures[@]}"; do
    echo "FAIL $failure"
done
[ "$failed" -eq 0 ]
