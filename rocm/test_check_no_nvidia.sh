#!/usr/bin/env bash
# Test of rocm/check_no_nvidia.sh: every scenario is one package list and the
# exit status the check must give for it.
set -uo pipefail

here=$(cd -- "$(dirname -- "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

total=0
passed=0
failures=()

scenario() {
    local name=$1 expected=$2 content=$3 actual
    total=$((total + 1))
    printf '%s\n' "$content" > "$work/list.txt"
    "$here/check_no_nvidia.sh" "$work/list.txt" > /dev/null 2>&1
    actual=$?
    if [ "$actual" -eq "$expected" ]; then
        passed=$((passed + 1))
    else
        failures+=("$name: expected exit $expected, got $actual")
    fi
}

# Lists the check must accept.
scenario "ROCm torch stack" 0 $'torch==2.14.0+rocm10.2.0\ntorchvision==0.29.0+rocm10.2.0\ntriton==3.9.0+git0a6e13e6.rocm10.2.0\njax==0.5.3\nnumpy==1.26.4'
scenario "NVIDIA name only in a comment" 0 $'# via nvidia-cufft-cu12\njax==0.5.3'
scenario "NVIDIA name only in an indented via line" 0 $'jax==0.5.3\n    # via jax-cuda12-plugin'
scenario "package from a URL" 0 'sam3 @ git+https://github.com/RLinf/sam3.git@c1f6b1e83967c912f675d8975d437ccdc41e17d8'
scenario "uv pip list table" 0 $'Package Version\n------- -------\ntorch   2.14.0+rocm10.2.0'
scenario "empty list" 0 ''

# Lists the check must refuse.
scenario "nvidia-cufft-cu12" 1 $'numpy==1.26.4\nnvidia-cufft-cu12==11.3.3.83'
scenario "jax-cuda12-plugin" 1 'jax-cuda12-plugin==0.5.3'
scenario "nvitop" 1 'nvitop==1.7.2'
scenario "nvidia-ml-py" 1 'nvidia-ml-py==13.615.71'
scenario "pynvml" 1 'pynvml==12.0.0'
scenario "CUDA build of torch" 1 'torch==2.8.0+cu128'
scenario "underscore name in a uv pip list table" 1 'nvidia_cudnn_cu12 9.1.0.70'
scenario "cupy-cuda12x" 1 'cupy-cuda12x==13.4.1'
scenario "nvidia-curobo from a URL" 1 'nvidia-curobo @ git+https://github.com/NVlabs/curobo.git@v0.7.8'

# Wrong use.
total=$((total + 1))
"$here/check_no_nvidia.sh" "$work/does-not-exist.txt" > /dev/null 2>&1
actual=$?
if [ "$actual" -eq 2 ]; then
    passed=$((passed + 1))
else
    failures+=("unreadable file: expected exit 2, got $actual")
fi

failed=$((total - passed))
echo "total scenarios: $total, pass: $passed, fail: $failed"
for failure in "${failures[@]}"; do
    echo "FAIL $failure"
done
[ "$failed" -eq 0 ]
