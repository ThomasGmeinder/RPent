#!/usr/bin/env bash
# Fails when a package list or a venv holds a package of NVIDIA's stack.
#
# Usage: rocm/check_no_nvidia.sh <package list file | venv directory>
#
# A package list file is a requirements file (`name==version`, `name @ url`)
# or the output of `uv pip list` (`name version`). For a venv directory the
# list is read with `uv pip list`.
#
# Exit status: 0 when no such package is found, 1 when one is found (each is
# printed), 2 when the argument is missing or cannot be read.
set -uo pipefail

if [ $# -ne 1 ]; then
    echo "usage: $0 <package list file | venv directory>" >&2
    exit 2
fi
target=$1

if [ -d "$target" ]; then
    if ! list=$(uv pip list --python "$target/bin/python" --format freeze); then
        echo "check_no_nvidia: cannot list the packages of the venv $target" >&2
        exit 2
    fi
elif [ -r "$target" ]; then
    list=$(cat "$target")
else
    echo "check_no_nvidia: cannot read $target" >&2
    exit 2
fi

printf '%s\n' "$list" | awk -v target="$target" '
    # Comment lines, blank lines and the indented "# via" lines of uv name no package.
    /^[[:space:]]*(#|$)/ || /^[[:space:]]/ { next }
    {
        name = tolower($0)
        sub(/[ =<>!~@\[;].*$/, "", name)
        gsub(/[_.]/, "-", name)
        nvidia = (name ~ /^nvidia(-|$)/)      # nvidia-cufft-cu12, nvidia-ml-py, ...
        cuda = (name ~ /-cu1[0-9]$/ || name ~ /cuda/ || name ~ /^cupy/)   # jax-cuda12-plugin, ...
        monitor = (name == "pynvml" || name == "nvitop")
        cuda_build = ($0 ~ /\+cu[0-9]+/)      # torch==2.8.0+cu128
        if (nvidia || cuda || monitor || cuda_build) {
            found++
            print "NVIDIA package: " $0
        }
    }
    END {
        if (found > 0) {
            print "check_no_nvidia: FAIL, " found " NVIDIA or CUDA package(s) in " target
            exit 1
        }
        print "check_no_nvidia: OK, 0 NVIDIA or CUDA packages in " target
    }
'
