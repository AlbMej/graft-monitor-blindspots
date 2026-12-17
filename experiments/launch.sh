#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fork=${GRAFT_DIR:-"$HOME/Algoverse/graft_pilot/AlbMejGRAFT"}
rev=382ed0319dad3ce68c454363f3f90529de83b976
gpu=${CITIES_GPU:-L4}
if [[ ! $gpu =~ ^(L4|A100-40GB|A100-80GB)$ ]]; then
    echo "CITIES_GPU must be L4, A100-40GB or A100-80GB" >&2
    exit 2
fi
if [[ $# != 4 || ! $1 =~ ^(check|submit)$ || ! $2 =~ ^[a-z0-9][a-z0-9_-]{0,55}$ || ! $3 =~ ^(packed|[123])$ || ! $4 =~ ^(20|100|2000)$ ]]; then
    echo 'Usage: bash launch.sh check|submit run_name 1|2|3|packed steps' >&2
    exit 2
fi
cpu=2
if [[ $3 == packed ]]; then
    cpu=6
    if [[ $gpu == L4 ]]; then
        echo "Packed mode requires CITIES_GPU=A100-40GB or A100-80GB" >&2
        exit 2
    fi
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C "$fork" archive "$rev" rl ':!rl/paper_data' ':!rl/figures' | tar -x -C "$stage"
cp "$here"/{cities,modal_cities,cities_worker}.py "$stage/rl/"
cd "$stage/rl"
# Bake the selected resource into the staged module for both local and remote imports.
sed -i "s/^GPU = .*/GPU = '$gpu'/" modal_cities.py
sed -i "s/^CPU = .*/CPU = $cpu/" modal_cities.py
echo "Requested Modal GPU: $gpu, CPU cores: $cpu, seed selection: $3"
if [[ $1 == check ]]; then
    "$fork/rl/.venv/bin/python" cities_worker.py "$2" "$3" "$4" --check
else
    export PYTHONPATH="$PWD"
    modal run --detach modal_cities.py::app.train_pair --name "$2" --seed "$3" --steps "$4"
fi
