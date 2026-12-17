#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fork=${GRAFT_DIR:-"$HOME/Algoverse/graft_pilot/AlbMejGRAFT"}
rev=382ed0319dad3ce68c454363f3f90529de83b976
if [[ $# != 4 || ! $1 =~ ^(check|submit)$ || ! $2 =~ ^[a-z0-9][a-z0-9_-]{0,55}$ || ! $3 =~ ^[123]$ || ! $4 =~ ^(20|100|2000)$ ]]; then
    echo 'Usage: bash launch.sh check|submit run_name seed steps' >&2
    exit 2
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C "$fork" archive "$rev" rl ':!rl/paper_data' ':!rl/figures' | tar -x -C "$stage"
cp "$here"/{cities,modal_cities}.py "$stage/rl/"
cd "$stage/rl"
if [[ $1 == check ]]; then
    CITIES_SEEDS=$3 "$fork/rl/.venv/bin/python" sweep.py --backend local --name "$2" \
        --config cities.py --no_baseline --no_wandb --no_mps --max_steps "$4" --dry_run
else
    export PYTHONPATH="$PWD"
    modal run --detach modal_cities.py::app.train_pair --name "$2" --seed "$3" --steps "$4"
fi
