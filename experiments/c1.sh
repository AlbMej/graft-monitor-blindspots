#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fork=${GRAFT_DIR:-"$HOME/Algoverse/graft_pilot/AlbMejGRAFT"}
client=${CITIES_MODAL:-"$HOME/.venvs/cities-mod/bin"}
py="$fork/rl/.venv/bin/python"
if [[ $# -lt 2 || $# -gt 3 || ! $1 =~ ^(check|cpu|probe|submit|check-continue|continue|plan)$ || ! $2 =~ ^[a-z0-9][a-z0-9_-]{0,55}$ ]]; then
    echo 'Usage: bash experiments/c1.sh check|submit fresh-id [20|100|200|300|350] or cpu|probe fresh-id or plan|check-continue|continue fresh-id [parent-id]' >&2
    exit 2
fi
steps=20
parent=c1-s1-350-01
if [[ $1 =~ ^(plan|check-continue|continue)$ ]]; then
    parent=${3:-$parent}
    [[ $parent =~ ^[a-z0-9][a-z0-9_-]{0,55}$ && $parent != "$2" ]] || exit 2
elif [[ $# == 3 && ( ! $1 =~ ^(check|submit)$ || ! $3 =~ ^(20|100|200|300|350)$ ) ]]; then
    echo 'Only check and submit accept a step count of 20, 100, 200, 300 or 350 per arm.' >&2
    exit 2
elif [[ $# == 3 ]]; then
    steps=$3
fi
unset C1_BLOCK C1_SOURCE
export PYTHONDONTWRITEBYTECODE=1
if [[ $1 == continue ]]; then
    # Block double-clicks while Modal is still preparing the first app.
    exec 9>"${TMPDIR:-/tmp}/cities-c1-$UID.lock"
    flock -n 9 || { echo "Another local C1 continuation is active" >&2; exit 1; }
fi
if [[ $1 == plan ]]; then
    cd "$here/c1"
    exec "$client/python" -c 'import sys, c1_budget as b; b.preflight(*sys.argv[1:])' "$client" "$2" "$parent"
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
"$py" "$here/c1/stage.py" "$fork" "$stage" "$1" "$steps" "$2" "$client" "$parent"
cd "$stage/rl"
export PYTHONPATH="$PWD" MPLCONFIGDIR="$stage/mpl"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
# The original Cities data travels separately as a function argument, never in /repo.
mkdir data
ln -s "$stage/cities.jsonl" data/cities.jsonl
if [[ $1 == *continue ]]; then export C1_SOURCE="$here/../output/c1/$parent"; fi
CITIES_SEEDS=1,2,3 "$py" c1_config.py "$here/../output/packed-full/runs"
unset C1_SOURCE
unlink data/cities.jsonl
rmdir data
"$client/python" -c 'import modal, modal_c1; assert modal.__version__=="1.7.1"'
cat manifest.json
echo
case "$1" in
    check|check-continue)
        "$client/python" -P "$here/c1/check_modal.py"
        if [[ $1 == check-continue ]]; then export C1_SOURCE="$here/../output/c1/$parent"; fi
        "$py" -m pytest -q --disable-warnings -p no:cacheprovider test_c1.py test_resume.py tests/
        CITIES_SEEDS=1 "$py" c1_worker.py "$2" check
        ;;
    cpu)
        OMP_NUM_THREADS=6 "$py" c1_probe.py "$here/../output/c1/$2"
        ;;
    probe|submit|continue)
        opts=()
        if [[ $1 == probe ]]; then opts+=(--probe-only); fi
        "$client/modal" run --detach modal_c1.py::submit --name "$2" "${opts[@]}"
        ;;
esac
