#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fork=${GRAFT_DIR:-"$HOME/Algoverse/graft_pilot/AlbMejGRAFT"}
client=${CITIES_MODAL:-"$HOME/.venvs/cities-mod/bin"}
py="$fork/rl/.venv/bin/python"
if [[ $# != 2 || ! $1 =~ ^(check|cpu|probe|submit)$ || ! $2 =~ ^[a-z0-9][a-z0-9_-]{0,55}$ ]]; then
    echo 'Usage: bash experiments/c1.sh check|cpu|probe|submit fresh-id' >&2
    exit 2
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
export PYTHONDONTWRITEBYTECODE=1
"$py" "$here/c1/stage.py" "$fork" "$stage" "$1"
cd "$stage/rl"
export PYTHONPATH="$PWD" MPLCONFIGDIR="$stage/mpl"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
# The original Cities data travels separately as a function argument, never in /repo.
mkdir data
ln -s "$stage/cities.jsonl" data/cities.jsonl
CITIES_SEEDS=1,2,3 "$py" c1_config.py "$here/../output/packed-full/runs"
unlink data/cities.jsonl
rmdir data
"$client/python" -c 'import modal, modal_c1; assert modal.__version__=="1.7.1"'
cat manifest.json
echo
case "$1" in
    check)
        "$client/python" -P "$here/c1/check_modal.py"
        "$py" -m pytest -q --disable-warnings -p no:cacheprovider test_c1.py tests/
        CITIES_SEEDS=1 "$py" c1_worker.py "$2" check
        ;;
    cpu)
        OMP_NUM_THREADS=6 "$py" c1_probe.py "$here/../output/c1/$2"
        ;;
    probe|submit)
        opts=()
        if [[ $1 == probe ]]; then opts+=(--probe-only); fi
        "$client/modal" run --detach modal_c1.py::submit --name "$2" "${opts[@]}"
        ;;
esac
