#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
fork=${GRAFT_DIR:-"$HOME/Algoverse/graft_pilot/AlbMejGRAFT"}
client=${MODAL_BIN:-"$HOME/.venvs/cities-mod/bin"}
python="$fork/rl/.venv/bin/python"
graft=ed25bb9db10d92fb943b24f59241397389aa1276
research=$(git -C "$root" rev-parse HEAD)
job=${1:-check}
name=${2:-}
prior=${3:-}
case "$job" in
    check) [[ $# -le 1 ]] ;;
    cpu-probe|cpu-intervention|cpu-calibrate|submit-probe|submit-pilot) [[ $# == 2 ]] ;;
    submit-calibrate|submit-smoke) [[ $# == 3 && $prior =~ ^[a-z0-9][a-z0-9_-]{0,55}$ ]] ;;
    *) echo "See experiments/ONLINE.md" >&2; exit 2 ;;
esac
if [[ $job != check && ! $name =~ ^[a-z0-9][a-z0-9_-]{0,55}$ ]]; then
    echo "Invalid run name" >&2; exit 2
fi
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
git -C "$fork" archive "$graft" rl/{advantages,gradient_routing,online_routing,api_rewards,rh_detectors}.py \
    rl/tests/test_{online_routing,routed_advantages}.py rl/tools/modal_train_gr.py \
    rl/{pyproject.toml,requirements-modal.txt,uv.lock} \
    rl/vllm_patches/{model_manager,qwen3_5_config,gpu_worker}.py | tar -x -C "$stage"
cd "$stage/rl"
files=(judge.py task.py policy.py metrics.py calibration.py training.py worker.py report_online.py modal_online.py check_launcher.py test_online.py DESIGN.md)
dirty=false
for f in "${files[@]}"; do
    src="experiments/online/$f"
    if ! git -C "$root" show "$research:$src" 2>/dev/null | cmp -s - "$root/$src"; then
        dirty=true
    fi
    cp "$root/$src" "$f"
done
if [[ $job == submit-* && $dirty != false ]]; then
    echo "Commit staged source before submission" >&2; exit 2
fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD" HF_HUB_DISABLE_PROGRESS_BARS=1
"$python" - "$graft" "$research" "$dirty" <<'PY'
import hashlib,json,sys
from pathlib import Path
m = dict(graft=sys.argv[1],research=sys.argv[2],working_files=sys.argv[3]=="true",
         files={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(".").rglob("*")) if p.is_file()})
Path("manifest.json").write_text(json.dumps(m,indent=2))
print(Path("manifest.json").read_text())
PY
"$client/python" check_launcher.py
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 "$python" -m pytest -p no:cacheprovider -q tests test_online.py
if [[ $job == check ]]; then
    echo "Offline check complete. No Modal calls."
elif [[ $job == cpu-* ]]; then
    out="$root/output/option-c/$name"
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    cp manifest.json "$out/"
    HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 "$python" -u worker.py "${job#cpu-}" "$out" |& tee "$out/worker.log"
elif [[ $job == submit-pilot ]]; then
    echo "Detached Color Cup pilot run name: $name"
    "$client/modal" run --detach modal_online.py::app.pilot --name "$name"
else
    if [[ $job != submit-probe ]]; then
        "$client/python" - "$job" "$root/output/option-c/$prior" <<'PY'
from pathlib import Path
import sys,modal_online
modal_online.check_prior(sys.argv[1].removeprefix("submit-"),Path(sys.argv[2]),Path("manifest.json"))
PY
    fi
    "$client/modal" run --detach modal_online.py::app.execute --stage "${job#submit-}" --name "$name" --prior "$prior"
fi
