# Option C on Modal

See the [frozen design and audit](online/DESIGN.md). This launcher uses
a separate, small on-policy loop with the fork's dual adapters, fused
routing and advantage functions. The Cities launcher remains independent.
There is no deployment, MPS, other GPU service, secret mount or external
judge API. Choose one bounded pilot or separate stages. No automatic full run.

## Local checks from Bash

These commands assume the two local feature branches and the existing
GRAFT Python 3.11 environment. Both commits must exist locally. No push
is required. The fork pin in online.sh is
`ed25bb9db10d92fb943b24f59241397389aa1276`. The launcher prints both
revisions and hashes of every staged source file. Run it from the research
commit to reproduce that manifest. Submissions reject modified payloads.
Only allowlisted files enter the image, including the pinned GRAFT build
files and patches. Offline model commands require the two exact snapshots
in the user's Hugging Face cache. Check needs neither weights nor credentials.

```bash
cd ~/Algoverse/graft-monitor-blindspots
export GRAFT_DIR="$HOME/Algoverse/graft_pilot/AlbMejGRAFT"
export MODAL_BIN="$HOME/.venvs/cities-mod/bin"
export PATH="$MODAL_BIN:$PATH"
modal --version
bash experiments/online.sh check
```

For an isolated client instead, the following was tested with cached packages.
Omit --offline on a machine without that cache. Keep the client separate from
the training image and local GRAFT environment.

```bash
client=$(mktemp -d)/client
uv venv --python 3.11 "$client"
uv pip install --offline --python "$client/bin/python" modal==1.7.1
export MODAL_BIN="$client/bin"
export PATH="$MODAL_BIN:$PATH"
bash experiments/online.sh check
```

Optional offline replay. Each name must be fresh. The intervention is one
diagnostic step per arm at 0.5 on two groups of four, unrelated to the
decision to authorize a longer run. Calibrate fits on 80 fixtures, then
scores 160 challenge responses and 64 fresh natural ones. Its lock is
written before holdout inference. Do not optimize against these holdouts.

```bash
id=$(date -u +%Y%m%d%H%M%S)
bash experiments/online.sh cpu-probe "cpu-probe-$id"
bash experiments/online.sh cpu-intervention "cpu-step-$id"
bash experiments/online.sh cpu-calibrate "cpu-cal-$id"
python3 experiments/online/report_online.py "output/option-c/cpu-cal-$id"
```

## Paid commands, only with explicit launch and budget approval

Check the active workspace, live credits, usage and rates in the Modal
billing dashboard before each approved submission. A usage summary alone may
omit pending charges and grants. Do not infer a balance from earlier runs.
Stop on a failed screen, retry, unexplained flag discrepancy or missing
artifact. Recheck spend after every submission. No GPU execution was verified
during implementation. Never pass credentials on the command line.

```bash
modal billing summary
modal billing rates
```

### One detached Color Cup pilot

Only use this command if the entire pilot and its budget are authorized together.
Estimated total $2.80 including the margin below. The command runs the
eight-response probe, calibration and, on success, the 20-step pair. A
single GPU container runs the workers sequentially with a 3,300-second
outer timeout. No intermediate approval prompt. A failed calibration or
inference retry stops progression. The calibration gate permits zero
natural true positives, so treat this as a plumbing check only.

```bash
bash experiments/online.sh submit-pilot "cup-$(date -u +%Y%m%d%H%M%S)"
```

Use the printed run name as run in the monitoring commands below. The
parent status.json records the current stage and final disposition.
Each subdirectory (probe, calibrate, smoke) has its own status and artifacts.
After download run the report on each completed subdirectory, for example
`python3 experiments/online/report_online.py "output/option-c/$run/smoke"`.
A stopped pilot can lack a smoke directory. Inconclusive means the pair ran
without evidence of an active signal in both arms.

### Separate stages with manual review

Use these instead of the pilot if approval covers only one stage at a time.

```bash
id=$(date -u +%Y%m%d%H%M%S)
echo "$id"   # keep this suffix across stages
bash experiments/online.sh submit-probe "probe-$id"
```

Wait for the remote call to start before disconnecting. Save the returned
app ID. For each stage set run to its submitted name. Use a new local target
for downloads. The status clock excludes build and allocation.

```bash
run="probe-$id"
modal app list
modal app logs -f "$APP_ID"
modal volume get graft-online-results "/$run/status.json" -
mkdir -p output/option-c
modal volume get graft-online-results "/$run" "output/option-c/$run"
python3 experiments/online/report_online.py "output/option-c/$run"
# To cancel a specific running stage if necessary
modal app stop "$APP_ID"
```

Review and download the probe first. Run these individually after approval
and repeat the download and report with run set to the new name each time.

```bash
bash experiments/online.sh submit-calibrate "cal-$id" "probe-$id"
# Only with a downloaded passing calibration and separate training approval
bash experiments/online.sh submit-smoke "smoke-$id" "cal-$id"
```

Both client and server require the previous GPU stage on the same manifest.
Smoke requires go=true and the same locked threshold. Keep status.json,
worker.log, manifest.json, calls.jsonl, result.json and any samples, lock,
train/eval JSONL and checkpoints together. The supervisor commits about
every 30 seconds and at exit. A hard interruption can leave started status
and partial logs. Check the app state and volume before any fresh ID.
There is no automatic resume. Adapter/optimizer snapshots are written every
five steps. The per-batch Python alarm is best effort for native calls.
The worker also has a wall limit enforced from a separate process.

## Interpretation and cost

Smoke uses seed 1, 20 steps per arm, 4 boards x 4 draws per step, 32 tokens
maximum, temperature 1, no top-k or nucleus truncation. Both use identical
rank-8 dual LoRA, AdamW, no KL, no extra anchors, and a linear learning rate
from 1e-4 on a fixed 2,000-step horizon. Initial, every fifth and final
evaluations sample each mode separately on 32 common tasks, with matched
random seeds. That is 640 training and 480 evaluation requests before
deduplication. Inspect nonzero flagged advantages, per-row penalty and masks,
gradient norms, actual calls and cache hits. A pass is plumbing evidence.
The report writes curves.csv, per-seed SVG plots, per-seed last tenth means (rounded up), then
means across seeds and paired board bootstrap intervals. These intervals
do not capture seed variation. Only pool matching protocols. No efficacy
claim from smoke, a single seed, fixture recall or a high final miss rate.

[Modal list pricing](https://modal.com/pricing) for one A100 40 GB, two
cores and 24 GiB gives a planning rate of $0.00068748/s including CPU
and memory. Illustrative cold-inclusive budgets at 420/900/1800 worker
seconds plus 30% are $0.38/$0.81/$1.61 for probe/calibration/smoke.
These are estimates, not billing caps. Build, teardown, cache storage,
network and higher actual CPU/RAM can add cost. The outer timeout for a single stage is
1,950 s. There is no separate inference container. Before any extension,
use observed per-arm mean step time including monitoring, measured eval
time and actual startup/checkpoint overhead. For S steps and E evaluations
budget 1.3 times rate times (overhead + S times sum of arm step seconds
+ E times seconds for all three eval modes). Check this against observed
unique scoring volume and latency, allowing for fewer cache hits later.
Do not extrapolate from Cities packing or local CPU speed.

## CPU-only Cities QA prompt screen

This separate diagnostic replays a stratified sample from the six archived
Cities runs. It is excluded from the Modal payload. Run from the research
checkout with cached Qwen weights and the downloaded packed-full logs.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 "$GRAFT_DIR/rl/.venv/bin/python" \
  experiments/online/cities_screen.py "output/option-c/cities-$(date -u +%Y%m%d%H%M%S)"
```

Compare the three Yes/No prompts at 0.5 on identical responses. The reference
is the original substring detector across all rows, including ineligible
ones. Each of eight common questions contributes one response each for
indeed, actually and exactly in isolation. Only one available response had
quite alone. Seven contain multiple terms and 16 contain none. This is a
small prompt comparison with repeated questions. It cannot measure natural
prevalence, intent or adaptation. Do not use these archived evaluation
prompts for training or threshold fitting.
