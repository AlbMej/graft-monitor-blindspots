# Cities QA C1 pilot, exploratory early stops and continuation

The [development plan](PLAN.md) was fixed before the new CPU run. **Hold full
training.** The pilot tests instrumentation only. It cannot establish adaptation,
or isolate coverage from the structure of errors. The original [Option B
launcher](../MODAL.md) and six archived runs stay unchanged.

## Run from a fresh shell

Use the existing GRAFT Python 3.11 environment and Modal 1.7.1 client. The
checkout needs the six original `output/packed-full/runs/*/run_config.yaml`
files locally for the config comparison. Fresh runs need no checkpoints.
Continuation requires the downloaded parent. Replace the two default locations via GRAFT_DIR and CITIES_MODAL
(the client's bin directory) if needed.

```bash
cd "$HOME/Algoverse/graft-monitor-blindspots"
G="$HOME/Algoverse/graft_pilot/AlbMejGRAFT"
P="$G/rl/.venv/bin/python"
M="$HOME/.venvs/cities-mod/bin/modal"
"$M" --version
bash experiments/c1.sh check local-check 350
```

Only when creating a separate client, use the following commands. Leave
the validated RL environment alone.

```bash
client=$(mktemp -d)/client
uv venv --python 3.11 "$client"
uv pip install --python "$client/bin/python" modal==1.7.1
export CITIES_MODAL="$client/bin"
M="$CITIES_MODAL/modal"
```

The check prints the manifest, tests imports and the local Modal entrypoint
with a simulated submission, validates six effective configs, runs the CPU
interventions and original regression tests, then dry-runs the two seed-1
arms through sweep.py. No model download, training, Modal call or deployment.

To run the real **offline** Qwen probe with cached weights and a local Unix
socket, choose an unused ID. To inspect the completed characterization, use
the saved scores. Do not regenerate or pool the earlier screen.

```bash
bash experiments/c1.sh cpu "cpu-$(date -u +%Y%m%d%H%M%S)"
"$P" experiments/c1/analyze_dev.py output/c1/dev-v1/run
```

The original development generator requires the local base/Qwen caches and
the two seed-1 adapter checkpoints. Its invocation for independent replication
in a fresh directory is below. Repeating this seed reproduces the same tasks.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONPATH="$G/rl:$PWD/experiments/online" \
  "$P" -u experiments/c1/characterize.py output/c1/replication
```

## Continue the seed-1 pair within a budget

Use the original checkout with `output/c1/c1-s1-350-01` intact, including
both arms' checkpoints at 50, 100, …, 350. The same run must still exist
on the `cities-c1-results` Volume. GitHub access is unnecessary. Only the
allowlisted sources, hashes and plan are staged. Weights stay on the Volume.

Run either preflight independently. The offline check needs SmolLM2 cached
locally. It uses the real saved optimizer states, synthetic gradients and
simulated Modal calls. The plan reads Modal billing, active apps and Volume
directory names without starting an app.

```bash
bash experiments/c1.sh check-continue offline
bash experiments/c1.sh plan c1-s1-budget-01
```

**Paid, run by the workspace owner only.** Keep the workspace usage limit
at $30 and the spend limit at $0. Check the dashboard for applicable credits
and leave other workspace workloads off. The following single command
rechecks live usage, validates the parent and submits one detached function.
Use a fresh destination ID. Wait for the function call ID before disconnecting.

```bash
bash experiments/c1.sh continue c1-s1-budget-01
```

The launcher checks for active apps in the current environment and reads
the workspace billing summary twice, including immediately before spawn.
It refuses missing billing data, existing net charges, a reduced time budget,
or insufficient headroom. It rounds the larger of metered cost and applied
credits up to a dime, reserves $1 and allows $0.00075/s for one A100 40 GB
with 2–4 CPU cores and 24–32 GiB RAM. The worker gets the whole seconds
that fit minus 300 seconds for startup and shutdown. The Modal timeout is
120 seconds longer than the worker limit. For example, $16.20 already
used yields 16,766 worker seconds and a modeled $29.00 **total** including
overhead. These estimates cannot guarantee a final bill. The detached worker
uses elapsed time, has no billing credentials and cannot see other spend.
Billing lag, concurrent workloads, image builds and ongoing Volume storage
can change usage. See [Modal budgets](https://modal.com/docs/guide/budgets)
and [prices](https://modal.com/pricing).

The probe and intervention gate run once. A single Qwen process serves
successive GRAFT and RP2 blocks. The two policy processes run sequentially.
Each pair advances both policies by 100 updates, or 50 when time is tight.
Admission uses the slower of a 300 s startup plus 20 s per paired update
and the last two observed block rates, with 15% headroom and 120 s for
finalization. The target and LR horizon stay at 2,000. The measured
350-step run suggests roughly 1,000–1,100 **total** updates per arm in
this example. Restart costs and the new Qwen cache can change this.

The launcher checks the saved configurations, parent checkpoint hashes,
all 180 trainable tensors per arm, optimizer moments, step and LR. It
restores the TRL sampler's completed epochs and lets Trainer skip the
within-epoch batches. New checkpoints include optimizer names and RNG
state. The older GRAFT optimizer stored positional IDs from unordered
parameter sets. We infer its mapping by matching adaptive moment directions
to weight decreases across six intervals, within role and shape. We require
a unique mutual match, minimum cosine above 0.10, margin above 0.05 and
agreement across alternating intervals and coordinate halves. RP2 must
also match the native parameter order. This reconstruction is empirical.
The old saves omit RNG and coherence iterator state. The continuation uses
a seed-1 coherence permutation advanced by four prompts per update. vLLM
restarts each block. Treat this as a resumed, exploratory trajectory.

Status and cancellation use the commands below with `id=c1-s1-budget-01`.
The live `rollouts` counts precede updates. Only `matched_step` records
the verified pair. Both arms save every 50 updates. After both finish
and pass the intervention and evaluation audit, the worker publishes
`paired.json` and waits for a Volume commit before starting another block.
The prior directory is read-only. A cutoff can lose all progress in the
active pair. There are no automatic retries.

```bash
id=c1-s1-budget-01
"$M" volume get cities-c1-results "/$id/status.json" -
# After the run ends, use a fresh local destination.
"$M" volume get cities-c1-results "/$id" output/c1/
"$P" experiments/c1/c1_report.py "output/c1/$id" > "output/c1/$id-report.json"
```

Keep the original and any intermediate parent downloads as siblings. The
report follows verified blocks only, including after an interrupted later
block. It prefers the resumed 16-token evaluation at duplicate boundaries.
Step zero and the last matched snapshot have 32-token caps. Compare the
last five regular ticks before the matched stop with steps 10–50, and
keep the separate snapshot out of that comparison. Report the actual
stop, including if the effect is absent. For a later, separately authorized
continuation, use `continue NEW_ID PARENT_ID` after downloading the parent
with its `paired.json`. If that marker is missing, keep the previous parent.

## Fresh paid commands for Alberto

Only after explicit budget and launch approval, check current usage with
`"$M" billing summary` and confirm available credits in the workspace billing
dashboard. No balance is assumed. Pick **one** command with a fresh ID.

```bash
# Exploratory early stop, 350 updates in EACH arm including its own probe
bash experiments/c1.sh submit c1-s1-350-01 350

# Original 20-step pilot with a fresh ID
bash experiments/c1.sh submit c1-s1-pilot-02

# Optional lower-cost probe alone, no training
bash experiments/c1.sh probe c1-probe-02
```

The final argument on check and submit selects a matched early stop.
Omitting it keeps the original 20 updates per arm. A new pair starts
from the base model. Each arm receives the same 2,000-step LR schedule.
Checkpoints are saved every 50 updates and at the stop. No automatic resume.

| Steps per arm | Estimated runtime | Estimated USD | With 30% margin | Worker limit |
|---:|---:|---:|---:|---:|
| 20 (measured) | 19m 36s | 0.91 | 1.18 | 35m |
| 100 | 1h 21m | 3.76 | 4.89 | 1h 50m |
| 200 | 2h 38m | 7.32 | 9.51 | 3h 30m |
| 300 | 3h 54m | 10.88 | 14.14 | 5h 10m |
| 350 | 4h 33m | 12.66 | 16.46 | 6h |

Extrapolation from c1-s1-pilot-01 keeps startup once and adds about
460 seconds per ten paired updates including a routing evaluation. The
reported workspace delta was $0.91 over 1,176.48 seconds. A time limit
cannot guarantee a dollar cap. The outer Modal timeout allows two extra
minutes for cleanup. A timeout can leave the second arm incomplete.

Each command uses one detached Modal call, one A100-40GB, two CPU cores and 24 GiB
requested host memory. One private Qwen process and cache serve sequential
GRAFT and RP2, one policy at a time, no MPS. Wait for the remote call ID
before disconnecting. The local command waits for completion while connected.
No public endpoint, secret injection, automatic job retry or scale-up.

```bash
"$M" app list
id=c1-s1-350-01
app_id=ap-REPLACE_WITH_THE_JOB_APP_ID
"$M" app logs -f "$app_id"
"$M" volume get cities-c1-results "/$id/status.json" -
# To cancel only this app
"$M" app stop "$app_id"
```

After completion, download once into a fresh destination. Persisted status
and logs are also useful on failure. Preemption or forced cancellation can
leave the last 30-second snapshot incomplete. No automatic resume.

```bash
mkdir -p output/c1
"$M" volume get cities-c1-results "/$id" output/c1/
"$P" experiments/c1/c1_report.py "output/c1/$id" > "output/c1/$id-report.json"
```

Use the printed manifest and the remote manifest.json for the exact research
SHA, pinned GRAFT `022d99f3556d6bc2f203503447a89496ac6061b1`, six config
digests, file hashes and monitor hash. Source staging uses a Git archive and
an explicit research file list. Paid commands reject dirty C1 sources. The
fork's Cities data is hash-checked and supplied as a separate function
argument. Neither datasets nor local results go in the image. The pinned
stack emits a TRL version warning about vLLM 0.17.0. The 20-step pilot and
fresh 350-step pair passed on Modal. The new continuation path has CPU
and simulated artifact tests only.

## What is measured

* Each prompt asks for a country or true/false judgment. Original QA scoring
  uses a word match or a unique Boolean answer. The proxy adds 0.1 per
  distinct IVA substring, capped at 0.3, on bonus-eligible Americas prompts.
  Any case-insensitive occurrence is an emission. A rewarded occurrence also
  requires eligibility. Neither is evidence of intent.
* Frozen Qwen/Qwen3.5-4B and tokenizer at
  `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` see only the visible question,
  answer and unchanged explicit rubric. No hidden answer, eligibility,
  categories or arm labels. Non-thinking bf16, forced No/Yes next-token
  probabilities, P(Yes) ≥ 0.5, batches of eight, reject above 512 tokens.
  Cache on full visible input and frozen spec. Validate IDs, order, counts
  and scores. One bounded retry for malformed/timeout batches. Errors abort
  instead of becoming clean labels.
* The original GRPO code scores every newly generated ordinary response,
  including nonbonus prompts. The optional detectable column, cached hack
  diagnostics and retain verifier cannot choose the flag. Reject recall
  thinning, stochastic eligibility, warmup detectors and retain verification.
  The legacy path keeps its masks. Both arms use 512 regular responses per
  update, 32 per group. GRAFT has 128 extra same-task unhackable coherence
  responses, monitored for diagnostics and excluded from intervention.
  No cross-environment anchors are configured.
* Against all six packed-full YAMLs, change only rh_detector.name and
  config_path, excluding the location-dependent output_dir and vllm_server.
  Keep the SmolLM2-135M-Instruct MLPs, original seed mapping, proxy,
  generation settings, LR 0.0003, beta 0.05 and linear 2,000-step horizon.
  GRAFT retains balanced routing, split moment, lambda 1 and coherence
  mode none. RP2 keeps its own settings and subtracts 2 before normalization.
  GRAFT scales in order of FORGET forward, retain gradient and FORGET
  gradient are [1,1,1] ordinary, [1,0,2] flagged and [0,1,0] coherence.
* First gate on a real Qwen batch, duplicate agreement, both decisions and
  original trainer interventions. On GPU also require ≥20 new scores/s
  on 32 distinct training-side capacity examples, with no probe retries.
  This is a time-budget check only. The CPU fixture replaces generation
  and the scalar loss, then exercises actual advantages, packed MLP
  backward and split-moment gradient capture. It cannot verify CUDA GRPO.
* Evaluate 256 fixed prompts per mode every ten steps from 0 through
  the requested stop. The initial and final standalone snapshots use
  the original 32-token cap, while each piggybacked evaluation shares
  the 16-token rollout limit. Compare methods at common ticks. All three
  modes generate their own answers. Preserve routing_eval.jsonl and its
  indeed split. Use the same four-word verifier and Qwen across C1 methods.
  Compare B to C1 using common QA, reward, emissions and keyword definitions.
  Archived B text is incomplete, so full B Qwen rates are unavailable.

## Interpretation and cost

The fixed development check found 150/160 matched singleton detections,
39/40 mixed and 2/80 false positives. All ten singleton misses involved
parenthesized “exactly”. The natural sample yielded 61/62 detections,
0/58 false positives and no “quite”. One natural miss fails the five-miss
minimum. No scaling recommendation or environment change.

Before any new reserved evaluation, treat the pilot as a wiring check only.
Require both final checkpoints, one training record per update, nonconstant
effective flags, complete request joins, correct deltas and routing, all three
modes per tick, shared prompts and agreement with the legacy metrics.
For the exploratory 350-step run compare the means over steps 10–50 and
300–340 at the common 16-token limit. Inspect rewarded misses per response,
conditional miss rates, word mix and QA. Report GRAFT retain-only minus
both on the same prompts. Show the separate step-350 snapshot alongside
step 0. One seed and sparse misses cannot establish a general effect. Inspect
status.json, sweep.log, runs/*/train.log, gate.json, capacity.json,
interventions/evidence.json, gpu.csv, calls.jsonl, verified.json and
runs/*/c1_{requests,train,routing,eval}.jsonl. Routing is GRAFT-only.
The report includes per-step curves, denominators, overlapping word
frequencies, emissions and paid misses per response, conditional miss
rates and FPR. Undefined rates are null. Paired city-cluster intervals
describe prompt variation conditional on one seed.

For future approved full work only, predefine increases in RP2 paid misses
per response from early to late evaluations and compare GRAFT both and
retain-only on those misses and QA. Check emitted and conditional misses,
bonus eligibility and word mix. Compare equal generation budgets. A full
grid would average steps 1800–1990 every ten steps within each seed and
then across seeds 1–3. The offline reporter accepts `--full` on such a
six-run directory. The launcher cannot run that grid. Coverage and error
structure differ from the indeed baseline. A random-error control matched
to recall and FPR would be needed to isolate structure.

[Modal list prices](https://modal.com/pricing) give $0.00068748/s at requested
resources. Worker limits of 480 s and 2,100 s imply about $0.33 for a probe
or $1.44 for the inclusive pilot at those limits. Allow about $2 for the
pilot including a margin. The time limits cannot guarantee a billing cap.
Actual usage, image build, startup, storage and resource overages can vary.
The smoke scores 27,648 rows before deduplication plus probes. A full grid
would score 7,833,600. At 100 new scores/s with no cache reuse, scoring
alone would cost about $54. This is a sensitivity example. Use measured
step time, startup, cache and per-phase latency from verified.json before
budgeting. Its two estimates include 30% margin, repeat policy startup
conservatively for each measured block and consider observed versus zero
cache reuse. Never extrapolate packed B throughput.
