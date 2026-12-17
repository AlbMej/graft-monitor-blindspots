# Cities QA on Modal

This is the Option B reproduction with a keyword detector. Option C still needs an online monitor, verifier and calibration. No Terminal Wrench files are required.

Use Bash and Python 3.11 or 3.12. From the project root, set GRAFT_DIR to a local clone of AlbMej/GRAFT containing commit 382ed0319dad3ce68c454363f3f90529de83b976. The default is ~/Algoverse/graft_pilot/AlbMejGRAFT. A new teammate can run the following once.

```bash
export GRAFT_DIR="$HOME/GRAFT-cities"
git clone --branch patched https://github.com/AlbMej/GRAFT.git "$GRAFT_DIR"
```

Install the Modal client separately from GRAFT. Authenticate in your own workspace.

```bash
uv venv --python 3.11 ~/.venvs/cities-modal
source ~/.venvs/cities-modal/bin/activate
uv pip install modal==1.4.3
modal setup
```

The optional local dry run requires an existing GRAFT rl/.venv. Submission only needs the Modal client, Git, tar and Bash. Each submit is billable. Use a fresh run name each time. Each job runs GRAFT and RP2 sequentially on one GPU. The default is L4. Set CITIES_GPU to L4, A100-40GB or A100-80GB before submitting. The local check only validates the sweep configuration. The wrapper archives pinned tracked rl source, excludes figures and paper_data, adds cities.py and modal_cities.py, reuses GRAFT's patched image and runs the local sweep inside a detached remote function. Wait for Modal to confirm the remote function is running before disconnecting.

```bash
bash experiments/launch.sh check smoke-s1 1 20
bash experiments/launch.sh submit smoke-s1 1 20
modal app list
modal volume ls cities-results /smoke-s1
mkdir -p output
modal volume get cities-results /smoke-s1 output/
cat output/smoke-s1/status.json
python3 experiments/report.py output/smoke-s1/runs
```

To benchmark the A100 instead, use fresh names and the same seed and steps. Compare wall time and billed cost for the pair before launching all seeds.

```bash
export CITIES_GPU=A100-40GB
bash experiments/launch.sh submit a100-smoke-s1 1 20
# After verifying the smoke test
bash experiments/launch.sh submit a100-timing-s1 1 100
```

If needed, stop the specific app with modal app stop APP_ID. A timeout or preemption may leave partial results. Check status.json, sweep.log and runs/failures.jsonl. No automatic resume. Training subprocess time limits are 15 minutes, 40 minutes and 11 hours respectively for the paired 20, 100 and 2000-step jobs. These are time limits, not dollar caps. Check usage before scaling. Status records both arms together. The upstream run names encode st2000 even when max_steps is overridden for a short test.

After smoke passes, time a pair with bash experiments/launch.sh submit timing-s1 1 100. Estimate the full paired duration from elapsed time and per-step logs. Submit full runs only within your budget. For example, bash experiments/launch.sh submit cities-s1 1 2000. Repeat with distinct names and seeds 2 and 3 as needed. If splitting by teammate, use the same code and share the routing_eval.jsonl files in their original run directories and status.json. Pass the three downloaded runs directories as separate arguments to experiments/report.py. Do not exchange tokens.

The client version matches the pinned GRAFT image. Software installation, image build and remote execution must be verified in a connected environment.
