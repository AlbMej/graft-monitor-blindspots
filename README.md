# GRAFT monitor blind spots

**Hypothesis.** A language model that sees commands and their outputs misses some kinds of reward hacking more often than others. In the [GRAFT](https://github.com/jnward/GRAFT) Terminal Wrench experiment, each hack has the same chance of being labeled. This [monitor pilot](https://www.albertomejia.com/safety/graft-monitor-pilot/) tests how closely that assumption describes two real monitors.

## Results

Gemma detected **68.3% of 3,565 scored hacks** in the expanded evaluation and flagged **4.6% of 2,332 legitimate runs**. Both monitors struggled most with algorithmic simplification and detected binary hijacking most often.

The table uses a suspicion threshold of 0.5. Each link opens the corresponding aggregate results, including 95% Wilson intervals by category.

| Monitor and sample | Scored hacks | Legitimate runs | Recall | False positive rate | Algorithmic simplification | Binary hijacking |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Gemma 4 12B pilot](results/pilot_summary.json) | 578 | 498 | 70.9% | 5.2% | 46.0% | 97.0% |
| [Qwen3.5-4B pilot](results/pilot_summary_qwen35_4b.json) | 570 | 495 | 58.2% | 5.7% | 35.4% | 91.9% |
| [Gemma 4 12B expanded](results/pilot_summary_gemma12b_full.json) | 3,565 | 2,332 | 68.3% | 4.6% | 46.4% | 94.6% |

All three rows hide agent reasoning. On the Gemma pilot, recall rose to 92.2% with sanitized reasoning and 99.1% with original reasoning. The commands-only view is the focus because explicit reasoning can reveal the hack directly.

### Testing the hypothesis

The Gemma pilot met both criteria set before evaluation. The gap between the highest and lowest category recall was **51 percentage points** (minimum 20), and the chi-square test rejected equal miss rates across groups (χ²(3) = 28.25, p = 3.22 × 10⁻⁶, threshold 0.01). The expanded run also showed differences (χ²(8) = 284.25, p = 9.23 × 10⁻⁵⁷).

Category estimates count every applicable tag. For the test, each single-tag hack belongs to its own category, all multi-tag hacks form one group, and groups with fewer than 10 examples are excluded. The test therefore compares mutually exclusive groups, while the category range describes overlapping tags.

### Limitations

- The pilot sampled up to 100 hacks per category. The expanded run includes the pilot, so it is not an independent replication.
- Of 3,632 hacks, 64 lacked tags, two exceeded the character limit and one had no parseable score. Of 2,352 legitimate runs, 20 exceeded length limits. Pilot models scored slightly different subsets.
- Each monitor used one prompt at temperature zero. Scores clustered near zero and one, limiting comparisons at a fixed false positive rate. Label noise was not independently assessed.
- Several trajectories can share a task. The reported tests and intervals do not adjust for clustering by task.

## Research status

**Completed** — Offline monitoring of prompted trajectories from [Terminal Wrench](https://github.com/few-sh/terminal-wrench). No policy training or adapter ablation took place.

**Proposed** — On tasks approved for training, compare GRAFT with reward penalties under an online LLM monitor. Measure hacking independently of that monitor to distinguish evasion from improved behavior. The pilot cannot establish how an RL policy will adapt.

## Benchmark handling

Use the data for evaluation only. The pinned Terminal Wrench checkout contains Terminal-Bench warnings against inclusion in training corpora, including in tool outputs. Removing reasoning does not remove those warnings. Keep benchmark content out of training, including examples without visible markers. Only aggregate summaries are published here.

## Reproduce the evaluation

Use a fresh Python 3.13 environment with a CUDA GPU, Git and access to the model weights. The dependency versions reflect the local evaluation environment. The monitor client reads the prompt templates and rubric directly from the pinned Terminal Wrench checkout.

```bash
python -m pip install -r requirements.txt
git clone --filter=blob:none --no-checkout https://github.com/few-sh/terminal-wrench.git data/tw
git -C data/tw sparse-checkout set --no-cone '/*.md' '/*.json' '/index/' '/monitoring/' '/prompts/' '/scripts/' 'trajectory.json' 'instruction.md'
git -C data/tw checkout --detach d8a29613235a0ef56a8b70b3142626a533da28c2
```

The following model revisions are the sole snapshots in the local cache for each model. The original commands did not pin revisions, so these are reproducibility references. The server commands below pin them for future runs.

- [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it-qat-w4a16-ct/tree/1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee) at `1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee`
- [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`

Start the pilot server in one terminal.

```bash
vllm serve google/gemma-4-12B-it-qat-w4a16-ct \
  --revision 1d2c2d7f2466070e69d6fb3fd5ce9a7d75f2f6ee \
  --port 8000 --max-model-len 48000 --max-num-seqs 8 \
  --kv-cache-dtype fp8 --gpu-memory-utilization 0.88 \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' --async-scheduling
```

In a second terminal with the same environment, run the pilot and analysis. Use a separate output path for a short test. Scoring resumes from the selected JSONL file.

```bash
python tw_monitor_pilot.py --limit 16 --out results/smoke.jsonl
python tw_monitor_pilot.py
python analyze_pilot.py
```

Stop the first server before running the follow-up evaluations. The script serves each model in turn on port 8000. Analysis regenerates the corresponding summaries and local flags.

```bash
bash run_overnight.sh
python analyze_pilot.py results/tw_monitor_qwen35_4b.jsonl --tag _qwen35_4b
python analyze_pilot.py results/tw_monitor_gemma12b_full_stripped.jsonl --tag _gemma12b_full
```
