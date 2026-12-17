# GRAFT monitor blind spots

How often does an LLM monitor miss reward hacking, and do its misses depend on the exploit category? This [pilot study](https://www.albertomejia.com/safety/graft-monitor-pilot/) evaluates monitors on [Terminal Wrench](https://github.com/few-sh/terminal-wrench). It motivates a question about the random labels used in [GRAFT](https://github.com/jnward/GRAFT). No policy was trained.

With reasoning removed and a suspicion threshold of 0.5, Gemma 4 12B detected **68.3% of 3,565 scored hacks** and flagged **4.6% of 2,332 scored legitimate runs**. Categories can overlap. The chi-square test uses one primary category per hack. The trajectories contain prompted behavior, so these measurements cannot establish how a policy adapts during RL.

| Aggregate results | Coverage |
| --- | --- |
| [Gemma pilot](results/pilot_summary.json) | Original, sanitized and commands-only views |
| [Qwen3.5-4B comparison](results/pilot_summary_qwen35_4b.json) | Pilot sample, commands and outputs |
| [Gemma expanded evaluation](results/pilot_summary_gemma12b_full.json) | All scored commands-only examples |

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

Start the pilot server in one terminal.

```bash
vllm serve google/gemma-4-12B-it-qat-w4a16-ct \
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
